#pragma once

#include <functional>
#include <omp.h>
#include "common.hpp"

namespace lab_alg {

struct B3Hit {
    int t_idx = -1;
    int marginal_ops = 99;
    std::vector<uint64_t> new_nodes; // strictly new non-pool values (including T)
    uint64_t hub_d = 0;
    bool is_b3_horner = false;
    bool uses_div = false;
};

struct B3BeamResult {
    bool ok = false;
    int num_ops = 9999;
    int peak_regs = 0;
    int targets_via_b3 = 0;
    int targets_via_b2 = 0;
    int targets_via_div = 0;
    int max_hub_bits = 0;
    double avg_marginal_ops = 0.0;
    double elapsed_sec = 0.0;
    std::string prog_json;
    std::vector<uint64_t> values;
};

// Exact < 2ms B/3 Nested-Horner + B/2 MITM single-step target finder from live pool P!
// Finds cheapest 1-op, 2-op, 3-op, and 4-op (a*b ± c)*d ± e (and /g exact-div) recipes
// for all uncovered targets simultaneously.
inline std::vector<B3Hit> find_b3_step_hits(const PuzzleData& pz,
                                            const std::vector<uint64_t>& pool,
                                            const std::vector<bool>& covered,
                                            bool allow_b3_horner,
                                            bool allow_b2,
                                            uint64_t small_hub_cap = 4096) {
    const uint64_t vl = pz.vl;
    const int K = static_cast<int>(pz.targets.size());
    U64Set pset(pool.begin(), pool.end());

    // Partition pool into small hubs (<= small_hub_cap) and full pool
    std::vector<uint64_t> small_p;
    for (uint64_t v : pool) {
        if (v >= 2 && v <= small_hub_cap) small_p.push_back(v);
    }

    // 1-op forward table M1: val -> (a, b)
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>, SplitMix64Hash> m1;
    m1.reserve(pool.size() * pool.size() * 2 + 64);
    for (size_t i = 0; i < pool.size(); ++i) {
        for (size_t j = i; j < pool.size(); ++j) {
            for_each_pair_op(pool[i], pool[j], vl, [&](uint64_t r, char) {
                if (!pset.count(r) && m1.find(r) == m1.end()) {
                    m1.emplace(r, std::make_pair(pool[i], pool[j]));
                }
            });
        }
    }

    // 2-op B/3 middle table M2: val -> (p_ab, c) where p_ab = a*b (with a, b in small_p, or in m1)
    // Specifically:
    //   p_ab = a * b (a <= b in small_p, or a in small_p, b in pool with a*b <= vl/2)
    //   M2 = p_ab ± c (c in pool)
    std::unordered_map<uint64_t, std::tuple<uint64_t, uint64_t, uint64_t>, SplitMix64Hash> m2;
    if (allow_b3_horner) {
        std::vector<uint64_t> prods;
        prods.reserve(small_p.size() * small_p.size() / 2 + 64);
        U64Set seen_prod;
        // Collect all 1-op products p = a*b with a, b in small_p (or a*b already in pset!)
        for (size_t i = 0; i < small_p.size(); ++i) {
            for (size_t j = i; j < small_p.size(); ++j) {
                uint64_t p = 0;
                if (safe_mul(small_p[i], small_p[j], vl / 2 + 1, p)) {
                    if (seen_prod.insert(p).second) prods.push_back(p);
                }
            }
        }
        // Also include pool values in [2^10, 2^22] as 0-op "p" -> p ± c is only 1-op (already in m1!)
        m2.reserve(prods.size() * pool.size() * 2 + 64);
        for (uint64_t p : prods) {
            bool p_in_pool = pset.count(p) > 0;
            for (uint64_t c : pool) {
                uint64_t v1 = 0, v2 = 0;
                if (safe_add(p, c, vl / 2 + 1, v1) && !pset.count(v1) && !m1.count(v1)) {
                    if (m2.find(v1) == m2.end()) m2.emplace(v1, std::make_tuple(p, c, p_in_pool ? 0ULL : 1ULL));
                }
                if (safe_sub(p, c, vl / 2 + 1, v2) && !pset.count(v2) && !m1.count(v2)) {
                    if (m2.find(v2) == m2.end()) m2.emplace(v2, std::make_tuple(p, c, p_in_pool ? 0ULL : 1ULL));
                }
                if (c > p && safe_sub(c, p, vl / 2 + 1, v2) && !pset.count(v2) && !m1.count(v2)) {
                    if (m2.find(v2) == m2.end()) m2.emplace(v2, std::make_tuple(p, c, p_in_pool ? 0ULL : 1ULL));
                }
            }
        }
    }

    // For B/2 mode: also collect all 1-op values in [2^10, 2^19] for A*B ± e checks
    std::vector<uint64_t> m1_b2;
    if (allow_b2) {
        m1_b2.reserve(m1.size());
        for (const auto& kv : m1) {
            if (kv.first >= 64 && kv.first <= (1ULL << 19)) m1_b2.push_back(kv.first);
        }
    }

    std::vector<B3Hit> best_hits;
    best_hits.reserve(static_cast<size_t>(K));

    for (int ti = 0; ti < K; ++ti) {
        if (covered[static_cast<size_t>(ti)]) continue;
        uint64_t T = pz.targets[static_cast<size_t>(ti)];
        B3Hit best;
        best.t_idx = ti;
        best.marginal_ops = 99;

        auto consider = [&](int ops, const std::vector<uint64_t>& nodes, uint64_t hd, bool b3h, bool div) {
            if (ops < best.marginal_ops) {
                best.marginal_ops = ops;
                best.new_nodes = nodes;
                best.hub_d = hd;
                best.is_b3_horner = b3h;
                best.uses_div = div;
            }
        };

        // 1-op check: T in m1
        if (m1.count(T)) {
            consider(1, {T}, 0, false, false);
            best_hits.push_back(std::move(best));
            continue;
        }

        // 2-op check: T = x op y with x in m1, y in pool
        for (uint64_t y : pool) {
            for_each_inverse_op(T, y, vl, [&](uint64_t x, char op) {
                if (m1.count(x)) {
                    consider(2, {x, T}, y, false, (op == '/'));
                }
            });
            if (best.marginal_ops <= 2) break;
        }
        if (best.marginal_ops <= 2) {
            best_hits.push_back(std::move(best));
            continue;
        }

        // 3-op checks:
        // (a) m1 op m1 == T (covers B/2: A*B == T where A, B in m1, AND diff/sum of 1-op nodes!)
        if (allow_b2 || allow_b3_horner) {
            for (const auto& kv : m1) {
                uint64_t x = kv.first;
                for_each_inverse_op(T, x, vl, [&](uint64_t y, char op) {
                    if (y >= x && m1.count(y)) {
                        std::vector<uint64_t> nn;
                        nn.push_back(x);
                        if (y != x) nn.push_back(y);
                        nn.push_back(T);
                        consider(static_cast<int>(nn.size()), nn, 0, false, (op == '/'));
                    }
                });
                if (best.marginal_ops <= 3) break;
            }
        }

        // (b) B/3 3-op: T = (a*b ± c) * d (m2 * d == T) OR T = m1 * d ± e!
        if (allow_b3_horner && best.marginal_ops > 3) {
            for (uint64_t d : small_p) {
                if (T % d == 0) {
                    uint64_t q = T / d;
                    auto it2 = m2.find(q);
                    if (it2 != m2.end()) {
                        uint64_t p = std::get<0>(it2->second);
                        bool need_p = (std::get<2>(it2->second) == 1ULL);
                        std::vector<uint64_t> nn;
                        if (need_p) nn.push_back(p);
                        nn.push_back(q);
                        nn.push_back(T);
                        consider(static_cast<int>(nn.size()), nn, d, true, false);
                    }
                }
            }
            // T = (m1 * d) ± e  (3 ops: m1, q = m1*d, T = q ± e)
            for (uint64_t e : pool) {
                uint64_t qs[2];
                int nq = 0;
                if (safe_sub(T, e, vl, qs[nq])) ++nq;
                if (safe_add(T, e, vl, qs[nq])) ++nq;
                for (int qi = 0; qi < nq; ++qi) {
                    uint64_t q = qs[qi];
                    for (uint64_t d : small_p) {
                        if (q % d == 0) {
                            uint64_t m = q / d;
                            if (m1.count(m)) {
                                consider(3, {m, q, T}, d, true, false);
                            }
                        }
                    }
                }
                if (best.marginal_ops <= 3) break;
            }
        }

        // 4-op B/3 Nested Horner: T = ((a * b ± c) * d) ± e (4 ops: p=a*b, m=p±c, q=m*d, T=q±e!)
        if (allow_b3_horner && best.marginal_ops > 4) {
            for (uint64_t e : pool) {
                uint64_t qs[2];
                int nq = 0;
                if (safe_sub(T, e, vl, qs[nq])) ++nq;
                if (safe_add(T, e, vl, qs[nq])) ++nq;
                for (int qi = 0; qi < nq; ++qi) {
                    uint64_t q = qs[qi];
                    for (uint64_t d : small_p) {
                        if (q % d == 0) {
                            uint64_t m = q / d;
                            auto it2 = m2.find(m);
                            if (it2 != m2.end()) {
                                uint64_t p = std::get<0>(it2->second);
                                bool need_p = (std::get<2>(it2->second) == 1ULL);
                                std::vector<uint64_t> nn;
                                if (need_p) nn.push_back(p);
                                nn.push_back(m);
                                nn.push_back(q);
                                nn.push_back(T);
                                consider(static_cast<int>(nn.size()), nn, d, true, false);
                            }
                        }
                    }
                }
                if (best.marginal_ops <= 4) break;
            }
            // Exact-division 4-op B/3: g * T = (m1 * d) ± e  => T = ((m1 * d) ± e) / g
            if (best.marginal_ops > 4) {
                for (uint64_t g : small_p) {
                    uint64_t gT = 0;
                    if (!safe_mul(g, T, vl, gT)) continue;
                    // r=0: g*T = m2 * d (3 or 4 ops!)
                    for (uint64_t d : small_p) {
                        if (d == g) continue;
                        if (gT % d == 0) {
                            uint64_t m = gT / d;
                            if (m1.count(m)) {
                                consider(3, {m, gT, T}, d, true, true);
                            } else {
                                auto it2 = m2.find(m);
                                if (it2 != m2.end()) {
                                    uint64_t p = std::get<0>(it2->second);
                                    bool need_p = (std::get<2>(it2->second) == 1ULL);
                                    std::vector<uint64_t> nn;
                                    if (need_p) nn.push_back(p);
                                    nn.push_back(m);
                                    nn.push_back(gT);
                                    nn.push_back(T);
                                    consider(static_cast<int>(nn.size()), nn, d, true, true);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4-op B/2: T = (A * B) ± e where A in m1_b2, B in m1, e in pool
        if (allow_b2 && best.marginal_ops > 4) {
            for (uint64_t e : pool) {
                uint64_t qs[2];
                int nq = 0;
                if (safe_sub(T, e, vl, qs[nq])) ++nq;
                if (safe_add(T, e, vl, qs[nq])) ++nq;
                for (int qi = 0; qi < nq; ++qi) {
                    uint64_t q = qs[qi];
                    for (uint64_t A : m1_b2) {
                        if (q % A == 0) {
                            uint64_t B = q / A;
                            if (B >= A && m1.count(B)) {
                                std::vector<uint64_t> nn;
                                nn.push_back(A);
                                if (B != A) nn.push_back(B);
                                nn.push_back(q);
                                nn.push_back(T);
                                consider(static_cast<int>(nn.size()), nn, 0, false, false);
                                break;
                            }
                        }
                    }
                    if (best.marginal_ops <= 4) break;
                }
                if (best.marginal_ops <= 4) break;
            }
        }

        if (best.marginal_ops < 99) {
            best_hits.push_back(std::move(best));
        }
    }
    return best_hits;
}

// Rolling Beam B/3 vs B/2 Constructor on a puzzle.
// mode = 0: B/2 only; mode = 1: B/3 Nested Horner only; mode = 2: B/3 + B/2 Hybrid!
inline B3BeamResult run_exp3_rolling_beam(const PuzzleData& pz,
                                          int mode,
                                          int beam_width = 6,
                                          uint64_t small_hub_cap = 4096) {
    auto t0 = Clock::now();
    B3BeamResult out;
    const uint64_t vl = pz.vl;
    const int K = static_cast<int>(pz.targets.size());
    const bool allow_b3 = (mode == 1 || mode == 2);
    const bool allow_b2 = (mode == 0 || mode == 2);

    SmallLayers L0 = build_small_layers(pz, false);

    // Score candidate small hubs in D1 union S2 by cross-target divisibility power:
    // how many (T_i, e in D0 union D1) have (T_i ± e) % h == 0!
    std::vector<uint64_t> e_probe = L0.d0;
    for (size_t i = 0; i < L0.d1.size() && e_probe.size() < 32; ++i) e_probe.push_back(L0.d1[i]);

    std::vector<std::pair<int, uint64_t>> hub_scores;
    auto score_hub = [&](uint64_t h) {
        if (h < 3 || h > small_hub_cap) return;
        int hits = 0;
        for (uint64_t T : pz.targets) {
            if (T % h == 0) hits += 3;
            for (uint64_t e : e_probe) {
                if (T > e && (T - e) % h == 0) ++hits;
                if (T + e <= vl && (T + e) % h == 0) ++hits;
            }
        }
        if (hits > 0) hub_scores.emplace_back(hits, h);
    };
    // Scan ALL D1 and ALL S2 hubs up to small_hub_cap (prioritizing ~10b hubs on 30b puzzles!)
    uint64_t max_T = 0;
    for (uint64_t T : pz.targets) max_T = std::max(max_T, T);
    const bool is_30b = (max_T > (1ULL << 23));

    for (uint64_t h : L0.d1) score_hub(h);
    for (uint64_t h : L0.s2_vals) {
        if (h <= small_hub_cap) score_hub(h);
    }
    // On 30b puzzles, also score 10b-12b hubs built from D1 x D1 (since S2 might be sparse near 1024..4096)
    U64Map<std::pair<uint64_t, uint64_t>> d1x_map;
    if (is_30b) {
        for (size_t i = 0; i < L0.d1.size() && i < 120; ++i) {
            for (size_t j = i; j < L0.d1.size() && j < 120; ++j) {
                uint64_t p = 0;
                if (safe_mul(L0.d1[i], L0.d1[j], small_hub_cap, p) && p >= 256 && !L0.cost.count(p) && !d1x_map.count(p)) {
                    d1x_map[p] = {L0.d1[i], L0.d1[j]};
                    score_hub(p);
                }
            }
        }
    }
    std::sort(hub_scores.begin(), hub_scores.end(), [is_30b](auto a, auto b) {
        if (is_30b) {
            // Bonus for ~10b hubs [512..4096] so a*b*d reaches 2^30!
            int sa = a.first + ((a.second >= 512 && a.second <= 4096) ? 4 : 0);
            int sb = b.first + ((b.second >= 512 && b.second <= 4096) ? 4 : 0);
            if (sa != sb) return sa > sb;
            return a.second > b.second;
        }
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    auto add_hub_with_anc = [&](uint64_t h, U64Set& out_set) {
        if (d1x_map.count(h)) {
            auto [a, b] = d1x_map[h];
            add_with_ancestors(a, L0, out_set);
            add_with_ancestors(b, L0, out_set);
            out_set.insert(h);
        } else {
            add_with_ancestors(h, L0, out_set);
        }
    };

    struct BeamState {
        std::vector<uint64_t> pool;
        std::vector<bool> covered;
        int num_covered = 0;
        int n_b3 = 0;
        int n_b2 = 0;
        int n_div = 0;
        int grow_steps = 0;
        int ops_used() const { return static_cast<int>(pool.size()); }
    };

    // Initialize beam with diverse trunk sizes!
    std::vector<BeamState> beam;
    std::vector<int> trunk_sizes = is_30b ? std::vector<int>{8, 14, 20, 26} : std::vector<int>{4, 8, 12, 16, 20};
    for (int ts : trunk_sizes) {
        U64Set init_set(pz.sv.begin(), pz.sv.end());
        init_set.insert(1);
        int added = 0;
        for (const auto& kv : hub_scores) {
            if (added >= ts) break;
            size_t before = init_set.size();
            add_hub_with_anc(kv.second, init_set);
            if (init_set.size() > before) ++added;
        }
        // In B/2 mode, also seed ~15b values from S2 (or D1 x D1) so A*B reaches 2^30!
        if (mode == 0) {
            int b2_add = 0;
            uint64_t lo = is_30b ? 16384ULL : 4096ULL;
            uint64_t hi = is_30b ? (1ULL << 17) : (1ULL << 15);
            for (uint64_t v : L0.s2_vals) {
                if (v >= lo && v <= hi && b2_add < ts / 2) {
                    add_with_ancestors(v, L0, init_set);
                    ++b2_add;
                }
            }
        }
        BeamState st;
        st.pool.assign(init_set.begin(), init_set.end());
        std::sort(st.pool.begin(), st.pool.end());
        st.covered.assign(static_cast<size_t>(K), false);
        for (int i = 0; i < K; ++i) {
            if (init_set.count(pz.targets[static_cast<size_t>(i)])) {
                st.covered[static_cast<size_t>(i)] = true;
                st.num_covered++;
            }
        }
        beam.push_back(std::move(st));
    }

    // Greedy-beam step loop until all K targets covered (never prematurely aborts!)
    for (int step = 0; step < K + 48; ++step) {
        bool all_done = true;
        for (const auto& st : beam) {
            if (st.num_covered < K) { all_done = false; break; }
        }
        if (all_done) break;

        std::vector<BeamState> next_beam;
        for (const auto& st : beam) {
            if (st.num_covered >= K) {
                next_beam.push_back(st);
                continue;
            }
            auto hits = find_b3_step_hits(pz, st.pool, st.covered, allow_b3, allow_b2, small_hub_cap);
            if (hits.empty()) {
                // Allow up to 6 pool-growth steps; after that use compact Horner base-h synthesis for 1 target!
                U64Set pset(st.pool.begin(), st.pool.end());
                bool grew = false;
                if (st.grow_steps < 6) {
                    for (const auto& kv : hub_scores) {
                        if (!pset.count(kv.second)) {
                            add_hub_with_anc(kv.second, pset);
                            grew = true;
                            break;
                        }
                    }
                }
                if (grew) {
                    BeamState ns = st;
                    ns.grow_steps++;
                    ns.pool.assign(pset.begin(), pset.end());
                    std::sort(ns.pool.begin(), ns.pool.end());
                    next_beam.push_back(std::move(ns));
                } else {
                    // Compact Horner base-h fallback for the smallest uncovered target:
                    // find largest base B in pool (<= 4096) and express T in base B using 1-op digits or nearest pool values!
                    int ti = -1;
                    uint64_t bestT = UINT64_MAX;
                    for (int i = 0; i < K; ++i) {
                        if (!st.covered[static_cast<size_t>(i)] && pz.targets[static_cast<size_t>(i)] < bestT) {
                            bestT = pz.targets[static_cast<size_t>(i)];
                            ti = i;
                        }
                    }
                    if (ti >= 0) {
                        uint64_t T = pz.targets[static_cast<size_t>(ti)];
                        BeamState ns = st;
                        U64Set nset(ns.pool.begin(), ns.pool.end());
                        nset.insert(1);
                        // Pick best radix B in pool (prefer largest B <= 4096) to synthesize T in ~3 Horner stages:
                        // T = ((d2 * B + d1) * B + d0) where each d_k is built via binary/pool decomposition!
                        // Wait: even simpler & guaranteed valid DAG: greedy nearest-quotient-with-pool-divisor!
                        // Recursive exact decomposition using largest pool value p <= x:
                        // If x not in nset, build q = x / B and r = x % B (or B - r) with B = largest pool element <= sqrt(x) or 2!
                        std::function<void(uint64_t)> synth = [&](uint64_t x) {
                            if (x == 0 || nset.count(x)) return;
                            // Check 1-op from nset first!
                            for (uint64_t a : nset) {
                                if (a < x && nset.count(x - a)) { nset.insert(x); return; }
                                if (x + a <= vl && nset.count(x + a)) { nset.insert(x); return; }
                                if (a > 1 && x % a == 0 && nset.count(x / a)) { nset.insert(x); return; }
                                if (a > 1 && x <= vl / a && nset.count(x * a)) { nset.insert(x); return; }
                            }
                            // Pick largest pool element B with 2 <= B <= x/2 and smallest remainder min(r, B-r)
                            uint64_t bestB = 2;
                            uint64_t bestScore = UINT64_MAX;
                            bool bestAdd = true;
                            for (uint64_t B : nset) {
                                if (B < 2 || B > x / 2) continue;
                                uint64_t q = x / B;
                                uint64_t r = x % B;
                                if (r == 0) {
                                    bestB = B; bestAdd = true; bestScore = 0; break;
                                }
                                uint64_t d_sub = B - r;
                                // Prefer q in nset or r in nset!
                                uint64_t sc_add = (nset.count(q) ? 0 : 1000000ULL) + (nset.count(r) ? 0 : r);
                                if (sc_add < bestScore) { bestScore = sc_add; bestB = B; bestAdd = true; }
                                if (x + d_sub <= vl) {
                                    uint64_t sc_sub = (nset.count(q + 1) ? 0 : 1000000ULL) + (nset.count(d_sub) ? 0 : d_sub);
                                    if (sc_sub < bestScore) { bestScore = sc_sub; bestB = B; bestAdd = false; }
                                }
                            }
                            if (bestAdd) {
                                uint64_t q = x / bestB, r = x % bestB;
                                synth(q);
                                uint64_t prod = q * bestB;
                                nset.insert(prod);
                                if (r > 0) { synth(r); nset.insert(x); }
                            } else {
                                uint64_t q = x / bestB + 1, d_sub = bestB - (x % bestB);
                                synth(q);
                                uint64_t prod = q * bestB;
                                nset.insert(prod);
                                synth(d_sub);
                                nset.insert(x);
                            }
                        };
                        // Ensure 2 is reachable if needed
                        if (!nset.count(2) && nset.count(1)) nset.insert(2);
                        synth(T);
                        ns.pool.assign(nset.begin(), nset.end());
                        std::sort(ns.pool.begin(), ns.pool.end());
                        ns.covered[static_cast<size_t>(ti)] = true;
                        ns.num_covered++;
                        next_beam.push_back(std::move(ns));
                    }
                }
                continue;
            }

            std::sort(hits.begin(), hits.end(), [](const B3Hit& a, const B3Hit& b) {
                if (a.marginal_ops != b.marginal_ops) return a.marginal_ops < b.marginal_ops;
                return a.is_b3_horner > b.is_b3_horner;
            });

            // Branch on top 2 target choices per beam state
            int br = std::min<int>(2, static_cast<int>(hits.size()));
            for (int bi = 0; bi < br; ++bi) {
                const auto& h = hits[static_cast<size_t>(bi)];
                BeamState ns = st;
                U64Set nset(ns.pool.begin(), ns.pool.end());
                for (uint64_t v : h.new_nodes) nset.insert(v);
                ns.pool.assign(nset.begin(), nset.end());
                std::sort(ns.pool.begin(), ns.pool.end());
                for (int i = 0; i < K; ++i) {
                    if (!ns.covered[static_cast<size_t>(i)] && nset.count(pz.targets[static_cast<size_t>(i)])) {
                        ns.covered[static_cast<size_t>(i)] = true;
                        ns.num_covered++;
                    }
                }
                if (h.is_b3_horner) ns.n_b3++; else ns.n_b2++;
                if (h.uses_div) ns.n_div++;
                next_beam.push_back(std::move(ns));
            }
        }

        // Deduplicate & prune beam by (ops - 4.5 * num_covered)
        std::sort(next_beam.begin(), next_beam.end(), [](const BeamState& a, const BeamState& b) {
            double sa = static_cast<double>(a.ops_used()) - 4.8 * static_cast<double>(a.num_covered);
            double sb = static_cast<double>(b.ops_used()) - 4.8 * static_cast<double>(b.num_covered);
            if (std::abs(sa - sb) > 1e-6) return sa < sb;
            return a.num_covered > b.num_covered;
        });
        // Keep diverse beam
        std::vector<BeamState> pruned;
        for (auto& st : next_beam) {
            if (static_cast<int>(pruned.size()) >= beam_width) break;
            bool dup = false;
            for (const auto& ex : pruned) {
                if (ex.num_covered == st.num_covered && ex.pool == st.pool) { dup = true; break; }
            }
            if (!dup) pruned.push_back(std::move(st));
        }
        beam = std::move(pruned);
    }

    // Pick best completed beam state and schedule+verify!
    int best_idx = -1;
    int best_ops = 1e9;
    for (int i = 0; i < static_cast<int>(beam.size()); ++i) {
        if (beam[static_cast<size_t>(i)].num_covered == K) {
            int non_sv = static_cast<int>(beam[static_cast<size_t>(i)].pool.size()) - static_cast<int>(pz.sv.size());
            if (non_sv < best_ops) {
                best_ops = non_sv;
                best_idx = i;
            }
        }
    }

    if (best_idx >= 0) {
        const auto& win = beam[static_cast<size_t>(best_idx)];
        std::string pjson;
        int plen = 0, pk = 0;
        if (schedule_and_verify(pz, win.pool, pjson, plen, pk)) {
            out.ok = true;
            out.num_ops = plen;
            out.peak_regs = pk;
            out.targets_via_b3 = win.n_b3;
            out.targets_via_b2 = win.n_b2;
            out.targets_via_div = win.n_div;
            out.avg_marginal_ops = static_cast<double>(plen) / static_cast<double>(K);
            out.prog_json = std::move(pjson);
            out.values = win.pool;
            int mb = 0;
            for (uint64_t v : win.pool) {
                if (v <= small_hub_cap) mb = std::max(mb, static_cast<int>(std::bit_width(v)));
            }
            out.max_hub_bits = mb;
        }
    }
    out.elapsed_sec = elapsed_sec(t0);
    return out;
}

// Warm B/3 Nested-Horner Injection around V_head:
// For each target T_i, removes T_i from pool (preventing self-referential shortcuts)
// and harvests <= 4-op B/3 Nested-Horner & B/2 hits from V_head \ {T_i}!
inline std::vector<uint64_t> extract_warm_b3_candidates(const PuzzleData& pz,
                                                        const std::vector<uint64_t>& head_vals,
                                                        int max_nodes = 1100) {
    U64Set selected(head_vals.begin(), head_vals.end());
    for (uint64_t v : pz.sv) selected.insert(v);
    for (uint64_t v : pz.targets) selected.insert(v);

    std::vector<uint64_t> pool(selected.begin(), selected.end());
    std::sort(pool.begin(), pool.end());

    const int K = static_cast<int>(pz.targets.size());
    for (int ti = 0; ti < K; ++ti) {
        uint64_t Ti = pz.targets[static_cast<size_t>(ti)];
        std::vector<uint64_t> sub_pool;
        sub_pool.reserve(pool.size());
        for (uint64_t v : pool) {
            if (v != Ti) sub_pool.push_back(v);
        }
        std::vector<bool> mask(static_cast<size_t>(K), true);
        mask[static_cast<size_t>(ti)] = false;
        auto hits_b3 = find_b3_step_hits(pz, sub_pool, mask, true, false, 4096);
        auto hits_b2 = find_b3_step_hits(pz, sub_pool, mask, false, true, 4096);
        for (const auto& h : hits_b3) {
            if (static_cast<int>(selected.size()) >= max_nodes) break;
            for (uint64_t v : h.new_nodes) selected.insert(v);
        }
        for (const auto& h : hits_b2) {
            if (static_cast<int>(selected.size()) >= max_nodes) break;
            for (uint64_t v : h.new_nodes) selected.insert(v);
        }
    }

    // Also probe D1(V_head) for brand-new <= 12b hubs that divide >= 2 targets' (T_i ± e)
    const uint64_t vl = pz.vl;
    U64Set d1_small;
    for (size_t i = 0; i < pool.size(); ++i) {
        for (size_t j = i; j < pool.size(); ++j) {
            for_each_pair_op(pool[i], pool[j], vl, [&](uint64_t r, char) {
                if (r >= 3 && r <= 4096 && !selected.count(r)) d1_small.insert(r);
            });
        }
    }
    std::vector<std::pair<int, uint64_t>> ranked_small;
    for (uint64_t h : d1_small) {
        int hits = 0;
        for (uint64_t T : pz.targets) {
            if (T % h == 0) hits += 3;
            for (size_t i = 0; i < pool.size() && i < 30; ++i) {
                uint64_t e = pool[i];
                if (T > e && (T - e) % h == 0) ++hits;
                if (T + e <= vl && (T + e) % h == 0) ++hits;
            }
        }
        if (hits >= 4) ranked_small.emplace_back(hits, h);
    }
    std::sort(ranked_small.begin(), ranked_small.end(), [](auto a, auto b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    for (const auto& kv : ranked_small) {
        if (static_cast<int>(selected.size()) >= max_nodes) break;
        selected.insert(kv.second);
    }

    std::vector<uint64_t> out(selected.begin(), selected.end());
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace lab_alg
