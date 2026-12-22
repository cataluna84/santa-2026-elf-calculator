#pragma once

#include <omp.h>
#include "common.hpp"

namespace lab_alg {

struct SingleTargetOracleInfo {
    uint64_t target = 0;
    int min_ops = 99; // exact for <= 5; 6 if found by MITM-6; 99 if > 6
    int witness_count = 0;
    std::vector<uint64_t> best_witness_nodes; // non-start intermediates + target
};

struct Exp1OracleResult {
    std::string puzzle_id;
    std::vector<SingleTargetOracleInfo> per_target;
    std::vector<uint64_t> cold_candidates; // prioritized nodes for Cold MILP
    int shared_hubs_ge2 = 0;
    int shared_hubs_ge3 = 0;
    double elapsed_sec = 0.0;
};

struct HubStats {
    uint32_t target_mask = 0;
    uint32_t hits = 0;
    uint8_t min_depth = 99;
};

// Exact L <= 5 single-target SLP oracle + multi-target witness hub harvester.
// Also checks L == 6 via S3 op S2 MITM for any target with L* > 5.
inline Exp1OracleResult run_exp1_oracle_extract(const PuzzleData& pz,
                                                int max_witnesses_per_target = 600,
                                                int max_cold_nodes = 950) {
    auto t0 = Clock::now();
    Exp1OracleResult out;
    out.puzzle_id = pz.id;
    const int K = static_cast<int>(pz.targets.size());
    out.per_target.resize(static_cast<size_t>(K));
    U64IntMap target_to_idx;
    for (int i = 0; i < K; ++i) {
        out.per_target[static_cast<size_t>(i)].target = pz.targets[static_cast<size_t>(i)];
        target_to_idx[pz.targets[static_cast<size_t>(i)]] = i;
    }

    const uint64_t vl = pz.vl;
    SmallLayers L0 = build_small_layers(pz, true);

    // Check L = 0, 1, 2
    for (int i = 0; i < K; ++i) {
        auto it = L0.cost.find(pz.targets[static_cast<size_t>(i)]);
        if (it != L0.cost.end() && it->second <= 2) {
            out.per_target[static_cast<size_t>(i)].min_ops = it->second;
            out.per_target[static_cast<size_t>(i)].witness_count = 1;
            U64Set anc;
            add_with_ancestors(pz.targets[static_cast<size_t>(i)], L0, anc);
            out.per_target[static_cast<size_t>(i)].best_witness_nodes.assign(anc.begin(), anc.end());
        }
    }

    // Build all distinct 2-op bases (n1, n2) from D0:
    // Type A: n1 < n2 both in D1(D0)
    // Type B: n1 in D1(D0), n2 in D1(D0 union {n1}) \ (D0 union D1(D0))
    struct State2 {
        uint64_t n1 = 0;
        uint64_t n2 = 0;
        uint8_t is_chain = 0; // 1 if n2 uses n1
    };
    std::vector<State2> states2;
    states2.reserve(L0.d1.size() * L0.d1.size() / 2 + L0.s2_vals.size() + 64);

    for (size_t i = 0; i < L0.d1.size(); ++i) {
        for (size_t j = i + 1; j < L0.d1.size(); ++j) {
            states2.push_back({L0.d1[i], L0.d1[j], 0});
        }
    }
    // For chain states, enumerate ALL (n1, n2) pairs where n2 = n1 op (D0 union {n1})
    for (uint64_t n1 : L0.d1) {
        U64Set seen_n2;
        for (uint64_t s : pz.sv) {
            for_each_pair_op(n1, s, vl, [&](uint64_t r, char) {
                auto it = L0.cost.find(r);
                if (it != L0.cost.end() && it->second <= 1) return;
                if (seen_n2.insert(r).second) states2.push_back({n1, r, 1});
            });
        }
        for_each_pair_op(n1, n1, vl, [&](uint64_t r, char) {
            auto it = L0.cost.find(r);
            if (it != L0.cost.end() && it->second <= 1) return;
            if (seen_n2.insert(r).second) states2.push_back({n1, r, 1});
        });
    }

    // First, exact L = 3 and L = 4 pass using states1 = D1(D0)
    // Helper: check all <= 3-op SLPs from base B (where B = D0 + extra_nodes of size ext_ops)
    // and record witnesses of total length (ext_ops + k_rem).
    struct WitnessRec {
        int t_idx = -1;
        int total_ops = 99;
        std::array<uint64_t, 5> nodes{}; // non-start intermediate nodes (excluding target)
        int num_nodes = 0;
    };

    // Pass 1: Exact L = 3 directly from D0 (ext_ops = 0)
    // Pass 2: Exact L = 4 via n1 in D1(D0) (ext_ops = 1)
    // Pass 3: Exact L = 5 via (n1, n2) in states2 (ext_ops = 2), parallelized with OpenMP!
    auto scan_depth3_from_base = [&](const std::vector<uint64_t>& B,
                                     const uint64_t* ext,
                                     int ext_ops,
                                     std::vector<WitnessRec>& local_w,
                                     std::unordered_map<uint64_t, HubStats, SplitMix64Hash>& local_hubs,
                                     const std::vector<int>& min_ops_cap) {
        // Build D1(B) (values not in B)
        U64Set b_set(B.begin(), B.end());
        std::vector<uint64_t> d1;
        d1.reserve(B.size() * B.size() * 2);
        U64Set d1_set;
        d1_set.reserve(B.size() * B.size() * 3);

        for (size_t i = 0; i < B.size(); ++i) {
            for (size_t j = i; j < B.size(); ++j) {
                for_each_pair_op(B[i], B[j], vl, [&](uint64_t r, char) {
                    if (b_set.count(r)) return;
                    if (d1_set.insert(r).second) {
                        d1.push_back(r);
                        auto tit = target_to_idx.find(r);
                        if (tit != target_to_idx.end()) {
                            int ti = tit->second;
                            int tot = ext_ops + 1;
                            if (tot <= min_ops_cap[static_cast<size_t>(ti)]) {
                                WitnessRec w;
                                w.t_idx = ti;
                                w.total_ops = tot;
                                w.num_nodes = ext_ops;
                                for (int e = 0; e < ext_ops; ++e) w.nodes[static_cast<size_t>(e)] = ext[e];
                                local_w.push_back(w);
                            }
                        }
                    }
                });
            }
        }

        // Check L_rem = 2: D1(B) op (B union {self}) -> target
        // AND build S2_map: val -> p1 (one representative D1 parent) for L_rem = 3 lookups!
        // Also check L_rem = 3 balanced: D1(B) op D1(B) -> target!
        for (int ti = 0; ti < K; ++ti) {
            uint64_t T = pz.targets[static_cast<size_t>(ti)];
            int cap = min_ops_cap[static_cast<size_t>(ti)];
            if (ext_ops + 3 > cap && ext_ops + 2 > cap) continue;
            // Balanced D1 op D1 == T (total ops = ext_ops + 3)
            if (ext_ops + 3 <= cap) {
                for (uint64_t u : d1) {
                    for_each_inverse_op(T, u, vl, [&](uint64_t v, char) {
                        if (v < u) return; // avoid double counting
                        if (d1_set.count(v)) {
                            WitnessRec w;
                            w.t_idx = ti;
                            w.total_ops = ext_ops + 3;
                            int k = 0;
                            for (int e = 0; e < ext_ops; ++e) w.nodes[static_cast<size_t>(k++)] = ext[e];
                            w.nodes[static_cast<size_t>(k++)] = u;
                            if (v != u) {
                                w.nodes[static_cast<size_t>(k++)] = v;
                            } else {
                                w.total_ops = ext_ops + 2; // u op u is only 2 ops!
                            }
                            w.num_nodes = k;
                            local_w.push_back(w);
                            uint32_t bit = (ti < 32) ? (1U << ti) : 0U;
                            auto record_h = [&](uint64_t hv, uint8_t dp) {
                                auto& hs = local_hubs[hv];
                                hs.target_mask |= bit;
                                hs.hits++;
                                if (dp < hs.min_depth) hs.min_depth = dp;
                            };
                            for (int e = 0; e < ext_ops; ++e) record_h(ext[e], static_cast<uint8_t>(e + 1));
                            record_h(u, static_cast<uint8_t>(ext_ops + 1));
                            if (v != u) record_h(v, static_cast<uint8_t>(ext_ops + 1));
                        }
                    });
                }
            }
        }

        // Now stream S2_chain(B): p1 in D1(B), p2 = p1 op (B union {p1}).
        // Store s2_map[p2] = p1 so we can check T inv_op y in s2_map for y in B!
        // AND while streaming (p1, p2), directly check:
        //   - p2 == T (ext_ops + 2)
        //   - p2 op p1 == T or p2 op p2 == T (ext_ops + 3)
        std::unordered_map<uint64_t, uint64_t, SplitMix64Hash> s2_parent;
        s2_parent.reserve(d1.size() * (B.size() + 1) * 3);

        auto handle_p2 = [&](uint64_t p1, uint64_t p2) {
            if (b_set.count(p2) || d1_set.count(p2)) return;
            auto tit = target_to_idx.find(p2);
            if (tit != target_to_idx.end()) {
                int ti = tit->second;
                if (ext_ops + 2 <= min_ops_cap[static_cast<size_t>(ti)]) {
                    WitnessRec w;
                    w.t_idx = ti;
                    w.total_ops = ext_ops + 2;
                    int k = 0;
                    for (int e = 0; e < ext_ops; ++e) w.nodes[static_cast<size_t>(k++)] = ext[e];
                    w.nodes[static_cast<size_t>(k++)] = p1;
                    w.num_nodes = k;
                    local_w.push_back(w);
                    uint32_t bit = (ti < 32) ? (1U << ti) : 0U;
                    for (int e = 0; e < ext_ops; ++e) {
                        auto& hs = local_hubs[ext[e]];
                        hs.target_mask |= bit; hs.hits++;
                        hs.min_depth = std::min<uint8_t>(hs.min_depth, static_cast<uint8_t>(e + 1));
                    }
                    auto& hs = local_hubs[p1];
                    hs.target_mask |= bit; hs.hits++;
                    hs.min_depth = std::min<uint8_t>(hs.min_depth, static_cast<uint8_t>(ext_ops + 1));
                }
            }
            if (s2_parent.find(p2) == s2_parent.end()) {
                s2_parent.emplace(p2, p1);
                // Check p2 op p1 == T and p2 op p2 == T
                auto check_anc = [&](uint64_t r, char) {
                    auto it2 = target_to_idx.find(r);
                    if (it2 != target_to_idx.end()) {
                        int ti = it2->second;
                        if (ext_ops + 3 <= min_ops_cap[static_cast<size_t>(ti)]) {
                            WitnessRec w;
                            w.t_idx = ti;
                            w.total_ops = ext_ops + 3;
                            int k = 0;
                            for (int e = 0; e < ext_ops; ++e) w.nodes[static_cast<size_t>(k++)] = ext[e];
                            w.nodes[static_cast<size_t>(k++)] = p1;
                            w.nodes[static_cast<size_t>(k++)] = p2;
                            w.num_nodes = k;
                            local_w.push_back(w);
                            uint32_t bit = (ti < 32) ? (1U << ti) : 0U;
                            for (int e = 0; e < ext_ops; ++e) {
                                auto& hs = local_hubs[ext[e]];
                                hs.target_mask |= bit; hs.hits++;
                                hs.min_depth = std::min<uint8_t>(hs.min_depth, static_cast<uint8_t>(e + 1));
                            }
                            auto& hs1 = local_hubs[p1];
                            hs1.target_mask |= bit; hs1.hits++;
                            hs1.min_depth = std::min<uint8_t>(hs1.min_depth, static_cast<uint8_t>(ext_ops + 1));
                            auto& hs2 = local_hubs[p2];
                            hs2.target_mask |= bit; hs2.hits++;
                            hs2.min_depth = std::min<uint8_t>(hs2.min_depth, static_cast<uint8_t>(ext_ops + 2));
                        }
                    }
                };
                for_each_pair_op(p2, p1, vl, check_anc);
                for_each_pair_op(p2, p2, vl, check_anc);
            }
        };

        for (uint64_t p1 : d1) {
            for (uint64_t s : B) {
                for_each_pair_op(p1, s, vl, [&](uint64_t p2, char) { handle_p2(p1, p2); });
            }
            for_each_pair_op(p1, p1, vl, [&](uint64_t p2, char) { handle_p2(p1, p2); });
        }

        // Now backward 1-step from each target T using y in B into s2_parent!
        for (int ti = 0; ti < K; ++ti) {
            if (ext_ops + 3 > min_ops_cap[static_cast<size_t>(ti)]) continue;
            uint64_t T = pz.targets[static_cast<size_t>(ti)];
            uint32_t bit = (ti < 32) ? (1U << ti) : 0U;
            for (uint64_t y : B) {
                for_each_inverse_op(T, y, vl, [&](uint64_t p2, char) {
                    auto it = s2_parent.find(p2);
                    if (it != s2_parent.end()) {
                        uint64_t p1 = it->second;
                        WitnessRec w;
                        w.t_idx = ti;
                        w.total_ops = ext_ops + 3;
                        int k = 0;
                        for (int e = 0; e < ext_ops; ++e) w.nodes[static_cast<size_t>(k++)] = ext[e];
                        w.nodes[static_cast<size_t>(k++)] = p1;
                        w.nodes[static_cast<size_t>(k++)] = p2;
                        w.num_nodes = k;
                        local_w.push_back(w);
                        for (int e = 0; e < ext_ops; ++e) {
                            auto& hs = local_hubs[ext[e]];
                            hs.target_mask |= bit; hs.hits++;
                            hs.min_depth = std::min<uint8_t>(hs.min_depth, static_cast<uint8_t>(e + 1));
                        }
                        auto& hs1 = local_hubs[p1];
                        hs1.target_mask |= bit; hs1.hits++;
                        hs1.min_depth = std::min<uint8_t>(hs1.min_depth, static_cast<uint8_t>(ext_ops + 1));
                        auto& hs2 = local_hubs[p2];
                        hs2.target_mask |= bit; hs2.hits++;
                        hs2.min_depth = std::min<uint8_t>(hs2.min_depth, static_cast<uint8_t>(ext_ops + 2));
                    }
                });
            }
        }
    };

    std::unordered_map<uint64_t, HubStats, SplitMix64Hash> global_hubs;
    std::vector<std::vector<WitnessRec>> per_target_w(static_cast<size_t>(K));

    auto merge_batch = [&](const std::vector<WitnessRec>& ws,
                           const std::unordered_map<uint64_t, HubStats, SplitMix64Hash>& hubs) {
        for (const auto& kv : hubs) {
            auto& g = global_hubs[kv.first];
            g.target_mask |= kv.second.target_mask;
            g.hits += kv.second.hits;
            if (kv.second.min_depth < g.min_depth) g.min_depth = kv.second.min_depth;
        }
        for (const auto& w : ws) {
            auto& info = out.per_target[static_cast<size_t>(w.t_idx)];
            if (w.total_ops < info.min_ops) {
                info.min_ops = w.total_ops;
                info.best_witness_nodes.clear();
                for (int k = 0; k < w.num_nodes; ++k) info.best_witness_nodes.push_back(w.nodes[static_cast<size_t>(k)]);
                info.best_witness_nodes.push_back(info.target);
            }
            info.witness_count++;
            auto& bucket = per_target_w[static_cast<size_t>(w.t_idx)];
            if (static_cast<int>(bucket.size()) < max_witnesses_per_target) {
                bucket.push_back(w);
            }
        }
    };

    // Pass 1: L <= 3 from D0
    {
        std::vector<WitnessRec> lw;
        std::unordered_map<uint64_t, HubStats, SplitMix64Hash> lh;
        std::vector<int> caps(static_cast<size_t>(K), 3);
        scan_depth3_from_base(pz.sv, nullptr, 0, lw, lh, caps);
        merge_batch(lw, lh);
    }

    // Pass 2: L <= 4 via n1 in D1(D0)
    {
        std::vector<int> caps(static_cast<size_t>(K), 4);
        #pragma omp parallel
        {
            std::vector<WitnessRec> lw;
            std::unordered_map<uint64_t, HubStats, SplitMix64Hash> lh;
            #pragma omp for schedule(dynamic, 4)
            for (int idx = 0; idx < static_cast<int>(L0.d1.size()); ++idx) {
                uint64_t n1 = L0.d1[static_cast<size_t>(idx)];
                std::vector<uint64_t> B1 = pz.sv;
                B1.push_back(n1);
                uint64_t ext[1] = {n1};
                scan_depth3_from_base(B1, ext, 1, lw, lh, caps);
            }
            #pragma omp critical
            {
                merge_batch(lw, lh);
            }
        }
    }

    // Pass 3: Exact L <= 5 via (n1, n2) in states2!
    // We allow harvesting L=5 witnesses for ALL targets (even those with L*=4, so shared hubs at L=5 are discovered!).
    // Cap states2 if huge (e.g. |sv|=8 => |d1|~100 => states2~7000, still < 1.5s on 4 threads!).
    {
        std::vector<int> caps(static_cast<size_t>(K), 5);
        const int ns2 = static_cast<int>(states2.size());
        #pragma omp parallel
        {
            std::vector<WitnessRec> lw;
            std::unordered_map<uint64_t, HubStats, SplitMix64Hash> lh;
            #pragma omp for schedule(dynamic, 32)
            for (int idx = 0; idx < ns2; ++idx) {
                const auto& st = states2[static_cast<size_t>(idx)];
                std::vector<uint64_t> B2 = pz.sv;
                B2.push_back(st.n1);
                B2.push_back(st.n2);
                uint64_t ext[2] = {st.n1, st.n2};
                scan_depth3_from_base(B2, ext, 2, lw, lh, caps);
            }
            #pragma omp critical
            {
                merge_batch(lw, lh);
            }
        }
    }

    // Pass 4: Build S3(D0) for (a) L=6 MITM check on any target with L* > 5,
    // and (b) Cross-target difference bridges |T_i - T_j| and exact-division d*T_i!
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>, SplitMix64Hash> s3_parent;
    s3_parent.reserve(120000);
    // Populate from L0 (d1, s2, d1d1) + s2 op d0
    for (uint64_t v : L0.s2_vals) {
        for (uint64_t s : pz.sv) {
            for_each_pair_op(v, s, vl, [&](uint64_t r, char) {
                if (L0.cost.find(r) == L0.cost.end() && s3_parent.find(r) == s3_parent.end()) {
                    s3_parent.emplace(r, std::make_pair(v, s));
                }
            });
        }
        auto pit = L0.parent.find(v);
        if (pit != L0.parent.end()) {
            uint64_t p1 = pit->second.first;
            for_each_pair_op(v, p1, vl, [&](uint64_t r, char) {
                if (L0.cost.find(r) == L0.cost.end() && s3_parent.find(r) == s3_parent.end()) {
                    s3_parent.emplace(r, std::make_pair(v, p1));
                }
            });
        }
        for_each_pair_op(v, v, vl, [&](uint64_t r, char) {
            if (L0.cost.find(r) == L0.cost.end() && s3_parent.find(r) == s3_parent.end()) {
                s3_parent.emplace(r, std::make_pair(v, v));
            }
        });
    }

    auto add_s3_ancestors = [&](uint64_t v, U64Set& dest) {
        if (!dest.insert(v).second) return;
        auto it0 = L0.parent.find(v);
        if (it0 != L0.parent.end()) {
            add_with_ancestors(it0->second.first, L0, dest);
            add_with_ancestors(it0->second.second, L0, dest);
            return;
        }
        auto it3 = s3_parent.find(v);
        if (it3 != s3_parent.end()) {
            add_with_ancestors(it3->second.first, L0, dest);
            add_with_ancestors(it3->second.second, L0, dest);
        }
    };

    // L=6 MITM (S3 op S2) for targets with min_ops > 5
    U64Set extra_bridge_nodes;
    for (int ti = 0; ti < K; ++ti) {
        if (out.per_target[static_cast<size_t>(ti)].min_ops <= 5) continue;
        uint64_t T = pz.targets[static_cast<size_t>(ti)];
        int found6 = 0;
        // S3 op S2 => 3 + 2 + 1 = 6 ops
        for (uint64_t y : L0.s2_vals) {
            for_each_inverse_op(T, y, vl, [&](uint64_t x, char) {
                if (L0.cost.count(x) || s3_parent.count(x)) {
                    if (out.per_target[static_cast<size_t>(ti)].min_ops > 6) {
                        out.per_target[static_cast<size_t>(ti)].min_ops = 6;
                        U64Set anc;
                        add_s3_ancestors(x, anc);
                        add_with_ancestors(y, L0, anc);
                        anc.insert(T);
                        out.per_target[static_cast<size_t>(ti)].best_witness_nodes.assign(anc.begin(), anc.end());
                    }
                    if (found6 < 40) {
                        add_s3_ancestors(x, extra_bridge_nodes);
                        add_with_ancestors(y, L0, extra_bridge_nodes);
                    }
                    ++found6;
                    out.per_target[static_cast<size_t>(ti)].witness_count++;
                }
            });
        }
    }

    // Cross-target differential & ratio bridges: |T_i - T_j|, T_i + T_j, exact T_i / T_j
    // Check if delta is in L0/S3, OR delta = x op y with x in S2, y in D0/D1!
    for (int i = 0; i < K; ++i) {
        for (int j = i + 1; j < K; ++j) {
            uint64_t a = pz.targets[static_cast<size_t>(i)];
            uint64_t b = pz.targets[static_cast<size_t>(j)];
            uint64_t cands[3];
            int nc = 0;
            uint64_t r = 0;
            if (a > b && safe_sub(a, b, vl, r)) cands[nc++] = r;
            if (b > a && safe_sub(b, a, vl, r)) cands[nc++] = r;
            if (safe_add(a, b, vl, r)) cands[nc++] = r;
            if (a >= b && safe_div(a, b, vl, r)) cands[nc++] = r;
            if (b > a && safe_div(b, a, vl, r)) cands[nc++] = r;

            for (int c = 0; c < nc; ++c) {
                uint64_t delta = cands[c];
                if (L0.cost.count(delta) || s3_parent.count(delta)) {
                    add_s3_ancestors(delta, extra_bridge_nodes);
                    continue;
                }
                // Check 1 step from S3 using D0/D1: delta = x op y with x in S3/L0, y in D0/D1
                int added = 0;
                for (uint64_t y : L0.d0) {
                    if (added >= 4) break;
                    for_each_inverse_op(delta, y, vl, [&](uint64_t x, char) {
                        if (added < 4 && (L0.cost.count(x) || s3_parent.count(x))) {
                            extra_bridge_nodes.insert(delta);
                            add_s3_ancestors(x, extra_bridge_nodes);
                            ++added;
                        }
                    });
                }
                for (uint64_t y : L0.d1) {
                    if (added >= 6) break;
                    for_each_inverse_op(delta, y, vl, [&](uint64_t x, char) {
                        if (added < 6 && (L0.cost.count(x) || s3_parent.count(x))) {
                            extra_bridge_nodes.insert(delta);
                            add_s3_ancestors(x, extra_bridge_nodes);
                            add_with_ancestors(y, L0, extra_bridge_nodes);
                            ++added;
                        }
                    });
                }
            }
        }
    }

    // Exact-division backward bridges for each target: d * T_i <= vl with d in D0 union D1
    for (int i = 0; i < K; ++i) {
        uint64_t T = pz.targets[static_cast<size_t>(i)];
        auto check_d = [&](uint64_t d) {
            if (d <= 1) return;
            uint64_t prod = 0;
            if (!safe_mul(d, T, vl, prod)) return;
            if (L0.cost.count(prod) || s3_parent.count(prod)) {
                add_s3_ancestors(prod, extra_bridge_nodes);
                add_with_ancestors(d, L0, extra_bridge_nodes);
                return;
            }
            int added = 0;
            for (uint64_t y : L0.d1) {
                if (added >= 3) break;
                for_each_inverse_op(prod, y, vl, [&](uint64_t x, char) {
                    if (added < 3 && (L0.cost.count(x) || s3_parent.count(x))) {
                        extra_bridge_nodes.insert(prod);
                        add_s3_ancestors(x, extra_bridge_nodes);
                        add_with_ancestors(y, L0, extra_bridge_nodes);
                        add_with_ancestors(d, L0, extra_bridge_nodes);
                        ++added;
                    }
                });
            }
        };
        for (uint64_t d : L0.d0) check_d(d);
        for (uint64_t d : L0.d1) check_d(d);
    }

    // Assemble prioritized Cold MILP candidate node set!
    U64Set selected;
    for (uint64_t v : pz.sv) selected.insert(v);
    for (uint64_t v : pz.targets) selected.insert(v);
    for (uint64_t v : L0.d1) selected.insert(v);

    // Ensure at least best witness for EVERY target is included
    for (int i = 0; i < K; ++i) {
        for (uint64_t v : out.per_target[static_cast<size_t>(i)].best_witness_nodes) {
            add_s3_ancestors(v, selected);
        }
    }

    // Count shared hubs and sort ALL hubs by (popcount(target_mask) desc, -min_depth, hits desc)
    struct RankedHub {
        uint64_t val = 0;
        int n_targets = 0;
        int min_depth = 99;
        uint32_t hits = 0;
    };
    std::vector<RankedHub> ranked;
    ranked.reserve(global_hubs.size());
    for (const auto& kv : global_hubs) {
        int nt = std::popcount(kv.second.target_mask);
        if (nt >= 2) out.shared_hubs_ge2++;
        if (nt >= 3) out.shared_hubs_ge3++;
        ranked.push_back({kv.first, nt, kv.second.min_depth, kv.second.hits});
    }
    std::sort(ranked.begin(), ranked.end(), [](const RankedHub& a, const RankedHub& b) {
        if (a.n_targets != b.n_targets) return a.n_targets > b.n_targets;
        if (a.min_depth != b.min_depth) return a.min_depth < b.min_depth;
        if (a.hits != b.hits) return a.hits > b.hits;
        return a.val < b.val;
    });

    // Add cross-target & exact-division bridges first (capped to 250 nodes)
    int br_added = 0;
    for (uint64_t v : extra_bridge_nodes) {
        if (br_added >= 250 || static_cast<int>(selected.size()) >= max_cold_nodes) break;
        if (selected.insert(v).second) ++br_added;
    }

    // Add top shared hubs + their ancestors
    for (const auto& h : ranked) {
        if (static_cast<int>(selected.size()) >= max_cold_nodes - 120) break;
        if (h.n_targets < 2) break;
        add_s3_ancestors(h.val, selected);
    }

    // Add diverse witnesses per target whose nodes overlap with already-selected hubs!
    for (int ti = 0; ti < K; ++ti) {
        auto& ws = per_target_w[static_cast<size_t>(ti)];
        std::sort(ws.begin(), ws.end(), [&](const WitnessRec& a, const WitnessRec& b) {
            int ov_a = 0, ov_b = 0;
            for (int k = 0; k < a.num_nodes; ++k) if (selected.count(a.nodes[static_cast<size_t>(k)])) ov_a++;
            for (int k = 0; k < b.num_nodes; ++k) if (selected.count(b.nodes[static_cast<size_t>(k)])) ov_b++;
            int net_a = a.total_ops - ov_a;
            int net_b = b.total_ops - ov_b;
            if (net_a != net_b) return net_a < net_b;
            return a.total_ops < b.total_ops;
        });
        int added_for_t = 0;
        for (const auto& w : ws) {
            if (added_for_t >= 25 || static_cast<int>(selected.size()) >= max_cold_nodes) break;
            for (int k = 0; k < w.num_nodes; ++k) selected.insert(w.nodes[static_cast<size_t>(k)]);
            ++added_for_t;
        }
    }

    // Fill remaining budget with remaining top ranked hubs
    for (const auto& h : ranked) {
        if (static_cast<int>(selected.size()) >= max_cold_nodes) break;
        selected.insert(h.val);
    }

    out.cold_candidates.assign(selected.begin(), selected.end());
    std::sort(out.cold_candidates.begin(), out.cold_candidates.end());
    out.elapsed_sec = elapsed_sec(t0);
    return out;
}

// Round-2 Iterative Expansion around a seed DAG value set U_seed:
// Enumerates D1(U_seed), checks ALL 1-op & 2-op bridges to targets and cross-target diffs,
// plus exact divisions (a*b)/d from U_seed, to build a compact high-leverage hypergraph.
inline std::vector<uint64_t> expand_around_seed(const PuzzleData& pz,
                                                const std::vector<uint64_t>& seed_vals,
                                                const std::vector<uint64_t>& extra_hubs,
                                                int max_nodes = 1100) {
    const uint64_t vl = pz.vl;
    U64Set seed_set(seed_vals.begin(), seed_vals.end());
    for (uint64_t v : pz.sv) seed_set.insert(v);
    for (uint64_t v : pz.targets) seed_set.insert(v);
    std::vector<uint64_t> U(seed_set.begin(), seed_set.end());

    // Build D1(U)
    U64IntMap d1_hits;
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>, SplitMix64Hash> d1_parent;
    d1_parent.reserve(U.size() * U.size() * 2);
    for (size_t i = 0; i < U.size(); ++i) {
        for (size_t j = i; j < U.size(); ++j) {
            for_each_pair_op(U[i], U[j], vl, [&](uint64_t r, char) {
                if (seed_set.count(r)) return;
                if (d1_parent.find(r) == d1_parent.end()) {
                    d1_parent.emplace(r, std::make_pair(U[i], U[j]));
                }
            });
        }
    }

    // Score each v in D1(U) by how many targets it reaches in 1 op from U (or from another D1(U))!
    U64IntMap score;
    for (uint64_t T : pz.targets) {
        // T = x op u with x in D1(U), u in U
        for (uint64_t u : U) {
            for_each_inverse_op(T, u, vl, [&](uint64_t x, char) {
                if (d1_parent.count(x)) score[x] += 10;
            });
        }
        // Exact division: d * T = x (x in D1(U)) with d in U
        for (uint64_t d : U) {
            if (d <= 1) continue;
            uint64_t prod = 0;
            if (safe_mul(d, T, vl, prod) && d1_parent.count(prod)) {
                score[prod] += 15;
            }
        }
    }
    // Check cross-target diffs |T_i - T_j| in D1(U) or 1 op from D1(U)
    for (size_t i = 0; i < pz.targets.size(); ++i) {
        for (size_t j = i + 1; j < pz.targets.size(); ++j) {
            uint64_t a = pz.targets[i], b = pz.targets[j];
            uint64_t diff = a > b ? (a - b) : (b - a);
            if (diff > 0 && diff <= vl) {
                if (d1_parent.count(diff)) score[diff] += 12;
                for (uint64_t u : U) {
                    for_each_inverse_op(diff, u, vl, [&](uint64_t x, char) {
                        if (d1_parent.count(x)) {
                            score[x] += 5;
                            score[diff] += 5;
                        }
                    });
                }
            }
        }
    }
    // Also check if x in D1(U) produces y in U via exact division or combines with D1(U) to hit targets
    std::vector<std::pair<int, uint64_t>> ranked;
    ranked.reserve(score.size());
    for (const auto& kv : score) ranked.emplace_back(kv.second, kv.first);
    std::sort(ranked.begin(), ranked.end(), [](auto a, auto b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    U64Set out = seed_set;
    for (const auto& kv : ranked) {
        if (static_cast<int>(out.size()) >= max_nodes - 300) break;
        out.insert(kv.second);
    }
    for (uint64_t h : extra_hubs) {
        if (static_cast<int>(out.size()) >= max_nodes) break;
        out.insert(h);
    }
    std::vector<uint64_t> res(out.begin(), out.end());
    std::sort(res.begin(), res.end());
    return res;
}

} // namespace lab_alg
