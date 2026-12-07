#pragma once

#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace elf {

struct HubCandidate {
    uint64_t val = 0;
    double score = 0.0;
    int degree = 0;
    std::vector<int> target_indices;
};

struct TargetEdge {
    int from = -1; // smaller/parent target index (in sorted targets)
    int to = -1;   // child target index
    double weight = 1e9; // estimated savings / cost
    uint64_t mult = 1;
    int64_t rem = 0;
};

struct PuzzleStructure {
    std::vector<uint64_t> sorted_targets;
    uint64_t max_target = 0;
    uint64_t min_target = 0;
    int max_bits = 0;
    int bit_spread = 0;
    double max_ratio = 0.0; // max_target / value_limit
    bool is_tiny = false;
    bool is_tight = false;
    bool looks_independent = false;
    int affine_link_count = 0;

    std::vector<HubCandidate> hubs;
    std::vector<uint64_t> shared_atoms; // frequent small prime/composite divisors of T_i +/- c
    std::vector<int> cluster_order;     // indices into sorted_targets
    std::vector<double> target_pin_val; // how useful target i is for later targets
    std::vector<std::vector<int>> children; // structural children of each target
};

// Continued fraction rational approximations p/q to num/den with q <= max_q.
inline void cf_approximants(uint64_t num, uint64_t den, uint64_t max_q,
                            std::vector<std::pair<uint64_t, uint64_t>>& out) {
    out.clear();
    if (den == 0) return;
    uint64_t a = num, b = den;
    uint64_t p0 = 0, p1 = 1;
    uint64_t q0 = 1, q1 = 0;
    for (int iter = 0; iter < 40 && b > 0; ++iter) {
        uint64_t q = a / b;
        uint64_t r = a % b;
        __uint128_t p2 = static_cast<__uint128_t>(q) * p1 + p0;
        __uint128_t q2 = static_cast<__uint128_t>(q) * q1 + q0;
        if (q2 > max_q || p2 > (1ULL << 40)) {
            // Also check best semi-convergent up to max_q
            if (q1 > 0 && q0 <= max_q) {
                uint64_t k = (max_q - q0) / q1;
                if (k >= 1) {
                    __uint128_t ps = static_cast<__uint128_t>(k) * p1 + p0;
                    __uint128_t qs = static_cast<__uint128_t>(k) * q1 + q0;
                    if (qs >= 1 && qs <= max_q && ps >= 1 && ps <= (1ULL << 40)) {
                        out.emplace_back(static_cast<uint64_t>(ps), static_cast<uint64_t>(qs));
                    }
                }
            }
            break;
        }
        p0 = p1; p1 = static_cast<uint64_t>(p2);
        q0 = q1; q1 = static_cast<uint64_t>(q2);
        if (p1 >= 1 && q1 >= 1) out.emplace_back(p1, q1);
        a = b;
        b = r;
    }
}

// Compute MDL compression gain (in bits) of a candidate hub divisor `d` across all targets.
inline double mdl_score_hub(const std::vector<uint64_t>& targets, uint64_t d,
                            std::vector<int>& out_indices) {
    out_indices.clear();
    if (d < 32) return -1e9;
    double logd = std::log2(static_cast<double>(d));

    std::vector<std::pair<double, int>> hits;
    hits.reserve(targets.size());
    for (int idx = 0; idx < static_cast<int>(targets.size()); ++idx) {
        uint64_t t = targets[idx];
        if (t * 2 < d) continue;
        uint64_t q = (t + d / 2) / d;
        if (q == 0) continue;
        __uint128_t prod = static_cast<__uint128_t>(q) * d;
        uint64_t ar = (prod >= t) ? static_cast<uint64_t>(prod - t)
                                  : static_cast<uint64_t>(t - prod);
        if (ar * 4 >= d) continue;
        double t_bits = std::log2(static_cast<double>(t) + 1.0);
        double q_bits = std::log2(static_cast<double>(q) + 1.0);
        double r_bits = (ar == 0) ? 0.0 : (std::log2(static_cast<double>(ar) + 1.0) + 1.5);
        double indiv = t_bits - (q_bits + r_bits + 2.0);
        if (indiv > 1.5) hits.emplace_back(indiv, idx);
    }
    if (hits.size() < 2) return -1e9;
    std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    double best_mdl = -1e9;
    size_t best_k = 0;
    double cum = 0.0;
    for (size_t k = 0; k < hits.size(); ++k) {
        cum += hits[k].first;
        if (k + 1 >= 2) {
            // Simple MDL penalty: log2(d) + 3 bits per chosen target
            double mdl = cum - logd - 3.0 * static_cast<double>(k + 1);
            if (mdl > best_mdl) {
                best_mdl = mdl;
                best_k = k + 1;
            }
        }
    }
    if (best_k < 2) return -1e9;
    out_indices.reserve(best_k);
    for (size_t k = 0; k < best_k; ++k) out_indices.push_back(hits[k].second);
    return best_mdl;
}

inline PuzzleStructure analyze_structure(const Puzzle& p) {
    PuzzleStructure st;
    st.sorted_targets = p.targets;
    std::sort(st.sorted_targets.begin(), st.sorted_targets.end());
    st.sorted_targets.erase(std::unique(st.sorted_targets.begin(), st.sorted_targets.end()),
                            st.sorted_targets.end());

    const int n = static_cast<int>(st.sorted_targets.size());
    if (n == 0) return st;

    st.min_target = st.sorted_targets.front();
    st.max_target = st.sorted_targets.back();
    st.max_bits = bit_len(st.max_target);
    st.bit_spread = st.max_bits - bit_len(st.min_target);
    st.max_ratio = (p.value_limit > 0)
        ? static_cast<double>(st.max_target) / static_cast<double>(p.value_limit)
        : 0.0;
    st.is_tiny = (p.value_limit <= 63 && n <= 16);
    st.is_tight = (st.max_ratio > 0.85);

    uint64_t max_sv = 0;
    for (uint64_t v : p.starting_values) max_sv = std::max(max_sv, v);

    st.target_pin_val.assign(n, 0.0);
    st.children.assign(n, {});

    // 1. Collect candidate structural hubs (GCDs, shifted ancestors, CF convergents q<=128, isqrt)
    FlatHashMap<uint8_t> cand_hub_set(512);
    std::vector<uint64_t> cand_hubs;
    cand_hubs.reserve(512);

    auto register_hub_cand = [&](uint64_t h) {
        if (h < 32 || h > p.value_limit) return;
        if (cand_hub_set.insert_if_absent(h, 1)) {
            cand_hubs.push_back(h);
        }
    };

    // Seed isqrt(T_i) and T_i themselves as candidate hubs
    for (int i = 0; i < n; ++i) {
        uint64_t ti = st.sorted_targets[i];
        if (ti >= 256) {
            uint64_t sq = isqrt_u64(ti);
            register_hub_cand(sq);
            if (sq + 1 <= p.value_limit) register_hub_cand(sq + 1);
        }
    }

    // Best parent edge for each target j
    std::vector<int> best_parent(n, -1);
    std::vector<double> best_edge_cost(n, 1e9);

    std::vector<std::pair<uint64_t, uint64_t>> approx;
    approx.reserve(48);

    for (int j = 0; j < n; ++j) {
        uint64_t tj = st.sorted_targets[j];
        int bj = bit_len(tj);
        for (int i = 0; i < j; ++i) {
            uint64_t ti = st.sorted_targets[i];
            if (ti == 0) continue;

            // (a) Exact GCD hub
            uint64_t g = std::gcd(ti, tj);
            if (g >= 64) {
                register_hub_cand(g);
            }

            // (b) Direct affine & shifted ancestor: tj = q * ti + r or tj = q * (ti +/- delta)
            uint64_t q = (tj + ti / 2) / ti;
            if (q >= 1 && q <= 100000) {
                __uint128_t prod = static_cast<__uint128_t>(q) * ti;
                uint64_t abs_rem = (prod >= tj) ? static_cast<uint64_t>(prod - tj)
                                                : static_cast<uint64_t>(tj - prod);
                int brem = (abs_rem == 0) ? 0 : bit_len(abs_rem);
                int bq = (q == 1) ? 0 : bit_len(q);
                if (q >= 2 && abs_rem > 0 && (abs_rem % q) == 0) {
                    uint64_t delta = abs_rem / q;
                    int bd = bit_len(delta);
                    if (bd + bq + 6 < bj) {
                        uint64_t anc = (prod > tj) ? (ti - delta) : (ti + delta);
                        if (anc >= 32 && anc <= p.value_limit) {
                            register_hub_cand(anc);
                        }
                        double est = static_cast<double>(bq + bd) / 4.5 + 2.0;
                        if (est < best_edge_cost[j]) {
                            best_edge_cost[j] = est;
                            best_parent[j] = i;
                        }
                    }
                }
                if (brem + bq + 6 < bj && abs_rem <= (ti / 4 + 100000ULL)) {
                    double est = static_cast<double>(bq + brem) / 4.5 + (q == 1 ? 1.0 : 2.0);
                    if (est < best_edge_cost[j]) {
                        best_edge_cost[j] = est;
                        best_parent[j] = i;
                    }
                    if (q <= 64 && abs_rem <= 100000) {
                        st.affine_link_count++;
                        st.target_pin_val[i] += std::max(1.0, static_cast<double>(bj - brem - bq));
                    }
                }
            }

            // (c) Continued fraction rational ancestor: tj / ti ~ p / q (up to q <= 128!)
            if (tj / ti <= 256) {
                cf_approximants(tj, ti, 128, approx);
                for (auto [pp, qq] : approx) {
                    if (qq == 0 || pp == 0 || pp > 4096) continue;
                    __uint128_t num_m = static_cast<__uint128_t>(ti) * qq + static_cast<__uint128_t>(tj) * pp;
                    __uint128_t den_m = static_cast<__uint128_t>(qq) * qq + static_cast<__uint128_t>(pp) * pp;
                    uint64_t h = static_cast<uint64_t>((num_m + den_m / 2) / den_m);
                    if (h < 64 || h > p.value_limit) continue;
                    __uint128_t e1 = static_cast<__uint128_t>(qq) * h;
                    __uint128_t e2 = static_cast<__uint128_t>(pp) * h;
                    uint64_t r1 = (e1 >= ti) ? static_cast<uint64_t>(e1 - ti) : static_cast<uint64_t>(ti - e1);
                    uint64_t r2 = (e2 >= tj) ? static_cast<uint64_t>(e2 - tj) : static_cast<uint64_t>(tj - e2);
                    if (r1 * 8 < h && r2 * 8 < h) {
                        register_hub_cand(h);
                    }
                }
            }
        }
    }

    // Score all candidate hubs via global MDL compression gain across all targets!
    std::vector<HubCandidate> scored_hubs;
    scored_hubs.reserve(64);
    std::vector<int> hit_idx;
    for (uint64_t h : cand_hubs) {
        double mdl = mdl_score_hub(st.sorted_targets, h, hit_idx);
        if (mdl > 8.0) {
            HubCandidate hc;
            hc.val = h;
            hc.score = mdl;
            hc.degree = static_cast<int>(hit_idx.size());
            hc.target_indices = hit_idx;
            scored_hubs.push_back(std::move(hc));
        }
    }
    std::sort(scored_hubs.begin(), scored_hubs.end(), [](const HubCandidate& a, const HubCandidate& b) {
        return a.score > b.score;
    });
    // Deduplicate near-multiples so top hubs are genuinely distinct scales
    std::vector<HubCandidate> pruned_hubs;
    for (auto& hc : scored_hubs) {
        bool redundant = false;
        for (const auto& kept : pruned_hubs) {
            uint64_t hi = std::max(hc.val, kept.val);
            uint64_t lo = std::min(hc.val, kept.val);
            if (lo > 0 && (hi % lo) == 0 && (hi / lo) <= 4) { redundant = true; break; }
            if (hi - lo <= 4) { redundant = true; break; }
        }
        if (!redundant) {
            pruned_hubs.push_back(std::move(hc));
            if (pruned_hubs.size() >= 12) break;
        }
    }
    st.hubs = std::move(pruned_hubs);

    // 2. Detect shared small prime/prime-power multiplicative atoms across T_i (and T_i +/- 1, 2)
    static constexpr uint64_t SMALL_PRIMES[] = {
        3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73,
        79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157,
        163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251
    };
    if (!st.is_tiny && n >= 6) {
        std::vector<std::pair<int, uint64_t>> atom_votes;
        for (uint64_t pr : SMALL_PRIMES) {
            if (pr > p.value_limit) break;
            int exact_cnt = 0;
            int near_cnt = 0;
            for (uint64_t t : st.sorted_targets) {
                uint64_t r = t % pr;
                if (r == 0) ++exact_cnt;
                else if (r <= 2 || pr - r <= 2) ++near_cnt;
            }
            // Significantly above random expectation `n / pr`!
            double exp_exact = static_cast<double>(n) / static_cast<double>(pr);
            if (exact_cnt >= 5 && static_cast<double>(exact_cnt) >= exp_exact * 2.5 + 3.0) {
                atom_votes.emplace_back(exact_cnt * 3 + near_cnt, pr);
            } else if (pr >= 11 && exact_cnt + near_cnt >= 8 &&
                       static_cast<double>(exact_cnt + near_cnt) >= (5.0 * n / static_cast<double>(pr)) * 2.2 + 4.0) {
                atom_votes.emplace_back(exact_cnt * 3 + near_cnt, pr);
            }
        }
        std::sort(atom_votes.begin(), atom_votes.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        for (size_t k = 0; k < std::min<size_t>(6, atom_votes.size()); ++k) {
            st.shared_atoms.push_back(atom_votes[k].second);
        }
    }

    // 3. Build structural forest & DFS cluster order (parents immediately before children)
    std::vector<int> roots;
    for (int j = 0; j < n; ++j) {
        if (best_parent[j] >= 0) {
            st.children[best_parent[j]].push_back(j);
            st.target_pin_val[best_parent[j]] += 10.0;
        } else {
            roots.push_back(j);
        }
    }

    std::vector<uint8_t> vis(n, 0);
    auto dfs = [&](auto&& self, int u) -> void {
        if (vis[u]) return;
        vis[u] = 1;
        st.cluster_order.push_back(u);
        auto& ch = st.children[u];
        std::sort(ch.begin(), ch.end(), [&](int a, int b) {
            return best_edge_cost[a] < best_edge_cost[b];
        });
        for (int v : ch) self(self, v);
    };
    for (int r : roots) dfs(dfs, r);
    for (int i = 0; i < n; ++i) {
        if (!vis[i]) dfs(dfs, i);
    }

    bool has_strong_hub = (!st.hubs.empty() && st.hubs[0].score >= 22.0);
    st.looks_independent = (!st.is_tiny && !has_strong_hub && st.shared_atoms.size() < 2 &&
                            max_sv > 50 && st.bit_spread <= 6 && st.affine_link_count <= 2);
    return st;
}

} // namespace elf
