#pragma once

// Mode 1: Cold-Start Recursive CF-PairHub + Min-Weight Matching + Bank Co-Design.
//
// Builds a compact, verified <= 48-register program purely from starting_values:
//   1. Precompute CF convergent & semi-convergent library for all C(n, 2) target pairs.
//   2. Multi-start co-designed 16-26 op small+mid bank B saturating [1, 2^20] AND
//      explicitly targeting high-frequency (q, r) & H-divisor atoms for this puzzle.
//   3. Exact pair-weight matrix + Min-Weight Matching (2-opt, solo-swap, split/merge, 3-opt).
//   4. Recursive Level-2 CF-PairHub over the n/2 hubs {H_1..H_{n/2}} -> meta-hubs G_k,
//      strictly keeping Level-2 only when cost_L2(H_a, H_b) < direct(H_a) + direct(H_b).
//   5. Sequential Rolling-Pool emission (|P| <= 42 -> peak_live_regs <= 47 <= 48),
//      plus 3D LLL triple upgrade check on expensive targets/solos.
//   6. Pure cold-start internal pair-rip self-polish (last 15% of budget, zero init CSV).

#include "arith.hpp"
#include "cf_convergents.hpp"
#include "cf_warm_opt.hpp"
#include "fast_cost_oracle.hpp"
#include "ssa_sched.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

namespace cf_pairhub {

struct ColdSynthStats {
    int best_ops = 0;
    int pre_self_polish_ops = 0;
    int best_peak = 0;
    int restarts = 0;
    int best_bank_ops = 0;
    int l1_pairs = 0;
    int l2_meta_pairs = 0;
    int l2_ops_saved = 0;
    int lll3_triples = 0;
    int solos = 0;
    double elapsed_sec = 0.0;
};

namespace cold_detail {

struct MatchingResult {
    std::vector<std::pair<int, int>> pairs;
    std::vector<int> solos;
    int total_weight = kInfCost;
};

// Solve Min-Weight General Matching (with optional solo vertices) over n <= 48 vertices
// via multi-start randomized greedy + exhaustive 2-opt, solo-pair swap, split/merge, and 3-opt.
inline MatchingResult solve_min_weight_matching(
    int n,
    const std::vector<std::vector<int>>& pair_w,
    const std::vector<int>& solo_w,
    std::mt19937_64& rng) {
    MatchingResult best;
    best.total_weight = kInfCost;
    if (n <= 0) {
        best.total_weight = 0;
        return best;
    }

    auto eval_partner = [&](const std::vector<int>& partner) -> int {
        int tot = 0;
        for (int i = 0; i < n; ++i) {
            int p = partner[static_cast<std::size_t>(i)];
            if (p < 0) {
                tot += solo_w[static_cast<std::size_t>(i)];
            } else if (i < p) {
                tot += pair_w[static_cast<std::size_t>(i)][static_cast<std::size_t>(p)];
            }
        }
        return tot;
    };

    // Pre-collect all beneficial edges (savings = solo_w[i] + solo_w[j] - pair_w[i][j])
    struct Edge {
        int u, v, saving;
    };
    std::vector<Edge> edges;
    edges.reserve(static_cast<std::size_t>(n * (n - 1) / 2));
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (pair_w[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] < kInfCost / 2) {
                int sav = solo_w[static_cast<std::size_t>(i)] +
                          solo_w[static_cast<std::size_t>(j)] -
                          pair_w[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
                edges.push_back(Edge{i, j, sav});
            }
        }
    }

    const int n_starts = 14;
    std::vector<int> partner(static_cast<std::size_t>(n), -1);

    for (int st = 0; st < n_starts; ++st) {
        std::fill(partner.begin(), partner.end(), -1);

        // Sort edges by saving (+ random jitter for st > 0)
        std::vector<std::pair<int, std::size_t>> ord;
        ord.reserve(edges.size());
        for (std::size_t ei = 0; ei < edges.size(); ++ei) {
            int noise = (st == 0) ? 0 : static_cast<int>(rng() % 7) - 3;
            ord.push_back({edges[ei].saving + noise, ei});
        }
        std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });

        for (const auto& item : ord) {
            const std::size_t ei = item.second;
            if (edges[ei].saving <= 0 && st % 2 == 0) continue;
            int u = edges[ei].u, v = edges[ei].v;
            if (partner[static_cast<std::size_t>(u)] < 0 &&
                partner[static_cast<std::size_t>(v)] < 0) {
                partner[static_cast<std::size_t>(u)] = v;
                partner[static_cast<std::size_t>(v)] = u;
            }
        }

        // Local search to strict local optimum: merge, split, solo-pair swap, 2-opt, 3-opt
        bool improved = true;
        int iter = 0;
        while (improved && ++iter < 100) {
            improved = false;

            // 1. Merge two solos (u, v)
            for (int u = 0; u < n; ++u) {
                if (partner[static_cast<std::size_t>(u)] >= 0) continue;
                for (int v = u + 1; v < n; ++v) {
                    if (partner[static_cast<std::size_t>(v)] >= 0) continue;
                    int pw = pair_w[static_cast<std::size_t>(u)][static_cast<std::size_t>(v)];
                    int sw = solo_w[static_cast<std::size_t>(u)] + solo_w[static_cast<std::size_t>(v)];
                    if (pw < sw) {
                        partner[static_cast<std::size_t>(u)] = v;
                        partner[static_cast<std::size_t>(v)] = u;
                        improved = true;
                        break;
                    }
                }
            }

            // 2. Split a harmful pair (u, v) -> solo u + solo v
            for (int u = 0; u < n; ++u) {
                int v = partner[static_cast<std::size_t>(u)];
                if (v < u) continue;
                int pw = pair_w[static_cast<std::size_t>(u)][static_cast<std::size_t>(v)];
                int sw = solo_w[static_cast<std::size_t>(u)] + solo_w[static_cast<std::size_t>(v)];
                if (sw < pw) {
                    partner[static_cast<std::size_t>(u)] = -1;
                    partner[static_cast<std::size_t>(v)] = -1;
                    improved = true;
                }
            }

            // 3. Solo-pair swap: (a, b) + c -> (a, c) + b or (b, c) + a
            for (int c = 0; c < n; ++c) {
                if (partner[static_cast<std::size_t>(c)] >= 0) continue;
                for (int a = 0; a < n; ++a) {
                    int b = partner[static_cast<std::size_t>(a)];
                    if (b < a) continue;
                    int cur = pair_w[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] +
                              solo_w[static_cast<std::size_t>(c)];
                    int w1 = pair_w[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)] +
                             solo_w[static_cast<std::size_t>(b)];
                    int w2 = pair_w[static_cast<std::size_t>(b)][static_cast<std::size_t>(c)] +
                             solo_w[static_cast<std::size_t>(a)];
                    if (w1 < cur && w1 <= w2) {
                        partner[static_cast<std::size_t>(a)] = c;
                        partner[static_cast<std::size_t>(c)] = a;
                        partner[static_cast<std::size_t>(b)] = -1;
                        improved = true;
                        break;
                    } else if (w2 < cur) {
                        partner[static_cast<std::size_t>(b)] = c;
                        partner[static_cast<std::size_t>(c)] = b;
                        partner[static_cast<std::size_t>(a)] = -1;
                        improved = true;
                        break;
                    }
                }
            }

            // 4. 2-opt pair swap: (a,b)+(c,d) -> (a,c)+(b,d) or (a,d)+(b,c)
            for (int a = 0; a < n; ++a) {
                int b = partner[static_cast<std::size_t>(a)];
                if (b < a) continue;
                for (int c = a + 1; c < n; ++c) {
                    int d = partner[static_cast<std::size_t>(c)];
                    if (d < c || c == b || d == b) continue;
                    int cur = pair_w[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] +
                              pair_w[static_cast<std::size_t>(c)][static_cast<std::size_t>(d)];
                    int w1 = pair_w[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)] +
                             pair_w[static_cast<std::size_t>(b)][static_cast<std::size_t>(d)];
                    int w2 = pair_w[static_cast<std::size_t>(a)][static_cast<std::size_t>(d)] +
                             pair_w[static_cast<std::size_t>(b)][static_cast<std::size_t>(c)];
                    if (w1 < cur && w1 <= w2) {
                        partner[static_cast<std::size_t>(a)] = c;
                        partner[static_cast<std::size_t>(c)] = a;
                        partner[static_cast<std::size_t>(b)] = d;
                        partner[static_cast<std::size_t>(d)] = b;
                        b = c;
                        improved = true;
                    } else if (w2 < cur) {
                        partner[static_cast<std::size_t>(a)] = d;
                        partner[static_cast<std::size_t>(d)] = a;
                        partner[static_cast<std::size_t>(b)] = c;
                        partner[static_cast<std::size_t>(c)] = b;
                        b = d;
                        improved = true;
                    }
                }
            }

            // 5. 3-opt cycle swap over matched pairs when n <= 36
            if (!improved && n <= 36) {
                std::vector<std::pair<int, int>> ps;
                for (int i = 0; i < n; ++i) {
                    if (partner[static_cast<std::size_t>(i)] > i) {
                        ps.push_back({i, partner[static_cast<std::size_t>(i)]});
                    }
                }
                const int m = static_cast<int>(ps.size());
                bool found3 = false;
                for (int i = 0; i < m && !found3; ++i) {
                    auto [a, b] = ps[static_cast<std::size_t>(i)];
                    for (int j = i + 1; j < m && !found3; ++j) {
                        auto [c, d] = ps[static_cast<std::size_t>(j)];
                        for (int k = j + 1; k < m && !found3; ++k) {
                            auto [e, f] = ps[static_cast<std::size_t>(k)];
                            int cur = pair_w[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] +
                                      pair_w[static_cast<std::size_t>(c)][static_cast<std::size_t>(d)] +
                                      pair_w[static_cast<std::size_t>(e)][static_cast<std::size_t>(f)];
                            const std::array<std::array<std::pair<int, int>, 3>, 8> perms = {{
                                {{{a, c}, {b, e}, {d, f}}},
                                {{{a, c}, {b, f}, {d, e}}},
                                {{{a, d}, {b, e}, {c, f}}},
                                {{{a, d}, {b, f}, {c, e}}},
                                {{{a, e}, {b, c}, {d, f}}},
                                {{{a, e}, {b, d}, {c, f}}},
                                {{{a, f}, {b, c}, {d, e}}},
                                {{{a, f}, {b, d}, {c, e}}}
                            }};
                            for (const auto& pr : perms) {
                                int w = pair_w[static_cast<std::size_t>(pr[0].first)][static_cast<std::size_t>(pr[0].second)] +
                                        pair_w[static_cast<std::size_t>(pr[1].first)][static_cast<std::size_t>(pr[1].second)] +
                                        pair_w[static_cast<std::size_t>(pr[2].first)][static_cast<std::size_t>(pr[2].second)];
                                if (w < cur) {
                                    for (auto [x, y] : pr) {
                                        partner[static_cast<std::size_t>(x)] = y;
                                        partner[static_cast<std::size_t>(y)] = x;
                                    }
                                    improved = true;
                                    found3 = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        int tw = eval_partner(partner);
        if (tw < best.total_weight) {
            best.total_weight = tw;
            best.pairs.clear();
            best.solos.clear();
            for (int i = 0; i < n; ++i) {
                int p = partner[static_cast<std::size_t>(i)];
                if (p < 0) best.solos.push_back(i);
                else if (i < p) best.pairs.push_back({i, p});
            }
        }
    }
    return best;
}

// Build a co-designed small+mid bank B (16..26 ops beyond starting_values) tailored
// to the puzzle's CF (q, r) frequency table and H-scale anchor needs.
inline std::vector<RecipeStep> build_codesigned_bank(
    const PuzzleRecord& pz,
    int target_bank_ops,
    const FlatU64Map<int>& hot_qr_freq,
    const std::vector<RecipeStep>* parent_bank,
    std::mt19937_64& rng) {
    const uint64_t limit = pz.spec.value_limit;
    std::vector<RecipeStep> bank;
    bank.reserve(static_cast<std::size_t>(target_bank_ops + 4));

    std::vector<uint64_t> vals;
    FlatU64Map<uint8_t> in_b;
    in_b.reserve(64);

    auto push_val = [&](uint64_t v) {
        if (v >= 1 && v <= limit && in_b.emplace_if_absent(v, 1)) {
            vals.push_back(v);
        }
    };
    for (uint64_t s : pz.spec.starting_values) push_val(s);

    auto add_step = [&](uint64_t a, uint64_t b, Op op) -> bool {
        uint64_t v = 0;
        if (!eval_op(op, a, b, limit, v)) return false;
        if (in_b.contains(v)) return false;
        bank.push_back(RecipeStep{v, a, b, op});
        push_val(v);
        return true;
    };

    // Evolutionary mutation: inherit a prefix of parent_bank if provided
    if (parent_bank != nullptr && !parent_bank->empty()) {
        int keep = std::max(4, static_cast<int>(parent_bank->size()) - static_cast<int>(2 + rng() % 5));
        keep = std::min(keep, target_bank_ops - 2);
        for (int i = 0; i < keep && i < static_cast<int>(parent_bank->size()); ++i) {
            const auto& st = (*parent_bank)[static_cast<std::size_t>(i)];
            if (in_b.contains(st.a) && in_b.contains(st.b)) {
                add_step(st.a, st.b, st.op);
            }
        }
    } else {
        // Phase A: Fast small-atom bootstrap (1, 2, 3, 5/6/7, small coprime ladder)
        if (!in_b.contains(1) && !vals.empty()) {
            add_step(vals[0], vals[0], Op::Div);
        }
        if (static_cast<int>(bank.size()) < target_bank_ops && !in_b.contains(2) && in_b.contains(1)) {
            add_step(1, 1, Op::Add);
        }
        if (static_cast<int>(bank.size()) < target_bank_ops && !in_b.contains(3) && in_b.contains(1) && in_b.contains(2)) {
            add_step(2, 1, Op::Add);
        }
        if (static_cast<int>(bank.size()) < target_bank_ops && !in_b.contains(5) && in_b.contains(2) && in_b.contains(3)) {
            add_step(3, 2, Op::Add);
        }
        if (static_cast<int>(bank.size()) < target_bank_ops && !in_b.contains(7) && in_b.contains(2) && in_b.contains(5)) {
            add_step(5, 2, Op::Add);
        }
        // Build diverse small coprime chain (4..8 ops)
        int small_ops = std::min(target_bank_ops - 4, 6 + static_cast<int>(rng() % 5));
        for (int s = 0; s < small_ops && static_cast<int>(bank.size()) < target_bank_ops; ++s) {
            // Collect small candidates in D1(vals) inside target bit band
            int want_bits = 3 + (s * 2);  // progresses 3b -> 5b -> 7b -> 9b -> 11b -> 13b -> 15b
            uint64_t lo = (want_bits > 2) ? (uint64_t{1} << (want_bits - 2)) : 2;
            uint64_t hi = uint64_t{1} << std::min(want_bits + 2, 20);

            struct Cand { uint64_t v, a, b; Op op; int score; };
            std::vector<Cand> cands;
            const std::size_t nv = vals.size();
            for (std::size_t i = 0; i < nv; ++i) {
                uint64_t a = vals[i];
                for (std::size_t j = i; j < nv; ++j) {
                    uint64_t b = vals[j];
                    auto try_op = [&](uint64_t x, uint64_t y, Op op) {
                        uint64_t r = 0;
                        if (!eval_op(op, x, y, limit, r)) return;
                        if (in_b.contains(r) || r < lo || r > hi) return;
                        int sc = 10;
                        if (r & 1ULL) sc += 3;  // prefer odd/coprime atoms for richer D1/D2
                        if (const int* fr = hot_qr_freq.find(r)) sc += (*fr) * 8;
                        // Prefer distinct bit length from existing small bank values
                        int rbl = bit_len(r);
                        bool dup_bl = false;
                        for (uint64_t ex : vals) {
                            if (bit_len(ex) == rbl) { dup_bl = true; break; }
                        }
                        if (!dup_bl) sc += 5;
                        sc += static_cast<int>(rng() % 9);
                        cands.push_back(Cand{r, x, y, op, sc});
                    };
                    try_op(a, b, Op::Add);
                    try_op(a, b, Op::Mul);
                    if (b > a) try_op(b, a, Op::Sub);
                    else if (a > b) try_op(a, b, Op::Sub);
                }
            }
            if (cands.empty()) break;
            auto best_it = std::max_element(cands.begin(), cands.end(),
                                            [](const Cand& x, const Cand& y) { return x.score < y.score; });
            add_step(best_it->a, best_it->b, best_it->op);
        }
    }

    // Phase B: Co-designed puzzle-adapted atoms + mid-scale H-anchors!
    // Desired mid-scale anchors sit around [2^13 .. 2^(mb/2 + 4)] so bilinear H = x*y +/- z hits cheap y, z.
    const int anchor_max_bits = std::clamp(pz.max_target_bits / 2 + 4, 20, 34);
    while (static_cast<int>(bank.size()) < target_bank_ops) {
        int remaining = target_bank_ops - static_cast<int>(bank.size());
        bool want_mid_anchor = (remaining <= 4);

        struct Cand { uint64_t v, a, b; Op op; int score; };
        std::vector<Cand> cands;
        const std::size_t nv = vals.size();
        for (std::size_t i = 0; i < nv; ++i) {
            uint64_t a = vals[i];
            for (std::size_t j = i; j < nv; ++j) {
                uint64_t b = vals[j];
                auto try_op = [&](uint64_t x, uint64_t y, Op op) {
                    uint64_t r = 0;
                    if (!eval_op(op, x, y, limit, r)) return;
                    if (in_b.contains(r)) return;
                    int bl = bit_len(r);
                    if (want_mid_anchor) {
                        if (bl < 13 || bl > anchor_max_bits) return;
                    } else {
                        if (bl < 4 || bl > 22) return;
                    }
                    int sc = 0;
                    if (const int* fr = hot_qr_freq.find(r)) sc += (*fr) * 15;
                    // Reward hitting small neighborhood of hot_qr_freq via +/- existing bank values
                    for (std::size_t k = 0; k < std::min<std::size_t>(nv, 12); ++k) {
                        uint64_t v = vals[k];
                        if (r > v) {
                            if (const int* f1 = hot_qr_freq.find(r - v)) sc += (*f1) * 4;
                        }
                        if (r <= limit - v) {
                            if (const int* f2 = hot_qr_freq.find(r + v)) sc += (*f2) * 4;
                        }
                    }
                    if (r & 1ULL) sc += 2;
                    // Spread across bit lengths
                    int same_bl = 0;
                    for (uint64_t ex : vals) {
                        if (bit_len(ex) == bl) ++same_bl;
                    }
                    sc += std::max(0, 6 - same_bl * 3);
                    sc += static_cast<int>(rng() % 11);
                    cands.push_back(Cand{r, x, y, op, sc});
                };
                try_op(a, b, Op::Add);
                try_op(a, b, Op::Mul);
                if (b > a) try_op(b, a, Op::Sub);
                else if (a > b) try_op(a, b, Op::Sub);
                if (a > 1 && b % a == 0) try_op(b, a, Op::Div);
                if (b > 1 && a % b == 0) try_op(a, b, Op::Div);
            }
        }
        if (cands.empty()) break;
        auto best_it = std::max_element(cands.begin(), cands.end(),
                                        [](const Cand& x, const Cand& y) { return x.score < y.score; });
        add_step(best_it->a, best_it->b, best_it->op);
    }

    return bank;
}

}  // namespace cold_detail

inline SchedOutcome cf_cold_synthesize(
    const PuzzleRecord& pz,
    double time_budget_sec,
    uint64_t seed,
    ColdSynthStats& stats) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    auto elapsed = [&]() -> double {
        return std::chrono::duration<double>(Clock::now() - t0).count();
    };

    stats = ColdSynthStats{};
    std::mt19937_64 rng(seed ^ splitmix64(pz.spec.value_limit));

    // Collect unique non-start targets
    FlatU64Map<uint8_t> start_set;
    start_set.reserve(pz.spec.starting_values.size() + 8);
    for (uint64_t s : pz.spec.starting_values) start_set.emplace_if_absent(s, 1);

    std::vector<uint64_t> targets;
    FlatU64Map<uint8_t> seen_t;
    seen_t.reserve(pz.spec.targets.size() + 8);
    for (uint64_t t : pz.spec.targets) {
        if (!start_set.contains(t) && seen_t.emplace_if_absent(t, 1)) {
            targets.push_back(t);
        }
    }
    const int n = static_cast<int>(targets.size());

    if (n == 0) {
        SchedOutcome empty_out;
        empty_out.valid = true;
        empty_out.length = 0;
        empty_out.peak_live_regs = 0;
        stats.elapsed_sec = elapsed();
        return empty_out;
    }

    const uint64_t limit = pz.spec.value_limit;
    // Dirichlet optimal balance is q ~ 2^(B/3); keep q <= 2^23 so (q, r) stay dense in D1/D2!
    const int max_q_bits = std::clamp(pz.max_target_bits / 3 + 3, 15, 23);

    // ------------------------------------------------------------------
    // Step 1: Precompute CF candidate library for all C(n, 2) pairs
    //         AND build puzzle-specific hot (q, r) frequency table!
    // ------------------------------------------------------------------
    std::vector<std::vector<std::vector<PairHubCandidate>>> cf_lib(
        static_cast<std::size_t>(n),
        std::vector<std::vector<PairHubCandidate>>(static_cast<std::size_t>(n)));

    FlatU64Map<int> hot_qr_freq;
    hot_qr_freq.reserve(16384);
    auto bump_freq = [&](uint64_t v) {
        if (v >= 2 && v <= (uint64_t{1} << 22)) {
            if (int* p = hot_qr_freq.find(v)) ++(*p);
            else hot_qr_freq.emplace_if_absent(v, 1);
        }
    };

    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            auto cands = generate_cf_pair_candidates(
                targets[static_cast<std::size_t>(i)],
                targets[static_cast<std::size_t>(j)],
                limit, max_q_bits, 110, nullptr);
            for (std::size_t k = 0; k < std::min<std::size_t>(cands.size(), 12); ++k) {
                bump_freq(cands[k].q_u);
                bump_freq(cands[k].q_v);
                bump_freq(cands[k].r_u);
                bump_freq(cands[k].r_v);
            }
            cf_lib[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = std::move(cands);
        }
    }

    // Budget split: 55% multi-start cold synthesis, 45% pure-cold internal pair-rip self-polish
    const double cold_limit = std::max(0.4, time_budget_sec * 0.55);
    const double hard_cold_limit = std::max(cold_limit + 1.0, time_budget_sec * 0.85);

    SchedOutcome best_out;
    best_out.length = kInfCost;
    std::vector<RecipeStep> best_bank_steps;
    FastCostOracle oracle;

    // ------------------------------------------------------------------
    // Step 2: Multi-Start Co-Designed Bank + Recursive 2-Level CF-PairHub
    // ------------------------------------------------------------------
    while (elapsed() < cold_limit || (!best_out.valid && elapsed() < hard_cold_limit)) {
        if (best_out.valid && stats.restarts >= 1 && elapsed() >= cold_limit) break;
        ++stats.restarts;

        // Vary bank size across [15..23] ops so bank + rolling pool leaves ample register headroom
        int min_b = (pz.max_target_bits >= 54) ? 16 : 15;
        int max_b = (pz.max_target_bits >= 54) ? 23 : 22;
        int bank_ops = min_b + static_cast<int>(rng() % static_cast<uint64_t>(max_b - min_b + 1));

        const std::vector<RecipeStep>* parent =
            (!best_bank_steps.empty() && (stats.restarts % 2 == 0)) ? &best_bank_steps : nullptr;

        std::vector<RecipeStep> bank = cold_detail::build_codesigned_bank(
            pz, bank_ops, hot_qr_freq, parent, rng);

        std::vector<uint64_t> pool_vals = pz.spec.starting_values;
        pool_vals.reserve(48);
        for (const auto& st : bank) pool_vals.push_back(st.val);

        oracle.build(pool_vals, limit, true, 180000);

        // --------------------------------------------------------------
        // Step 3: Score all C(n, 2) target pairs + solos against Bank B
        // --------------------------------------------------------------
        std::vector<int> solo_w(static_cast<std::size_t>(n), kInfCost);
        for (int i = 0; i < n; ++i) {
            std::vector<RecipeStep> tmp;
            FlatU64Map<uint8_t> kn;
            int sc = oracle.synthesize(targets[static_cast<std::size_t>(i)], 10, tmp, kn, true);
            solo_w[static_cast<std::size_t>(i)] = sc;
        }

        std::vector<std::vector<int>> pair_w(
            static_cast<std::size_t>(n),
            std::vector<int>(static_cast<std::size_t>(n), kInfCost));
        std::vector<std::vector<PairHubCandidate>> best_cand(
            static_cast<std::size_t>(n),
            std::vector<PairHubCandidate>(static_cast<std::size_t>(n)));

        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                const auto& cands = cf_lib[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
                if (cands.empty()) continue;

                // Quick-rank top 6 candidates by table cost
                struct QScore { int est; std::size_t idx; };
                std::vector<QScore> qs;
                qs.reserve(cands.size());
                for (std::size_t ci = 0; ci < cands.size(); ++ci) {
                    const auto& c = cands[ci];
                    int est = static_cast<int>(c.emit_ops) +
                              (c.q_u > 1 ? oracle.quick_cost(c.q_u) : 0) +
                              (c.q_v > 1 ? oracle.quick_cost(c.q_v) : 0) +
                              (c.r_u > 0 ? oracle.quick_cost(c.r_u) : 0) +
                              (c.r_v > 0 ? oracle.quick_cost(c.r_v) : 0) +
                              oracle.quick_cost(c.H);
                    qs.push_back(QScore{est, ci});
                }
                std::size_t top_k = std::min<std::size_t>(qs.size(), 6);
                std::partial_sort(qs.begin(), qs.begin() + static_cast<std::ptrdiff_t>(top_k), qs.end(),
                                  [](const QScore& a, const QScore& b) { return a.est < b.est; });

                int best_pw = kInfCost;
                PairHubCandidate chosen;
                std::vector<RecipeStep> qr_steps;
                FlatU64Map<uint8_t> kn;
                for (std::size_t t = 0; t < top_k; ++t) {
                    const auto& c = cands[qs[t].idx];
                    int qr_cost = oracle.eval_pair_qr_only(c, 20, qr_steps, kn, false);
                    if (qr_cost >= kInfCost && t < 2) {
                        qr_cost = oracle.eval_pair_qr_only(c, 28, qr_steps, kn, true);
                    }
                    if (qr_cost >= kInfCost) continue;
                    // Fast H cost estimate (exact if <= 4 ops, else bit-length estimate)
                    std::vector<RecipeStep> h_tmp;
                    FlatU64Map<uint8_t> h_kn = kn;
                    int hc = oracle.synthesize(c.H, 4, h_tmp, h_kn, false);
                    if (hc >= kInfCost) {
                        int hbl = bit_len(c.H);
                        hc = (hbl <= 28) ? 4 : ((hbl <= 38) ? 5 : 6);
                    }
                    int tot = qr_cost + hc;
                    if (tot < best_pw) {
                        best_pw = tot;
                        chosen = c;
                    }
                }
                if (best_pw < kInfCost) {
                    pair_w[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = best_pw;
                    pair_w[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = best_pw;
                    best_cand[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = chosen;
                }
            }
        }

        auto match1 = cold_detail::solve_min_weight_matching(n, pair_w, solo_w, rng);

        // --------------------------------------------------------------
        // Step 4: Recursive Level-2 CF-PairHub over the m matched hubs!
        // --------------------------------------------------------------
        const int m = static_cast<int>(match1.pairs.size());
        std::vector<uint64_t> hubs(static_cast<std::size_t>(m), 0);
        std::vector<int> hub_direct_w(static_cast<std::size_t>(m), kInfCost);

        for (int a = 0; a < m; ++a) {
            auto [u, v] = match1.pairs[static_cast<std::size_t>(a)];
            hubs[static_cast<std::size_t>(a)] = best_cand[static_cast<std::size_t>(u)][static_cast<std::size_t>(v)].H;
            std::vector<RecipeStep> tmp;
            FlatU64Map<uint8_t> kn;
            hub_direct_w[static_cast<std::size_t>(a)] = oracle.synthesize(
                hubs[static_cast<std::size_t>(a)], 8, tmp, kn, true);
        }

        std::vector<std::vector<int>> l2_pair_w(
            static_cast<std::size_t>(m),
            std::vector<int>(static_cast<std::size_t>(m), kInfCost));
        std::vector<std::vector<PairHubCandidate>> l2_best_cand(
            static_cast<std::size_t>(m),
            std::vector<PairHubCandidate>(static_cast<std::size_t>(m)));

        if (m >= 2) {
            for (int a = 0; a < m; ++a) {
                for (int b = a + 1; b < m; ++b) {
                    uint64_t Ha = hubs[static_cast<std::size_t>(a)];
                    uint64_t Hb = hubs[static_cast<std::size_t>(b)];
                    if (Ha == Hb) {
                        // Exact identical hub! 0 extra cost for second hub!
                        l2_pair_w[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] = hub_direct_w[static_cast<std::size_t>(a)];
                        l2_pair_w[static_cast<std::size_t>(b)][static_cast<std::size_t>(a)] = hub_direct_w[static_cast<std::size_t>(a)];
                        PairHubCandidate eq;
                        eq.q_u = 1; eq.q_v = 1; eq.H = Ha; eq.r_u = 0; eq.r_v = 0; eq.emit_ops = 0;
                        l2_best_cand[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] = eq;
                        continue;
                    }
                    int direct_sum = hub_direct_w[static_cast<std::size_t>(a)] +
                                     hub_direct_w[static_cast<std::size_t>(b)];
                    if (direct_sum <= 4) continue;  // Cannot beat 4 ops with a 2-level meta-hub

                    int l2_q_bits = std::clamp(bit_len(std::max(Ha, Hb)) / 3 + 3, 12, 19);
                    std::vector<RecipeStep> l2_steps;
                    PairHubCandidate l2_c;
                    int l2_ops = detail::search_best_pair_on_oracle(
                        Ha, Hb, limit, l2_q_bits, oracle, direct_sum - 1, l2_steps, &l2_c);
                    if (l2_ops < direct_sum) {
                        l2_pair_w[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] = l2_ops;
                        l2_pair_w[static_cast<std::size_t>(b)][static_cast<std::size_t>(a)] = l2_ops;
                        l2_best_cand[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] = l2_c;
                    }
                }
            }
        }

        auto match2 = cold_detail::solve_min_weight_matching(m, l2_pair_w, hub_direct_w, rng);
        int cur_l2_meta_pairs = static_cast<int>(match2.pairs.size());
        int cur_l2_saved = 0;
        for (auto [a, b] : match2.pairs) {
            cur_l2_saved += (hub_direct_w[static_cast<std::size_t>(a)] +
                             hub_direct_w[static_cast<std::size_t>(b)] -
                             l2_pair_w[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)]);
        }

        // --------------------------------------------------------------
        // Step 5: Sequential Rolling-Pool Emission (|P| <= 42)
        // --------------------------------------------------------------
        std::vector<RecipeStep> full_dag = bank;
        std::vector<uint64_t> rolling_pool = pool_vals;
        const std::size_t static_pool_sz = pool_vals.size();
        const std::size_t max_rolling_pool = 35;  // leaves >=13 scratch regs -> instant <=46 peak!
        FastCostOracle roll_oracle = oracle;
        int emits_since_rebuild = 0;

        auto admit_to_rolling = [&](uint64_t v) {
            if (v <= 1 || v > limit || roll_oracle.in_v(v)) return;
            if (rolling_pool.size() < max_rolling_pool) {
                rolling_pool.push_back(v);
            } else if (rolling_pool.size() > static_pool_sz) {
                // FIFO eviction inside the rolling tail (static bank stays intact!)
                rolling_pool.erase(rolling_pool.begin() + static_cast<std::ptrdiff_t>(static_pool_sz));
                rolling_pool.push_back(v);
            }
        };

        auto maybe_rebuild_rolling = [&]() {
            if (++emits_since_rebuild >= 3) {
                roll_oracle.build(rolling_pool, limit, true, 100000);
                emits_since_rebuild = 0;
            }
        };

        auto emit_l1_pair_given_hub = [&](int u, int v, const PairHubCandidate& c, bool hub_already_emitted) {
            uint64_t Tu = targets[static_cast<std::size_t>(u)];
            uint64_t Tv = targets[static_cast<std::size_t>(v)];
            if (!hub_already_emitted) {
                // Re-search pair against current enriched rolling pool!
                std::vector<RecipeStep> best_p_steps;
                PairHubCandidate new_c = c;
                int direct_cur = roll_oracle.eval_pair_candidate(Tu, Tv, c, 32, best_p_steps, true);
                std::vector<RecipeStep> alt_steps;
                int alt_ops = detail::search_best_pair_on_oracle(
                    Tu, Tv, limit, max_q_bits, roll_oracle, direct_cur - 1, alt_steps, &new_c);
                if (alt_ops < direct_cur) {
                    best_p_steps = std::move(alt_steps);
                }
                full_dag.insert(full_dag.end(), best_p_steps.begin(), best_p_steps.end());
                admit_to_rolling(new_c.H);
                admit_to_rolling(Tu);
                admit_to_rolling(Tv);
            } else {
                // Hub c.H is ALREADY emitted by Level-2 meta-hub G! Synthesize (q_u,q_v,r_u,r_v) + emit!
                std::vector<RecipeStep> qr_steps;
                FlatU64Map<uint8_t> kn;
                roll_oracle.eval_pair_qr_only(c, 24, qr_steps, kn, true);
                full_dag.insert(full_dag.end(), qr_steps.begin(), qr_steps.end());
                auto emit1 = [&](uint64_t T, uint64_t q, uint64_t r, bool is_add) {
                    uint64_t p = c.H;
                    if (q > 1) {
                        p = q * c.H;
                        full_dag.push_back(RecipeStep{p, q, c.H, Op::Mul});
                    }
                    if (r > 0) {
                        full_dag.push_back(RecipeStep{T, p, r, is_add ? Op::Add : Op::Sub});
                    }
                };
                emit1(Tu, c.q_u, c.r_u, c.add_u);
                emit1(Tv, c.q_v, c.r_v, c.add_v);
                admit_to_rolling(c.H);
                admit_to_rolling(Tu);
            }
            maybe_rebuild_rolling();
        };

        // 5a. Emit Level-2 meta-hub pairs first: G -> (H_a, H_b) -> (T1,T2), (T3,T4)
        for (auto [a, b] : match2.pairs) {
            auto [u1, v1] = match1.pairs[static_cast<std::size_t>(a)];
            auto [u2, v2] = match1.pairs[static_cast<std::size_t>(b)];
            const auto& ca = best_cand[static_cast<std::size_t>(u1)][static_cast<std::size_t>(v1)];
            const auto& cb = best_cand[static_cast<std::size_t>(u2)][static_cast<std::size_t>(v2)];
            const auto& l2c = l2_best_cand[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)];

            std::vector<RecipeStep> l2_steps;
            if (ca.H == cb.H) {
                FlatU64Map<uint8_t> kn;
                roll_oracle.synthesize(ca.H, 10, l2_steps, kn, true);
            } else {
                roll_oracle.eval_pair_candidate(ca.H, cb.H, l2c, 28, l2_steps, true);
            }
            full_dag.insert(full_dag.end(), l2_steps.begin(), l2_steps.end());
            admit_to_rolling(l2c.H);

            emit_l1_pair_given_hub(u1, v1, ca, true);
            emit_l1_pair_given_hub(u2, v2, cb, true);
        }

        // 5b. Emit remaining Level-1 pairs (not paired at Level 2)
        for (int a : match2.solos) {
            auto [u, v] = match1.pairs[static_cast<std::size_t>(a)];
            emit_l1_pair_given_hub(u, v, best_cand[static_cast<std::size_t>(u)][static_cast<std::size_t>(v)], false);
        }

        // 5c. Emit solos (upgrading any 3 solos to a 3D LLL triple hub if cheaper!)
        int cur_lll3 = 0;
        std::vector<int> rem_solos = match1.solos;
        if (rem_solos.size() >= 3) {
            std::array<uint64_t, 3> T3 = {
                targets[static_cast<std::size_t>(rem_solos[0])],
                targets[static_cast<std::size_t>(rem_solos[1])],
                targets[static_cast<std::size_t>(rem_solos[2])]
            };
            int sum3 = solo_w[static_cast<std::size_t>(rem_solos[0])] +
                       solo_w[static_cast<std::size_t>(rem_solos[1])] +
                       solo_w[static_cast<std::size_t>(rem_solos[2])];
            auto tcands = generate_lll3_triple_candidates(T3, limit, max_q_bits + 2, 24);
            int best3 = sum3;
            std::vector<RecipeStep> best3_steps;
            std::vector<RecipeStep> tmp3;
            for (const auto& tc : tcands) {
                int ops = roll_oracle.eval_triple_candidate(T3, tc, best3 - 1, tmp3, false);
                if (ops < best3) {
                    best3 = ops;
                    best3_steps = tmp3;
                }
            }
            if (best3 < sum3) {
                full_dag.insert(full_dag.end(), best3_steps.begin(), best3_steps.end());
                rem_solos.erase(rem_solos.begin(), rem_solos.begin() + 3);
                ++cur_lll3;
            }
        }
        for (int si : rem_solos) {
            std::vector<RecipeStep> s_steps;
            FlatU64Map<uint8_t> kn;
            roll_oracle.synthesize(targets[static_cast<std::size_t>(si)], 12, s_steps, kn, true);
            full_dag.insert(full_dag.end(), s_steps.begin(), s_steps.end());
            admit_to_rolling(targets[static_cast<std::size_t>(si)]);
            maybe_rebuild_rolling();
        }

        // Schedule & strictly verify <= 48 registers!
        SchedOutcome so = schedule_and_verify_dag(
            pz, full_dag, false, seed + static_cast<uint64_t>(stats.restarts) * 131ULL);
        if (so.valid &&
            (!best_out.valid || so.length < best_out.length ||
             (so.length == best_out.length && so.peak_live_regs < best_out.peak_live_regs))) {
            best_out = so;
            best_bank_steps = bank;
            stats.best_ops = so.length;
            stats.pre_self_polish_ops = so.length;
            stats.best_peak = so.peak_live_regs;
            stats.best_bank_ops = static_cast<int>(bank.size());
            stats.l1_pairs = m;
            stats.l2_meta_pairs = cur_l2_meta_pairs;
            stats.l2_ops_saved = cur_l2_saved;
            stats.lll3_triples = cur_lll3;
            stats.solos = static_cast<int>(rem_solos.size());
        }
    }

    // Guaranteed <= 10-register binary fallback if all restarts failed <= 48 scheduling
    if (!best_out.valid) {
        std::vector<RecipeStep> fb_dag;
        FlatU64Map<uint8_t> in_fb;
        for (uint64_t s : pz.spec.starting_values) in_fb.emplace_if_absent(s, 1);
        if (!in_fb.contains(1) && !pz.spec.starting_values.empty()) {
            uint64_t s0 = pz.spec.starting_values[0];
            fb_dag.push_back(RecipeStep{1, s0, s0, Op::Div});
            in_fb.emplace_if_absent(1, 1);
        }
        if (limit >= 2 && !in_fb.contains(2)) {
            fb_dag.push_back(RecipeStep{2, 1, 1, Op::Add});
            in_fb.emplace_if_absent(2, 1);
        }
        for (uint64_t t : targets) {
            if (in_fb.contains(t)) continue;
            // Pure binary double-and-add (uses only 1 live accumulator + {1, 2} -> peak <= 5 regs!)
            int top = bit_len(t) - 1;
            uint64_t acc = 1;
            for (int b = top - 1; b >= 0; --b) {
                uint64_t nxt = acc * 2;
                if (!in_fb.contains(nxt)) {
                    fb_dag.push_back(RecipeStep{nxt, acc, acc, Op::Add});
                    in_fb.emplace_if_absent(nxt, 1);
                }
                acc = nxt;
                if ((t >> b) & 1ULL) {
                    uint64_t nxt1 = acc + 1;
                    if (!in_fb.contains(nxt1)) {
                        fb_dag.push_back(RecipeStep{nxt1, acc, 1, Op::Add});
                        in_fb.emplace_if_absent(nxt1, 1);
                    }
                    acc = nxt1;
                }
            }
        }
        SchedOutcome so = schedule_and_verify_dag(pz, fb_dag, false, seed + 55555ULL);
        if (so.valid) {
            best_out = so;
            stats.best_ops = so.length;
            stats.pre_self_polish_ops = so.length;
            stats.best_peak = so.peak_live_regs;
            stats.best_bank_ops = 2;
        }
    }

    // ------------------------------------------------------------------
    // Step 6: Pure Cold-Start Internal Pair-Rip Self-Polish (no init CSV!)
    // ------------------------------------------------------------------
    double rem_sec = time_budget_sec - elapsed();
    if (best_out.valid && rem_sec > 0.5) {
        WarmOptStats wstats;
        SchedOutcome polished = cf_warm_optimize(
            pz, best_out.program, rem_sec, seed + 777777ULL, wstats);
        if (polished.valid &&
            (polished.length < best_out.length ||
             (polished.length == best_out.length && polished.peak_live_regs < best_out.peak_live_regs))) {
            best_out = polished;
            stats.best_ops = best_out.length;
            stats.best_peak = best_out.peak_live_regs;
            stats.lll3_triples += wstats.triple_wins;
            stats.l2_meta_pairs += wstats.quad_wins;
            stats.l2_ops_saved += wstats.quad_ops_saved;
        }
    }

    stats.elapsed_sec = elapsed();
    return best_out;
}

}  // namespace cf_pairhub
