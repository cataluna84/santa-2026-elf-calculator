#pragma once

// Module 1: Exact Generator-Inversion Compiler for `shared` (and structured `S_out` of `mixed`).
// Recovers latent atoms {a_0..a_{K-1}}, builds atoms with Joint Binary/NAF-Prefix-Harvesting
// Chains, emits degree-2 monomials + shifted hubs, and solves the Minimum-Cost Directed Steiner /
// Spanning DAG over target-to-target affine, exact-div rational, and shared-CF edges.

#include "common.hpp"
#include "dag_builder.hpp"
#include "nt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace struct_inv {

struct SharedTelemetry {
    std::vector<uint64_t> atoms;
    int mdl_hubs_found = 0;
    int prefix_hits = 0;
    int monomials_used = 0;
    int exact_div_edges = 0;
    int target_to_target_edges = 0;
    int cf_ancestors_used = 0;
    std::string winning_strategy;
};

struct DerivationEdge {
    enum class Type : uint8_t { Affine = 0, ExactDiv = 1, LinComb = 2 };
    Type type = Type::Affine;
    uint64_t parent = 0;
    uint64_t parent2 = 0;   // for LinComb: parent +- parent2 +- rem
    uint64_t mult_p = 1;    // q in Affine, p in ExactDiv: (p * parent + rem) / div_b
    uint64_t div_b = 1;     // >1 for ExactDiv
    int64_t rem = 0;        // signed residual
    bool rem_after_div = false;  // true => (p * parent) / b + rem; false => (p * parent + rem) / b
    double score = 1e9;
};

// Find the lowest-cost derivation of target t from any node in pool (plus optional LinComb pairs)
inline DerivationEdge best_derivation_from_pool(
    uint64_t t,
    const ValueDag& vd,
    const std::vector<uint64_t>& parents,
    bool allow_exact_div,
    uint64_t value_limit) {
    DerivationEdge best;
    best.score = 1e9;

    // 0-op / 1-op check first
    if (vd.has(t)) {
        best.score = 0.0;
        best.parent = t;
        return best;
    }
    if (vd.is_d1(t)) {
        best.score = 1.0;
        best.parent = t;
        return best;
    }

    auto cost_small = [&](uint64_t c) -> double {
        if (c == 0) return 0.0;
        if (vd.has(c)) return 0.0;
        if (vd.is_d1(c)) return 1.0;
        if (c <= 32) return 1.8;
        if (c <= 256) return 2.4;
        if (c <= 4096) return 3.2;
        if (c <= 65536) return 4.2;
        return 2.0 + 0.55 * static_cast<double>(bit_len(c));
    };

    // 1) Affine edges: t = q * X + r (including q = 1 delta)
    for (uint64_t X : parents) {
        if (X < 16 || X > t * 2ULL) continue;
        auto [q, r] = signed_divmod(t, X);
        if (q == 0 || q > 200000ULL) continue;
        uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
        if (ar * 4ULL >= X && q > 1) continue;
        u128 qX = static_cast<u128>(q) * X;
        if (qX > value_limit) continue;
        double sc = (q == 1 ? 0.0 : (1.0 + cost_small(q))) +
                    (ar == 0 ? 0.0 : (1.0 + cost_small(ar)));
        if (sc < best.score) {
            best.type = DerivationEdge::Type::Affine;
            best.parent = X;
            best.mult_p = q;
            best.div_b = 1;
            best.rem = r;
            best.score = sc;
        }
    }

    // 2) Exact-division edges: t = (p * X + r) / b OR t = (p * X) / b + r
    if (allow_exact_div) {
        static constexpr uint64_t divs[] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24, 30, 32, 36};
        for (uint64_t X : parents) {
            if (X < 1024) continue;
            // Only test parents within reasonable ratio of t
            if (X > t * 36ULL || t > X * 512ULL) continue;
            for (uint64_t b : divs) {
                u128 tb = static_cast<u128>(t) * b;
                if (tb > value_limit) continue;
                uint64_t tb64 = static_cast<uint64_t>(tb);
                auto [p, r] = signed_divmod(tb64, X);
                if (p == 0 || p > 1024ULL) continue;
                if (gcd_u64(p, b) != 1) continue;  // reduced fraction only
                u128 pX = static_cast<u128>(p) * X;
                if (pX > value_limit) continue;
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                // Option A: (p * X + r) / b = t (exact!)
                if (ar <= 65536ULL) {
                    double sc = (p == 1 ? 0.0 : (1.0 + cost_small(p))) +
                                (ar == 0 ? 0.0 : (1.0 + cost_small(ar))) +
                                1.0 + cost_small(b);
                    if (sc < best.score) {
                        best.type = DerivationEdge::Type::ExactDiv;
                        best.parent = X;
                        best.mult_p = p;
                        best.div_b = b;
                        best.rem = r;
                        best.rem_after_div = false;
                        best.score = sc;
                    }
                }
                // Option B: (p * X) / b + r2 = t if b | (p * X)
                if ((pX % b) == 0) {
                    uint64_t qv = static_cast<uint64_t>(pX / b);
                    int64_t r2 = static_cast<int64_t>(t) - static_cast<int64_t>(qv);
                    uint64_t ar2 = static_cast<uint64_t>(r2 < 0 ? -r2 : r2);
                    if (ar2 <= 65536ULL) {
                        double sc = (p == 1 ? 0.0 : (1.0 + cost_small(p))) +
                                    1.0 + cost_small(b) +
                                    (ar2 == 0 ? 0.0 : (1.0 + cost_small(ar2)));
                        if (sc < best.score) {
                            best.type = DerivationEdge::Type::ExactDiv;
                            best.parent = X;
                            best.mult_p = p;
                            best.div_b = b;
                            best.rem = r2;
                            best.rem_after_div = true;
                            best.score = sc;
                        }
                    }
                }
            }
        }
    }

    // 3) Linear combinations of two large parents: t = X1 +- X2 +- r
    // (catches T[3] = T[10] - T[9] and similar)
    std::size_t plim = std::min<std::size_t>(parents.size(), 40);
    for (std::size_t i = 0; i < plim; ++i) {
        uint64_t x1 = parents[i];
        if (x1 < 65536) continue;
        for (std::size_t j = i + 1; j < plim; ++j) {
            uint64_t x2 = parents[j];
            if (x2 < 65536) continue;
            uint64_t s = 0;
            if (safe_add(x1, x2, value_limit, s)) {
                uint64_t ar = abs_diff_u64(t, s);
                if (ar <= 4096) {
                    double sc = 1.0 + (ar == 0 ? 0.0 : (1.0 + cost_small(ar)));
                    if (sc < best.score) {
                        best.type = DerivationEdge::Type::LinComb;
                        best.parent = x1;
                        best.parent2 = x2;
                        best.mult_p = 1;  // '+'
                        best.div_b = 1;
                        best.rem = static_cast<int64_t>(t) - static_cast<int64_t>(s);
                        best.score = sc;
                    }
                }
            }
            uint64_t hi = std::max(x1, x2);
            uint64_t lo = std::min(x1, x2);
            if (hi > lo) {
                uint64_t df = hi - lo;
                uint64_t ar = abs_diff_u64(t, df);
                if (ar <= 4096) {
                    double sc = 1.0 + (ar == 0 ? 0.0 : (1.0 + cost_small(ar)));
                    if (sc < best.score) {
                        best.type = DerivationEdge::Type::LinComb;
                        best.parent = hi;
                        best.parent2 = lo;
                        best.mult_p = 0;  // '-'
                        best.div_b = 1;
                        best.rem = static_cast<int64_t>(t) - static_cast<int64_t>(df);
                        best.score = sc;
                    }
                }
            }
        }
    }

    return best;
}

// Emit a chosen DerivationEdge into vd (assuming parent(s) are already in vd)
inline void emit_derivation_edge(
    uint64_t t,
    const DerivationEdge& edge,
    ValueDag& vd,
    const std::unordered_set<uint64_t>& want_pool) {
    if (vd.has(t) || vd.try_d1(t)) return;
    if (edge.score >= 1e8 || edge.parent == 0 || !vd.has(edge.parent)) {
        vd.synth_number(t, &want_pool, 0);
        return;
    }

    if (edge.type == DerivationEdge::Type::Affine) {
        uint64_t base = edge.parent;
        if (edge.mult_p > 1) {
            vd.synth_number(edge.mult_p, &want_pool, 0);
            uint64_t prod = 0;
            if (safe_mul(edge.mult_p, edge.parent, vd.limit, prod)) {
                vd.insert_unchecked(prod);
                base = prod;
            }
        }
        if (edge.rem != 0) {
            uint64_t ar = static_cast<uint64_t>(edge.rem < 0 ? -edge.rem : edge.rem);
            vd.synth_number(ar, &want_pool, 0);
        }
        (void)base;
        if (!vd.try_d1(t)) vd.synth_number(t, &want_pool, 0);
        return;
    }

    if (edge.type == DerivationEdge::Type::ExactDiv) {
        uint64_t cur = edge.parent;
        if (edge.mult_p > 1) {
            vd.synth_number(edge.mult_p, &want_pool, 0);
            uint64_t prod = 0;
            if (safe_mul(edge.mult_p, edge.parent, vd.limit, prod)) {
                vd.insert_unchecked(prod);
                cur = prod;
            }
        }
        vd.synth_number(edge.div_b, &want_pool, 0);
        if (!edge.rem_after_div) {
            if (edge.rem != 0) {
                uint64_t ar = static_cast<uint64_t>(edge.rem < 0 ? -edge.rem : edge.rem);
                vd.synth_number(ar, &want_pool, 0);
                uint64_t adj = 0;
                bool ok = (edge.rem > 0) ? safe_add(cur, ar, vd.limit, adj)
                                         : safe_sub(cur, ar, vd.limit, adj);
                if (ok) vd.insert_unchecked(adj);
            }
            if (!vd.try_d1(t)) vd.synth_number(t, &want_pool, 0);
        } else {
            uint64_t qv = 0;
            if (safe_div_exact(cur, edge.div_b, vd.limit, qv)) vd.insert_unchecked(qv);
            if (edge.rem != 0) {
                uint64_t ar = static_cast<uint64_t>(edge.rem < 0 ? -edge.rem : edge.rem);
                vd.synth_number(ar, &want_pool, 0);
            }
            if (!vd.try_d1(t)) vd.synth_number(t, &want_pool, 0);
        }
        return;
    }

    if (edge.type == DerivationEdge::Type::LinComb) {
        if (vd.has(edge.parent) && vd.has(edge.parent2)) {
            uint64_t comb = 0;
            bool ok = (edge.mult_p == 1)
                          ? safe_add(edge.parent, edge.parent2, vd.limit, comb)
                          : safe_sub(edge.parent, edge.parent2, vd.limit, comb);
            if (ok) {
                vd.insert_unchecked(comb);
                if (edge.rem != 0) {
                    uint64_t ar = static_cast<uint64_t>(edge.rem < 0 ? -edge.rem : edge.rem);
                    vd.synth_number(ar, &want_pool, 0);
                }
            }
        }
        if (!vd.try_d1(t)) vd.synth_number(t, &want_pool, 0);
    }
}

// Core Steiner/Spanning DAG builder for a subset of targets `subset_T` on top of an initial ValueDag
inline void compile_shared_subset_into_dag(
    const PuzzleData& pz,
    const std::vector<uint64_t>& subset_T,
    const std::vector<MdlHub>& hubs,
    const std::vector<uint64_t>& atoms,
    int strategy_id,
    ValueDag& vd,
    SharedTelemetry& tel) {
    // strategy_id:
    //   0 = Atom-Monomial + Prefix-Chain + Target-Steiner (with exact-div)
    //   1 = MDL-Hub + CF-Ancestor + Target-Steiner (with exact-div)
    //   2 = Hybrid Atom + Shifted-Monomial + MDL-Hub Steiner (with exact-div)
    //   3 = Pure Target-Spanning + Top-Hub Steiner (no forced atoms)
    const bool use_atoms = (strategy_id == 0 || strategy_id == 2) && !atoms.empty();
    const bool use_mdl_hubs = (strategy_id == 1 || strategy_id == 2 || strategy_id == 3);
    const bool allow_exact_div = true;

    std::vector<uint64_t> T = subset_T;
    std::sort(T.begin(), T.end());
    T.erase(std::unique(T.begin(), T.end()), T.end());

    // Step 1: Collect candidate hubs & degree-2 monomials + pre-harvest M_want (needed q, |r|, common factors)
    std::vector<uint64_t> cand_monomials;
    if (use_atoms) {
        for (std::size_t i = 0; i < atoms.size(); ++i) {
            for (std::size_t j = i; j < atoms.size(); ++j) {
                uint64_t m = 0;
                if (safe_mul(atoms[i], atoms[j], pz.value_limit, m)) {
                    cand_monomials.push_back(m);
                }
            }
        }
    }

    std::unordered_set<uint64_t> m_want;
    std::unordered_map<uint64_t, int> factor_votes;
    auto harvest_qr = [&](uint64_t X) {
        for (uint64_t t : T) {
            if (t * 2ULL < X) continue;
            auto [q, r] = signed_divmod(t, X);
            uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
            if (q >= 1 && q <= 100000ULL && ar * 64ULL < X) {
                if (q >= 2 && q <= 65536ULL) {
                    m_want.insert(q);
                    // Also harvest common factors of multipliers (e.g. 606 from 2424, 5454, 7272, 8484!)
                    if (q >= 64) {
                        for (uint64_t d = 2; d <= 36; ++d) {
                            if (q % d == 0 && q / d >= 32) factor_votes[q / d]++;
                        }
                    }
                }
                if (ar >= 2 && ar <= 65536ULL) m_want.insert(ar);
            }
        }
    };
    for (uint64_t m : cand_monomials) harvest_qr(m);
    for (std::size_t i = 0; i < std::min<std::size_t>(16, hubs.size()); ++i) {
        harvest_qr(hubs[i].d);
    }
    for (const auto& [f, cnt] : factor_votes) {
        if (cnt >= 2) m_want.insert(f);
    }

    // Step 2: Synthesize atoms via Joint Binary/NAF-Prefix-Harvesting Chains
    std::vector<uint64_t> active_hubs;
    std::unordered_set<uint64_t> hub_seen;
    auto add_hub = [&](uint64_t h) {
        if (h >= 16 && h <= pz.value_limit && hub_seen.insert(h).second) {
            active_hubs.push_back(h);
        }
    };

    if (use_atoms) {
        // Order atoms to build smallest/most-prefix-sharing first
        std::vector<uint64_t> ordered_atoms = atoms;
        std::sort(ordered_atoms.begin(), ordered_atoms.end());
        for (uint64_t a : ordered_atoms) {
            tel.prefix_hits += vd.synth_atom_with_prefixes(a, m_want);
            add_hub(a);
        }
        // Emit degree-2 monomials that actually explain >= 1 target tightly
        for (uint64_t m : cand_monomials) {
            int hits = 0;
            for (uint64_t t : T) {
                if (t * 2ULL < m) continue;
                auto [q, r] = signed_divmod(t, m);
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                if (q >= 1 && q <= 100000ULL && ar * 64ULL < m) ++hits;
            }
            if (hits >= 1) {
                vd.insert_unchecked(m);
                add_hub(m);
                tel.monomials_used++;
            }
        }
    }

    // Step 3: Select high-utility MDL / CF-ancestor / shifted-monomial hubs
    if (use_mdl_hubs) {
        int max_commit = (strategy_id == 1) ? 8 : (strategy_id == 2 ? 5 : 4);
        int committed = 0;
        for (const auto& h : hubs) {
            if (committed >= max_commit) break;
            if (h.mdl < 14.0 || h.hits.size() < 2) continue;
            // Skip if already in V or trivial shift/multiple of an active hub unless it covers >= 3 targets cleanly
            if (vd.has(h.d)) {
                add_hub(h.d);
                continue;
            }
            // Check if h.d is a tight shifted version of an active monomial (e.g. a2*a4 + 118)
            bool built_cheap = false;
            for (uint64_t ah : active_hubs) {
                uint64_t diff = abs_diff_u64(h.d, ah);
                if (diff >= 1 && diff <= 4096ULL) {
                    vd.synth_number(diff, &m_want, 0);
                    if (vd.try_d1(h.d)) {
                        add_hub(h.d);
                        built_cheap = true;
                        ++committed;
                        ++tel.cf_ancestors_used;
                        break;
                    }
                }
            }
            if (built_cheap) continue;

            // Only build brand-new large hub from scratch if its MDL is strong and not already explained by active_hubs
            int unexplained = 0;
            for (const auto& hh : h.hits) {
                if (hh.target_idx < 0 || hh.target_idx >= static_cast<int>(T.size())) continue;
                uint64_t tv = T[static_cast<std::size_t>(hh.target_idx)];
                auto ed = best_derivation_from_pool(tv, vd, active_hubs, allow_exact_div, pz.value_limit);
                if (ed.score > 4.5) ++unexplained;
            }
            if (unexplained >= 2 && (h.mdl >= 20.0 || unexplained >= 3)) {
                // Build h.d: prefer deriving from active_hubs or prefix-chain
                auto hed = best_derivation_from_pool(h.d, vd, active_hubs, allow_exact_div, pz.value_limit);
                if (hed.score < 6.0) {
                    emit_derivation_edge(h.d, hed, vd, m_want);
                } else {
                    vd.synth_atom_with_prefixes(h.d, m_want);
                }
                if (vd.has(h.d)) {
                    add_hub(h.d);
                    ++committed;
                    ++tel.cf_ancestors_used;
                }
            }
        }
    }

    // Step 4: Pre-detect shared intermediate multiples q1 * H across >= 2 targets (Steiner nodes!)
    // E.g. if T[15] = 18 * a4^2 + 39 and T[27] = 1250 * (18 * a4^2) + ..., share 18 * a4^2!
    std::vector<uint64_t> steiner_cands;
    for (uint64_t H : active_hubs) {
        if (H < 65536ULL) continue;
        std::vector<uint64_t> qs;
        for (uint64_t t : T) {
            if (t * 2ULL < H) continue;
            auto [q, r] = signed_divmod(t, H);
            uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
            if (q >= 2 && q <= 100000ULL && ar * 64ULL < H) qs.push_back(q);
        }
        if (qs.size() < 2) continue;
        std::sort(qs.begin(), qs.end());
        for (std::size_t i = 0; i < qs.size(); ++i) {
            int mult_cnt = 0;
            for (std::size_t j = i + 1; j < qs.size(); ++j) {
                if (qs[j] % qs[i] == 0) ++mult_cnt;
            }
            if (mult_cnt >= 1 && qs[i] >= 2 && qs[i] <= 4096) {
                uint64_t st = 0;
                if (safe_mul(qs[i], H, pz.value_limit, st) && !vd.has(st)) {
                    steiner_cands.push_back(st);
                }
            }
        }
    }

    // Step 5: Iterative Minimum-Cost Directed Steiner / Spanning DAG Growth over all uncovered targets!
    std::vector<uint64_t> uncov;
    for (uint64_t t : T) {
        if (!vd.has(t)) uncov.push_back(t);
    }

    // Add already-built values >= 16 as candidate parents
    std::vector<uint64_t> parents = active_hubs;
    for (uint64_t v : vd.vals) {
        if (v >= 16 && hub_seen.insert(v).second) parents.push_back(v);
    }

    // Batch-plan small constants for the easy/cleanest targets first while growing the spanning DAG
    std::unordered_set<uint64_t> target_set(T.begin(), T.end());
    while (!uncov.empty()) {
        // First drain any 0-op or 1-op uncovered targets immediately
        bool any_d1 = true;
        while (any_d1) {
            any_d1 = false;
            std::vector<uint64_t> next_u;
            for (uint64_t t : uncov) {
                if (vd.try_d1(t)) {
                    any_d1 = true;
                    if (hub_seen.insert(t).second) parents.push_back(t);
                } else {
                    next_u.push_back(t);
                }
            }
            uncov.swap(next_u);
        }
        if (uncov.empty()) break;

        // Evaluate best derivation edge for every remaining uncovered target
        int best_idx = -1;
        DerivationEdge best_edge;
        best_edge.score = 1e9;
        std::vector<uint64_t> batch_smalls;

        for (int idx = 0; idx < static_cast<int>(uncov.size()); ++idx) {
            uint64_t t = uncov[static_cast<std::size_t>(idx)];
            auto ed = best_derivation_from_pool(t, vd, parents, allow_exact_div, pz.value_limit);
            // Slightly prefer smaller targets first so they can serve as parents for larger targets
            double tie_sc = ed.score + 0.001 * static_cast<double>(bit_len(t));
            if (tie_sc < best_edge.score) {
                best_edge = ed;
                best_edge.score = tie_sc;
                best_idx = idx;
            }
            if (ed.score < 6.0) {
                if (ed.mult_p >= 2 && ed.mult_p <= 4096) batch_smalls.push_back(ed.mult_p);
                if (ed.div_b >= 2 && ed.div_b <= 64) batch_smalls.push_back(ed.div_b);
                uint64_t ar = static_cast<uint64_t>(ed.rem < 0 ? -ed.rem : ed.rem);
                if (ar >= 2 && ar <= 4096) batch_smalls.push_back(ar);
            }
        }

        // If we haven't pre-synthesized shared small multipliers/residuals yet and batch_smalls has repeats,
        // synthesize any constant appearing >= 2 times via Joint Hcub D1/D2 first!
        if (!batch_smalls.empty()) {
            std::unordered_map<uint64_t, int> freq;
            for (uint64_t c : batch_smalls) {
                if (!vd.has(c)) freq[c]++;
            }
            std::vector<uint64_t> shared_c;
            for (const auto& [c, cnt] : freq) {
                if (cnt >= 2) shared_c.push_back(c);
            }
            if (!shared_c.empty()) {
                vd.synth_small_batch(shared_c, m_want);
                // Re-evaluate after adding shared constants
                best_idx = -1;
                best_edge.score = 1e9;
                for (int idx = 0; idx < static_cast<int>(uncov.size()); ++idx) {
                    uint64_t t = uncov[static_cast<std::size_t>(idx)];
                    auto ed = best_derivation_from_pool(t, vd, parents, allow_exact_div, pz.value_limit);
                    double tie_sc = ed.score + 0.001 * static_cast<double>(bit_len(t));
                    if (tie_sc < best_edge.score) {
                        best_edge = ed;
                        best_edge.score = tie_sc;
                        best_idx = idx;
                    }
                }
            }
        }

        if (best_idx < 0) best_idx = 0;
        uint64_t chosen_t = uncov[static_cast<std::size_t>(best_idx)];
        uncov.erase(uncov.begin() + best_idx);

        if (best_edge.score < 12.0) {
            if (best_edge.type == DerivationEdge::Type::ExactDiv) tel.exact_div_edges++;
            if (target_set.count(best_edge.parent)) tel.target_to_target_edges++;
            emit_derivation_edge(chosen_t, best_edge, vd, m_want);
        } else {
            // Check if a Steiner intermediate helps before fallback
            vd.synth_number(chosen_t, &m_want, 0);
        }

        if (vd.has(chosen_t) && hub_seen.insert(chosen_t).second) {
            parents.push_back(chosen_t);
        }
        // Also harvest any new large intermediates produced into parents
        for (std::size_t k = vd.vals.size(); k > 0 && k + 8 > vd.vals.size(); --k) {
            uint64_t v = vd.vals[k - 1];
            if (v >= 1024 && hub_seen.insert(v).second) parents.push_back(v);
        }
    }
    // Commit top shared Steiner intermediate multiples (if not already present) when they help targets
    for (std::size_t k = 0; k < std::min<std::size_t>(4, steiner_cands.size()); ++k) {
        if (vd.try_d1(steiner_cands[k])) {
            tel.cf_ancestors_used++;
        }
    }
}

// Top-level Module 1 Cold Compiler for a full puzzle (4-strategy portfolio + local polish)
inline CompileOutcome compile_shared_cold(
    const PuzzleData& pz,
    uint64_t seed,
    SharedTelemetry& best_tel) {
    auto hubs = discover_mdl_hubs(pz.targets, seed, 96, 8.0);
    auto atoms = extract_latent_atoms(pz.targets, hubs, 6);

    CompileOutcome best;
    static const char* kStratNames[4] = {
        "M1_atom_monomial_steiner",
        "M1_mdl_hub_cf_steiner",
        "M1_hybrid_atom_hub_steiner",
        "M1_target_spanning_steiner",
    };

    for (int sid = 0; sid < 4; ++sid) {
        if (sid == 0 && atoms.empty()) continue;
        ValueDag vd;
        vd.init(pz);
        SharedTelemetry tel;
        tel.atoms = atoms;
        tel.mdl_hubs_found = static_cast<int>(hubs.size());
        tel.winning_strategy = kStratNames[sid];

        compile_shared_subset_into_dag(pz, pz.targets, hubs, atoms, sid, vd, tel);
        auto co = schedule_and_verify(pz, vd.vals, kStratNames[sid], false);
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
