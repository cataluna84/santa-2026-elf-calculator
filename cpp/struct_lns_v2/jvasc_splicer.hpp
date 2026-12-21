#pragma once

// Clean-room C++20 Module 2: Warm-Seeded Joint Vector Addition-Subtraction Chain (JVASC)
// Synthesizer with Exact Division (`/`) + Rational-Ratio Graph Splicer + Internal Smooth-Core Compaction.

#include "common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace struct_lns {

inline constexpr int kMaxBasisDim = 16;

struct ExpVec {
    std::array<uint8_t, kMaxBasisDim> e{};
    int dim = 0;

    bool is_zero() const noexcept {
        for (int i = 0; i < dim; ++i) {
            if (e[static_cast<size_t>(i)] != 0) return false;
        }
        return true;
    }

    int l1() const noexcept {
        int s = 0;
        for (int i = 0; i < dim; ++i) s += e[static_cast<size_t>(i)];
        return s;
    }

    bool operator==(const ExpVec& o) const noexcept {
        if (dim != o.dim) return false;
        for (int i = 0; i < dim; ++i) {
            if (e[static_cast<size_t>(i)] != o.e[static_cast<size_t>(i)]) return false;
        }
        return true;
    }
};

struct ExpVecHash {
    size_t operator()(const ExpVec& v) const noexcept {
        u64 h = 14695981039346656037ULL ^ static_cast<u64>(v.dim);
        for (int i = 0; i < v.dim; ++i) {
            h ^= static_cast<u64>(v.e[static_cast<size_t>(i)]);
            h *= 1099511628211ULL;
        }
        return static_cast<size_t>(h);
    }
};

inline bool exp_ge(const ExpVec& a, const ExpVec& b) noexcept {
    for (int i = 0; i < a.dim; ++i) {
        if (a.e[static_cast<size_t>(i)] < b.e[static_cast<size_t>(i)]) return false;
    }
    return true;
}

inline ExpVec exp_add(const ExpVec& a, const ExpVec& b) noexcept {
    ExpVec r;
    r.dim = a.dim;
    for (int i = 0; i < a.dim; ++i) {
        int s = static_cast<int>(a.e[static_cast<size_t>(i)]) +
                static_cast<int>(b.e[static_cast<size_t>(i)]);
        r.e[static_cast<size_t>(i)] = static_cast<uint8_t>(std::min(255, s));
    }
    return r;
}

inline ExpVec exp_sub(const ExpVec& a, const ExpVec& b) noexcept {
    ExpVec r;
    r.dim = a.dim;
    for (int i = 0; i < a.dim; ++i) {
        r.e[static_cast<size_t>(i)] =
            static_cast<uint8_t>(a.e[static_cast<size_t>(i)] - b.e[static_cast<size_t>(i)]);
    }
    return r;
}

inline ExpVec exp_min(const ExpVec& a, const ExpVec& b) noexcept {
    ExpVec r;
    r.dim = a.dim;
    for (int i = 0; i < a.dim; ++i) {
        r.e[static_cast<size_t>(i)] =
            std::min(a.e[static_cast<size_t>(i)], b.e[static_cast<size_t>(i)]);
    }
    return r;
}

inline ExpVec exp_max(const ExpVec& a, const ExpVec& b) noexcept {
    ExpVec r;
    r.dim = a.dim;
    for (int i = 0; i < a.dim; ++i) {
        r.e[static_cast<size_t>(i)] =
            std::max(a.e[static_cast<size_t>(i)], b.e[static_cast<size_t>(i)]);
    }
    return r;
}

inline int exp_l1_dist(const ExpVec& a, const ExpVec& b) noexcept {
    int d = 0;
    for (int i = 0; i < a.dim; ++i) {
        int x = a.e[static_cast<size_t>(i)];
        int y = b.e[static_cast<size_t>(i)];
        d += (x >= y) ? (x - y) : (y - x);
    }
    return d;
}

inline bool factor_over_basis(u64 val, const std::vector<u64>& basis, ExpVec& out) noexcept {
    out = ExpVec{};
    out.dim = static_cast<int>(basis.size());
    if (val == 0 || out.dim > kMaxBasisDim) return false;
    u64 x = val;
    for (int i = 0; i < out.dim; ++i) {
        u64 b = basis[static_cast<size_t>(i)];
        if (b <= 1) continue;
        int e = 0;
        while (x % b == 0) {
            x /= b;
            ++e;
            if (e > 250) return false;
        }
        out.e[static_cast<size_t>(i)] = static_cast<uint8_t>(e);
    }
    return x == 1;
}

inline bool eval_exp_vec(const ExpVec& v, const std::vector<u64>& basis, u64 limit, u64& out) noexcept {
    u64 cur = 1ULL;
    for (int i = 0; i < v.dim; ++i) {
        int cnt = v.e[static_cast<size_t>(i)];
        if (cnt == 0) continue;
        u64 b = basis[static_cast<size_t>(i)];
        for (int k = 0; k < cnt; ++k) {
            if (!safe_mul(cur, b, limit, cur)) return false;
        }
    }
    out = cur;
    return true;
}

// Warm-Seeded Joint Vector Addition-Subtraction Chain (with exact `/`!) Beam Search.
// Given zero-cost seed values `seed_vals` (which already factor over `basis`) and required
// target exponent vectors `req_vecs`, returns a minimal list of NEW values (derivable by `*`
// and exact `/` from `seed_vals` + synthesized basis atoms) covering all `req_vecs`.
inline bool solve_warm_jvasc(
    const std::vector<u64>& basis,
    const std::vector<u64>& seed_vals,
    const std::vector<ExpVec>& req_vecs,
    u64 limit,
    int max_steps,
    int beam_width,
    std::vector<u64>& out_new_vals) {
    out_new_vals.clear();
    if (req_vecs.empty()) return true;

    struct State {
        std::vector<ExpVec> vecs;
        std::vector<u64> vals;
        std::vector<u64> added_vals;
        std::unordered_set<ExpVec, ExpVecHash> vec_set;
        int rem_uncovered = 0;
        double score = 0.0;
    };

    // Deduplicate required vectors
    std::vector<ExpVec> targets;
    std::unordered_set<ExpVec, ExpVecHash> tset;
    for (const auto& rv : req_vecs) {
        if (!rv.is_zero() && tset.insert(rv).second) targets.push_back(rv);
    }
    if (targets.empty()) return true;

    State init;
    for (u64 sv : seed_vals) {
        ExpVec ev;
        if (factor_over_basis(sv, basis, ev) && init.vec_set.insert(ev).second) {
            init.vecs.push_back(ev);
            init.vals.push_back(sv);
        }
    }
    // Check which targets are already covered by seeds
    auto score_state = [&](State& st) {
        int uncov = 0;
        double dist_sum = 0.0;
        for (const auto& tv : targets) {
            if (st.vec_set.count(tv)) continue;
            ++uncov;
            int best_d = 999;
            for (const auto& sv : st.vecs) {
                int d = exp_l1_dist(tv, sv);
                if (d < best_d) best_d = d;
                // Check 1-step * or / hit bonus!
                if (d == 1) break;
            }
            dist_sum += std::log2(static_cast<double>(best_d) + 1.5);
        }
        st.rem_uncovered = uncov;
        st.score = static_cast<double>(st.added_vals.size()) + 1.35 * static_cast<double>(uncov) +
                   0.45 * dist_sum;
    };
    score_state(init);
    if (init.rem_uncovered == 0) return true;

    // Collect useful structural intermediate vectors (pairwise GCDs = min, pairwise LCMs = max)
    std::unordered_set<ExpVec, ExpVecHash> bonus_hubs;
    for (size_t i = 0; i < targets.size(); ++i) {
        for (size_t j = i + 1; j < targets.size(); ++j) {
            ExpVec g = exp_min(targets[i], targets[j]);
            if (!g.is_zero() && g.l1() >= 2) bonus_hubs.insert(g);
            ExpVec l = exp_max(targets[i], targets[j]);
            u64 lv = 0;
            if (l.l1() >= 2 && eval_exp_vec(l, basis, limit, lv)) bonus_hubs.insert(l);
        }
    }

    std::vector<State> beam;
    beam.push_back(std::move(init));

    for (int step = 0; step < max_steps; ++step) {
        std::vector<State> next_beam;
        next_beam.reserve(static_cast<size_t>(beam_width) * 6);

        for (const auto& st : beam) {
            // Admissible lower bound pruning: need at least rem_uncovered steps
            if (static_cast<int>(st.added_vals.size()) + st.rem_uncovered > max_steps) continue;

            // Collect uncovered targets for fast hit checking
            std::vector<ExpVec> uncov;
            uncov.reserve(static_cast<size_t>(st.rem_uncovered));
            for (const auto& tv : targets) {
                if (!st.vec_set.count(tv)) uncov.push_back(tv);
            }

            // Generate candidate 1-step operations (* and exact /) from st.vecs
            struct CandMove {
                ExpVec ev;
                u64 val;
                double prio;
                bool hits_target;
            };
            std::vector<CandMove> cands;
            std::unordered_set<ExpVec, ExpVecHash> seen_cand;
            const size_t M = st.vecs.size();

            auto eval_cand = [&](const ExpVec& ev, u64 val) {
                if (ev.is_zero() || st.vec_set.count(ev) || !seen_cand.insert(ev).second) return;
                bool hit = tset.count(ev) > 0;
                double prio = hit ? 1e6 : 0.0;
                if (!hit) {
                    if (bonus_hubs.count(ev)) prio += 30.0;
                    // Reward candidates that unlock 1-step * or / to uncovered targets!
                    for (const auto& tv : uncov) {
                        int d = exp_l1_dist(tv, ev);
                        if (d <= 2) prio += (30.0 / (d + 0.5));
                        // Exact 1-step * or / unlock check
                        if (exp_ge(tv, ev)) {
                            ExpVec diff = exp_sub(tv, ev);
                            if (st.vec_set.count(diff)) prio += 120.0;
                        }
                        if (exp_ge(ev, tv)) {
                            ExpVec diff = exp_sub(ev, tv);
                            if (st.vec_set.count(diff)) prio += 120.0;  // exact `/` unlock!
                        }
                    }
                    // Also check if ev <= some uncovered target (useful multiplicative prefix)
                    int sub_cnt = 0;
                    for (const auto& tv : uncov) {
                        if (exp_ge(tv, ev)) ++sub_cnt;
                    }
                    prio += 6.0 * static_cast<double>(sub_cnt) + 0.2 * static_cast<double>(ev.l1());
                }
                cands.push_back(CandMove{ev, val, prio, hit});
            };

            for (size_t i = 0; i < M; ++i) {
                for (size_t j = i; j < M; ++j) {
                    // Multiplication: vec[i] + vec[j]
                    u64 pv = 0;
                    if (safe_mul(st.vals[i], st.vals[j], limit, pv)) {
                        eval_cand(exp_add(st.vecs[i], st.vecs[j]), pv);
                    }
                    // Exact Division: vec[i] - vec[j] (if i >= j componentwise) or vec[j] - vec[i]
                    if (i != j) {
                        u64 qv = 0;
                        if (exp_ge(st.vecs[i], st.vecs[j]) &&
                            safe_div(st.vals[i], st.vals[j], limit, qv)) {
                            eval_cand(exp_sub(st.vecs[i], st.vecs[j]), qv);
                        } else if (exp_ge(st.vecs[j], st.vecs[i]) &&
                                   safe_div(st.vals[j], st.vals[i], limit, qv)) {
                            eval_cand(exp_sub(st.vecs[j], st.vecs[i]), qv);
                        }
                    }
                }
            }

            if (cands.empty()) continue;

            // If there is a direct target hit, take it deterministically (forced move!)
            auto best_it = std::max_element(cands.begin(), cands.end(),
                                            [](const CandMove& a, const CandMove& b) {
                                                return a.prio < b.prio;
                                            });
            if (best_it->hits_target) {
                State ns = st;
                ns.vecs.push_back(best_it->ev);
                ns.vals.push_back(best_it->val);
                ns.added_vals.push_back(best_it->val);
                ns.vec_set.insert(best_it->ev);
                score_state(ns);
                if (ns.rem_uncovered == 0) {
                    out_new_vals = std::move(ns.added_vals);
                    return true;
                }
                next_beam.push_back(std::move(ns));
                continue;
            }

            // Otherwise branch on top-4 highest-priority candidates
            const size_t take = std::min<size_t>(cands.size(), 4);
            std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(take),
                              cands.end(), [](const CandMove& a, const CandMove& b) {
                                  return a.prio > b.prio;
                              });
            for (size_t k = 0; k < take; ++k) {
                State ns = st;
                ns.vecs.push_back(cands[k].ev);
                ns.vals.push_back(cands[k].val);
                ns.added_vals.push_back(cands[k].val);
                ns.vec_set.insert(cands[k].ev);
                score_state(ns);
                if (static_cast<int>(ns.added_vals.size()) + ns.rem_uncovered <= max_steps) {
                    next_beam.push_back(std::move(ns));
                }
            }
        }

        if (next_beam.empty()) break;
        std::sort(next_beam.begin(), next_beam.end(), [](const State& a, const State& b) {
            if (a.rem_uncovered != b.rem_uncovered) return a.rem_uncovered < b.rem_uncovered;
            return a.score < b.score;
        });

        // Deduplicate beam states by sorted added_vals fingerprint
        beam.clear();
        std::unordered_set<u64> seen_fp;
        for (auto& st : next_beam) {
            std::vector<u64> sv = st.added_vals;
            std::sort(sv.begin(), sv.end());
            u64 fp = 14695981039346656037ULL;
            for (u64 v : sv) {
                fp ^= v;
                fp *= 1099511628211ULL;
            }
            if (seen_fp.insert(fp).second) {
                beam.push_back(std::move(st));
                if (static_cast<int>(beam.size()) >= beam_width) break;
            }
        }
    }
    return false;
}

struct JvascStats {
    int smooth_attempts = 0;
    int smooth_wins = 0;
    int smooth_ops_saved = 0;
    int ratio_attempts = 0;
    int ratio_wins = 0;
    int ratio_ops_saved = 0;
    int core_attempts = 0;
    int core_wins = 0;
    int core_ops_saved = 0;
};

// Discover top candidate multiplicative basis primes/atoms from targets + hints + pairwise GCDs
inline std::vector<u64> discover_mult_basis(
    const PuzzleRecord& pz,
    const DagState& dag,
    const PuzzleHints* hints,
    size_t max_dim = 14) {
    std::unordered_map<u64, int> votes;
    if (hints != nullptr) {
        for (size_t i = 0; i < hints->basis_primes.size(); ++i) {
            u64 p = hints->basis_primes[i];
            if (p >= 2 && p <= pz.spec.value_limit) {
                votes[p] += static_cast<int>(30 - std::min<size_t>(i, 20));
            }
        }
    }
    // Always consider tiny primes {2, 3, 5, 7, 11, 13}
    for (u64 p : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL}) votes[p] += 5;

    const auto& T = dag.targets;
    // Exact pairwise GCDs
    for (size_t i = 0; i < T.size(); ++i) {
        for (size_t j = i + 1; j < T.size(); ++j) {
            u64 g = gcd64(T[i], T[j]);
            if (g > 1) {
                for (auto [p, e] : factorize_u64(g)) votes[p] += 4 * e;
            }
        }
    }
    // Shifted target factorization (|c| <= 16)
    for (u64 t : T) {
        for (i64 c = -8; c <= 8; ++c) {
            i128 v = static_cast<i128>(t) + c;
            if (v < 2 || v > static_cast<i128>(pz.spec.value_limit)) continue;
            auto facs = factorize_u64(static_cast<u64>(v));
            u64 max_p = facs.empty() ? 0 : facs.back().first;
            if (max_p <= 4096) {
                int w = (c == 0) ? 4 : 2;
                for (const auto& pe : facs) votes[pe.first] += w;
                break;
            }
        }
    }

    std::vector<std::pair<int, u64>> ranked;
    ranked.reserve(votes.size());
    for (auto [p, w] : votes) ranked.push_back({w, p});
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    std::vector<u64> out;
    for (auto [w, p] : ranked) {
        (void)w;
        out.push_back(p);
        if (out.size() >= std::min<size_t>(max_dim, kMaxBasisDim)) break;
    }
    std::sort(out.begin(), out.end());
    return out;
}

// Sub-module 2A: Warm-Seeded Smooth/Shifted Cluster JVASC
inline bool try_smooth_cluster_jvasc(
    const PuzzleRecord& pz,
    const DagState& dag,
    const std::vector<u64>& basis,
    VerifiedSolution& best_sol,
    JvascStats& stats,
    u64 seed) {
    if (basis.size() < 2) return false;
    const u64 limit = pz.spec.value_limit;

    // Collect small warm values for shift offsets
    std::vector<i64> shifts{0};
    for (i64 k = 1; k <= 32; ++k) {
        shifts.push_back(k);
        shifts.push_back(-k);
    }

    struct SmoothTarget {
        int ti = -1;
        u64 scale_d = 1;    // t * scale_d + shift = smooth_prod  (exact `/` when scale_d > 1!)
        i64 shift_c = 0;    // smooth_prod = t * scale_d + shift_c  =>  t = (smooth_prod - shift_c) / scale_d
        u64 smooth_prod = 0;
        ExpVec ev;
    };

    std::vector<SmoothTarget> covered;
    static constexpr u64 scales[] = {1, 2, 3, 4, 5, 6, 8, 9, 10, 12};
    for (int ti = 0; ti < static_cast<int>(dag.targets.size()); ++ti) {
        u64 t = dag.targets[static_cast<size_t>(ti)];
        bool found = false;
        // Prefer exact (c=0, d=1), then small |c| with d=1, then small d>1 with c=0
        for (i64 c : shifts) {
            i128 v128 = static_cast<i128>(t) + c;
            if (v128 < 2 || v128 > static_cast<i128>(limit)) continue;
            u64 v = static_cast<u64>(v128);
            ExpVec ev;
            if (factor_over_basis(v, basis, ev)) {
                covered.push_back(SmoothTarget{ti, 1ULL, c, v, ev});
                found = true;
                break;
            }
        }
        if (!found) {
            for (u64 d : scales) {
                if (d == 1) continue;
                u64 td = 0;
                if (!safe_mul(t, d, limit, td)) continue;
                ExpVec ev;
                if (factor_over_basis(td, basis, ev)) {
                    covered.push_back(SmoothTarget{ti, d, 0, td, ev});
                    found = true;
                    break;
                }
            }
        }
    }

    if (covered.size() < 3) return false;

    // Test both full covered set and exclusive >= 1 subset
    std::vector<std::vector<SmoothTarget>> subsets;
    subsets.push_back(covered);
    std::vector<SmoothTarget> ex1;
    for (const auto& st : covered) {
        if (dag.exclusive_cost[static_cast<size_t>(st.ti)] >= 1) ex1.push_back(st);
    }
    if (ex1.size() >= 3 && ex1.size() < covered.size()) subsets.push_back(std::move(ex1));

    for (size_t si = 0; si < subsets.size(); ++si) {
        const auto& sub = subsets[si];
        std::vector<int> tids;
        for (const auto& st : sub) tids.push_back(st.ti);
        auto only_c = dag.only_cluster_mask(tids);
        int freed = 0;
        for (uint8_t x : only_c) freed += x;
        if (freed < 3) continue;

        ++stats.smooth_attempts;
        auto keep_vals = dag.kept_values(only_c);
        FastSynth fs;
        fs.init(keep_vals, limit, 72);

        // Identify actually used basis primes and synthesize any missing ones from K_keep
        std::vector<uint8_t> used_b(basis.size(), 0);
        for (const auto& st : sub) {
            for (int k = 0; k < st.ev.dim; ++k) {
                if (st.ev.e[static_cast<size_t>(k)] > 0) used_b[static_cast<size_t>(k)] = 1;
            }
        }
        std::vector<u64> added;
        bool ok_basis = true;
        for (size_t k = 0; k < basis.size(); ++k) {
            if (!used_b[k] || fs.base_set.count(basis[k])) continue;
            std::vector<u64> pb;
            if (!fs.synth(basis[k], pb, 5)) {
                ok_basis = false;
                break;
            }
            for (u64 v : pb) {
                if (!fs.base_set.count(v)) {
                    added.push_back(v);
                    fs.add_value(v);
                }
            }
        }
        if (!ok_basis || static_cast<int>(added.size()) >= freed) continue;

        // Gather all seed values (K_keep + synthesized basis) that factor over `basis`
        std::vector<u64> jvasc_seeds = keep_vals;
        jvasc_seeds.insert(jvasc_seeds.end(), added.begin(), added.end());

        std::vector<ExpVec> req_vecs;
        req_vecs.reserve(sub.size());
        for (const auto& st : sub) req_vecs.push_back(st.ev);

        int chain_budget = freed + 1 - static_cast<int>(added.size());
        std::vector<u64> chain_vals;
        if (!solve_warm_jvasc(basis, jvasc_seeds, req_vecs, limit, chain_budget, 24, chain_vals)) {
            continue;
        }
        for (u64 v : chain_vals) {
            if (!fs.base_set.count(v)) {
                added.push_back(v);
                fs.add_value(v);
            }
        }

        // Emit shifts ±c and exact divisions /d to recover every target in `sub`
        bool ok_targets = true;
        const int tot_budget = freed + 1;
        for (const auto& st : sub) {
            u64 tv = dag.targets[static_cast<size_t>(st.ti)];
            if (fs.base_set.count(tv)) continue;
            int rem = tot_budget - static_cast<int>(added.size());
            if (rem <= 0) { ok_targets = false; break; }
            std::vector<u64> path;
            if (st.scale_d == 1 && st.shift_c != 0) {
                u64 ac = static_cast<u64>(st.shift_c >= 0 ? st.shift_c : -st.shift_c);
                if (fs.synth(ac, path, std::min(4, rem - 1))) {
                    path.push_back(tv);
                } else if (!fs.synth(tv, path, std::min(5, rem))) {
                    ok_targets = false;
                    break;
                }
            } else if (st.scale_d > 1) {
                if (fs.synth(st.scale_d, path, std::min(3, rem - 1))) {
                    path.push_back(tv);
                } else if (!fs.synth(tv, path, std::min(5, rem))) {
                    ok_targets = false;
                    break;
                }
            } else if (!fs.synth(tv, path, std::min(5, rem))) {
                ok_targets = false;
                break;
            }
            for (u64 v : path) {
                if (!fs.base_set.count(v)) {
                    added.push_back(v);
                    fs.add_value(v);
                }
            }
        }
        if (!ok_targets || static_cast<int>(added.size()) > tot_budget) continue;

        std::vector<u64> cand = keep_vals;
        cand.insert(cand.end(), added.begin(), added.end());
        int before = best_sol.ops;
        VerifiedSolution vs = schedule_and_verify_values(
            pz, cand, best_sol.ops, best_sol.peak_live, seed ^ (si * 0x9e3779b9ULL), true);
        if (vs.valid && (vs.ops < best_sol.ops ||
                         (vs.ops == best_sol.ops && vs.peak_live < best_sol.peak_live))) {
            best_sol = std::move(vs);
            int saved = before - best_sol.ops;
            if (saved > 0) {
                ++stats.smooth_wins;
                stats.smooth_ops_saved += saved;
            }
            return true;
        }
    }
    return false;
}

// Sub-module 2B: Rational-Ratio & Exact-Division Target-Pair/Cluster Splicer
// Directly exploits T_j * q = T_i * p ± r (using exact `/` when q > 1!).
inline bool try_rational_ratio_splice(
    const PuzzleRecord& pz,
    const DagState& dag,
    VerifiedSolution& best_sol,
    JvascStats& stats,
    Clock::time_point deadline,
    u64 seed) {
    const auto& T = dag.targets;
    const int nT = static_cast<int>(T.size());
    const u64 limit = pz.spec.value_limit;

    struct RatioEdge {
        int src = -1;
        int dst = -1;
        u64 p = 1;
        u64 q = 1;
        i64 r = 0;  // T[dst] * q = T[src] * p + r  =>  T[dst] = (T[src] * p + r) / q
        int est_cost = 99;
    };

    std::vector<RatioEdge> edges;
    for (int i = 0; i < nT; ++i) {
        for (int j = 0; j < nT; ++j) {
            if (i == j) continue;
            if (dag.exclusive_cost[static_cast<size_t>(j)] < 2) continue;
            u64 ti = T[static_cast<size_t>(i)];
            u64 tj = T[static_cast<size_t>(j)];
            auto convs = cf_convergents(tj, ti, 32);
            for (auto [p, q] : convs) {
                if (p == 0 || q == 0 || p > 128 || q > 32) continue;
                if (gcd64(p, q) != 1) continue;
                u64 tip = 0, tjq = 0;
                if (!safe_mul(ti, p, limit, tip)) continue;
                if (!safe_mul(tj, q, limit, tjq)) continue;
                i128 diff = static_cast<i128>(tjq) - static_cast<i128>(tip);
                u128 adiff = static_cast<u128>(diff >= 0 ? diff : -diff);
                if (adiff > 4096ULL * q) continue;
                int ec = (p > 1 ? 1 : 0) + (q > 1 ? 1 : 0) + (adiff > 0 ? 1 : 0);
                if (ec <= dag.exclusive_cost[static_cast<size_t>(j)]) {
                    edges.push_back(RatioEdge{i, j, p, q, static_cast<i64>(diff), ec});
                }
            }
        }
    }

    if (edges.empty()) return false;
    std::sort(edges.begin(), edges.end(), [&](const RatioEdge& a, const RatioEdge& b) {
        int ga = dag.exclusive_cost[static_cast<size_t>(a.dst)] - a.est_cost;
        int gb = dag.exclusive_cost[static_cast<size_t>(b.dst)] - b.est_cost;
        return ga > gb;
    });

    const size_t max_try = std::min<size_t>(edges.size(), 40);
    for (size_t ei = 0; ei < max_try; ++ei) {
        if (Clock::now() >= deadline) break;
        const auto& e = edges[ei];
        // Strip ONLY e.dst's exclusive nodes (e.src stays in K_keep!)
        std::vector<int> sub{e.dst};
        auto only_c = dag.only_cluster_mask(sub);
        int freed = 0;
        for (uint8_t x : only_c) freed += x;
        if (freed < 2) continue;

        auto keep_vals = dag.kept_values(only_c);
        // Ensure T[src] is in keep_vals
        u64 tsrc = T[static_cast<size_t>(e.src)];
        u64 tdst = T[static_cast<size_t>(e.dst)];
        FastSynth fs;
        fs.init(keep_vals, limit, 72);
        if (!fs.base_set.count(tsrc)) continue;

        ++stats.ratio_attempts;
        std::vector<u64> added;
        bool ok = true;

        // Try two orderings:
        //   Order 1: (tsrc * p + r) / q
        //   Order 2 (if tsrc % q == 0): (tsrc / q) * p + r/q
        auto try_order1 = [&]() -> bool {
            added.clear();
            FastSynth fs1 = fs;
            u64 cur = tsrc;
            if (e.p > 1) {
                std::vector<u64> pp;
                if (!fs1.synth_le2(e.p, pp)) return false;
                for (u64 v : pp) { added.push_back(v); fs1.add_value(v); }
                u64 prod = 0;
                if (!safe_mul(tsrc, e.p, limit, prod)) return false;
                if (!fs1.base_set.count(prod)) { added.push_back(prod); fs1.add_value(prod); }
                cur = prod;
            }
            if (e.r != 0) {
                u64 ar = static_cast<u64>(e.r >= 0 ? e.r : -e.r);
                std::vector<u64> pr;
                if (!fs1.synth_le2(ar, pr)) return false;
                for (u64 v : pr) { added.push_back(v); fs1.add_value(v); }
                u64 nxt = 0;
                if (e.r > 0) {
                    if (!safe_add(cur, ar, limit, nxt)) return false;
                } else {
                    if (!safe_sub(cur, ar, limit, nxt)) return false;
                }
                if (!fs1.base_set.count(nxt)) { added.push_back(nxt); fs1.add_value(nxt); }
                cur = nxt;
            }
            if (e.q > 1) {
                std::vector<u64> pq;
                if (!fs1.synth_le2(e.q, pq)) return false;
                for (u64 v : pq) { added.push_back(v); fs1.add_value(v); }
                u64 qv = 0;
                if (!safe_div(cur, e.q, limit, qv) || qv != tdst) return false;
                if (!fs1.base_set.count(tdst)) added.push_back(tdst);
            } else {
                if (cur != tdst) return false;
            }
            return static_cast<int>(added.size()) <= freed;
        };

        ok = try_order1();
        if (!ok && e.q > 1 && tsrc % e.q == 0 && e.r % static_cast<i64>(e.q) == 0) {
            added.clear();
            FastSynth fs2 = fs;
            std::vector<u64> pq, pp, pr;
            if (fs2.synth_le2(e.q, pq)) {
                for (u64 v : pq) { added.push_back(v); fs2.add_value(v); }
                u64 cur = tsrc / e.q;
                if (!fs2.base_set.count(cur)) { added.push_back(cur); fs2.add_value(cur); }
                bool ok2 = true;
                if (e.p > 1) {
                    if (!fs2.synth_le2(e.p, pp)) ok2 = false;
                    else {
                        for (u64 v : pp) { added.push_back(v); fs2.add_value(v); }
                        u64 prod = 0;
                        if (!safe_mul(cur, e.p, limit, prod)) ok2 = false;
                        else {
                            if (!fs2.base_set.count(prod)) { added.push_back(prod); fs2.add_value(prod); }
                            cur = prod;
                        }
                    }
                }
                i64 rq = e.r / static_cast<i64>(e.q);
                if (ok2 && rq != 0) {
                    u64 arq = static_cast<u64>(rq >= 0 ? rq : -rq);
                    if (!fs2.synth_le2(arq, pr)) ok2 = false;
                    else {
                        for (u64 v : pr) { added.push_back(v); fs2.add_value(v); }
                        if (!fs2.base_set.count(tdst)) added.push_back(tdst);
                    }
                }
                ok = ok2 && (static_cast<int>(added.size()) <= freed);
            }
        }

        if (!ok) continue;
        std::vector<u64> cand = keep_vals;
        cand.insert(cand.end(), added.begin(), added.end());
        int before = best_sol.ops;
        VerifiedSolution vs = schedule_and_verify_values(
            pz, cand, best_sol.ops, best_sol.peak_live, seed ^ (ei * 0x517cc1b7ULL), true);
        if (vs.valid && (vs.ops < best_sol.ops ||
                         (vs.ops == best_sol.ops && vs.peak_live < best_sol.peak_live))) {
            best_sol = std::move(vs);
            int saved = before - best_sol.ops;
            if (saved > 0) {
                ++stats.ratio_wins;
                stats.ratio_ops_saved += saved;
            }
            return true;
        }
    }
    return false;
}

// Sub-module 2C: Internal Smooth-Core Compaction via Warm-Seeded JVASC
// Extracts connected internal sub-DAGs whose values all factor over the DAG's top recurring primes,
// and re-synthesizes their boundary outputs using `*` and exact `/`!
inline bool try_internal_smooth_compact(
    const PuzzleRecord& pz,
    const DagState& dag,
    VerifiedSolution& best_sol,
    JvascStats& stats,
    u64 seed) {
    const u64 limit = pz.spec.value_limit;
    // Rank primes appearing in internal DAG values <= 1e12
    std::unordered_map<u64, int> pvotes;
    for (int u = dag.n_starts; u < dag.n_nodes; ++u) {
        u64 v = dag.vals[static_cast<size_t>(u)];
        if (v < 2 || v > 1000000000000ULL) continue;
        auto facs = factorize_u64(v);
        if (!facs.empty() && facs.back().first <= 512) {
            for (const auto& pe : facs) pvotes[pe.first] += 1;
        }
    }
    if (pvotes.size() < 2) return false;
    std::vector<std::pair<int, u64>> pranked;
    for (auto [p, w] : pvotes) pranked.push_back({w, p});
    std::sort(pranked.begin(), pranked.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    std::vector<u64> basis;
    for (size_t i = 0; i < std::min<size_t>(pranked.size(), 10); ++i) {
        basis.push_back(pranked[i].second);
    }
    std::sort(basis.begin(), basis.end());

    // Find non-start nodes whose values factor over `basis` and are built via * or /
    std::vector<uint8_t> is_smooth(static_cast<size_t>(dag.n_nodes), 0);
    std::vector<ExpVec> node_ev(static_cast<size_t>(dag.n_nodes));
    for (int u = dag.n_starts; u < dag.n_nodes; ++u) {
        if (dag.op[static_cast<size_t>(u)] != reg_sched::Op::Mul &&
            dag.op[static_cast<size_t>(u)] != reg_sched::Op::Div) continue;
        ExpVec ev;
        if (factor_over_basis(dag.vals[static_cast<size_t>(u)], basis, ev) && ev.l1() >= 2) {
            is_smooth[static_cast<size_t>(u)] = 1;
            node_ev[static_cast<size_t>(u)] = ev;
        }
    }

    // Group smooth nodes into connected components
    std::vector<uint8_t> vis(static_cast<size_t>(dag.n_nodes), 0);
    for (int root = dag.n_starts; root < dag.n_nodes; ++root) {
        if (!is_smooth[static_cast<size_t>(root)] || vis[static_cast<size_t>(root)]) continue;
        std::vector<int> comp;
        std::queue<int> q;
        q.push(root);
        vis[static_cast<size_t>(root)] = 1;
        while (!q.empty() && comp.size() < 26) {
            int u = q.front();
            q.pop();
            comp.push_back(u);
            auto try_push = [&](int w) {
                if (w >= dag.n_starts && is_smooth[static_cast<size_t>(w)] && !vis[static_cast<size_t>(w)]) {
                    vis[static_cast<size_t>(w)] = 1;
                    q.push(w);
                }
            };
            try_push(dag.pa[static_cast<size_t>(u)]);
            try_push(dag.pb[static_cast<size_t>(u)]);
            for (int c : dag.children[static_cast<size_t>(u)]) try_push(c);
        }
        if (comp.size() < 5) continue;

        std::vector<uint8_t> in_w(static_cast<size_t>(dag.n_nodes), 0);
        for (int u : comp) in_w[static_cast<size_t>(u)] = 1;

        // Compute Out(W): nodes in W that are targets OR have a consumer outside W
        std::vector<int> out_nodes;
        for (int u : comp) {
            bool ext = dag.is_target[static_cast<size_t>(u)] != 0;
            if (!ext) {
                for (int c : dag.children[static_cast<size_t>(u)]) {
                    if (!in_w[static_cast<size_t>(c)]) { ext = true; break; }
                }
            }
            if (ext) out_nodes.push_back(u);
        }
        if (out_nodes.empty() || out_nodes.size() >= comp.size() || out_nodes.size() > 10) continue;

        // Compute Desc(W) so Safe = G \ (W U Desc(W))
        std::vector<uint8_t> desc(static_cast<size_t>(dag.n_nodes), 0);
        std::queue<int> dq;
        for (int u : comp) { desc[static_cast<size_t>(u)] = 1; dq.push(u); }
        while (!dq.empty()) {
            int u = dq.front();
            dq.pop();
            for (int c : dag.children[static_cast<size_t>(u)]) {
                if (!desc[static_cast<size_t>(c)]) {
                    desc[static_cast<size_t>(c)] = 1;
                    dq.push(c);
                }
            }
        }

        std::vector<u64> safe_vals;
        std::vector<u64> keep_all;
        for (int u = 0; u < dag.n_nodes; ++u) {
            if (!desc[static_cast<size_t>(u)]) safe_vals.push_back(dag.vals[static_cast<size_t>(u)]);
            if (!in_w[static_cast<size_t>(u)]) keep_all.push_back(dag.vals[static_cast<size_t>(u)]);
        }

        std::vector<ExpVec> req_vecs;
        for (int u : out_nodes) req_vecs.push_back(node_ev[static_cast<size_t>(u)]);

        ++stats.core_attempts;
        std::vector<u64> new_vals;
        int max_steps = static_cast<int>(comp.size()) - 1;
        if (!solve_warm_jvasc(basis, safe_vals, req_vecs, limit, max_steps, 24, new_vals)) {
            continue;
        }
        if (static_cast<int>(new_vals.size()) >= static_cast<int>(comp.size())) continue;

        std::vector<u64> cand = keep_all;
        cand.insert(cand.end(), new_vals.begin(), new_vals.end());
        int before = best_sol.ops;
        VerifiedSolution vs = schedule_and_verify_values(
            pz, cand, best_sol.ops, best_sol.peak_live, seed ^ (static_cast<u64>(root) * 1315423911ULL), true);
        if (vs.valid && (vs.ops < best_sol.ops ||
                         (vs.ops == best_sol.ops && vs.peak_live < best_sol.peak_live))) {
            best_sol = std::move(vs);
            int saved = before - best_sol.ops;
            if (saved > 0) {
                ++stats.core_wins;
                stats.core_ops_saved += saved;
            }
            return true;
        }
    }
    return false;
}

inline void run_jvasc_splicer_pass(
    const PuzzleRecord& pz,
    const PuzzleHints* hints,
    VerifiedSolution& best_sol,
    JvascStats& stats,
    Clock::time_point deadline,
    u64 seed) {
    for (int round = 0; round < 3; ++round) {
        if (Clock::now() >= deadline) break;
        DagState dag;
        if (!dag.build(pz, best_sol.program)) break;
        bool improved = false;

        // 2A) Smooth/shifted cluster JVASC across basis sizes {8, 12, 16}
        for (size_t dim : {size_t{8}, size_t{12}, size_t{16}}) {
            if (Clock::now() >= deadline) break;
            auto basis = discover_mult_basis(pz, dag, hints, dim);
            if (try_smooth_cluster_jvasc(pz, dag, basis, best_sol, stats,
                                         seed ^ (static_cast<u64>(round) * 4099ULL + dim * 97ULL))) {
                improved = true;
                if (!dag.build(pz, best_sol.program)) break;
            }
        }

        // 2B) Rational-ratio exact-division splicer
        if (Clock::now() < deadline) {
            if (try_rational_ratio_splice(pz, dag, best_sol, stats, deadline,
                                          seed ^ (static_cast<u64>(round) * 8191ULL))) {
                improved = true;
                if (!dag.build(pz, best_sol.program)) break;
            }
        }

        // 2C) Internal smooth-core compaction
        if (Clock::now() < deadline) {
            if (try_internal_smooth_compact(pz, dag, best_sol, stats,
                                            seed ^ (static_cast<u64>(round) * 16381ULL))) {
                improved = true;
            }
        }

        if (!improved) break;
    }
}

}  // namespace struct_lns
