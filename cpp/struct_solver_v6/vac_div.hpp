#pragma once

// Clean-room C++20 Module A: Exact Division-Assisted Vectorial Addition-Chain (VAC)
// Beam Search + Iterated Local Search (ILS) + GCD/LCM Hubs + Multiplicative-Additive
// Shortcuts (T_u = T_v +/- g*k) for StructSolver v6.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common.hpp"

namespace struct_v6 {

inline constexpr int kMaxVacDim = 24;

struct ExpVec {
    std::array<uint8_t, kMaxVacDim> e{};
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
        int x = static_cast<int>(a.e[static_cast<size_t>(i)]);
        int y = static_cast<int>(b.e[static_cast<size_t>(i)]);
        d += (x >= y) ? (x - y) : (y - x);
    }
    return d;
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

struct VacNode {
    ExpVec vec;
    u64 val = 1ULL;
    int pa = -1;
    int pb = -1;
    char op = 'S';  // 'S' = seed/basis, '*' = mul (vec_a + vec_b), '/' = exact div (vec_a - vec_b)
};

struct VacChain {
    std::vector<VacNode> nodes;
    int ops = 0;          // number of '*' and '/' nodes
    int div_ops = 0;      // number of exact '/' nodes used
    bool all_covered = false;
};

// Verify a VacChain strictly (exact arithmetic + value_limit + acyclic indices).
inline bool verify_vac_chain(const VacChain& chain,
                             const std::vector<u64>& basis,
                             const std::vector<ExpVec>& target_vecs,
                             u64 limit) {
    const int n = static_cast<int>(chain.nodes.size());
    std::unordered_set<u64> vals;
    vals.reserve(static_cast<size_t>(n * 2 + 8));
    for (int i = 0; i < n; ++i) {
        const auto& nd = chain.nodes[static_cast<size_t>(i)];
        u64 expected = 0;
        if (!eval_exp_vec(nd.vec, basis, limit, expected)) return false;
        if (expected != nd.val || nd.val == 0ULL || nd.val > limit) return false;
        if (nd.op == '*') {
            if (nd.pa < 0 || nd.pa >= i || nd.pb < 0 || nd.pb >= i) return false;
            u64 prod = 0;
            if (!safe_mul(chain.nodes[static_cast<size_t>(nd.pa)].val,
                          chain.nodes[static_cast<size_t>(nd.pb)].val,
                          limit, prod)) {
                return false;
            }
            if (prod != nd.val) return false;
            if (!(exp_add(chain.nodes[static_cast<size_t>(nd.pa)].vec,
                          chain.nodes[static_cast<size_t>(nd.pb)].vec) == nd.vec)) {
                return false;
            }
        } else if (nd.op == '/') {
            if (nd.pa < 0 || nd.pa >= i || nd.pb < 0 || nd.pb >= i) return false;
            if (!exp_ge(chain.nodes[static_cast<size_t>(nd.pa)].vec,
                        chain.nodes[static_cast<size_t>(nd.pb)].vec)) {
                return false;
            }
            u64 quot = 0;
            if (!safe_div(chain.nodes[static_cast<size_t>(nd.pa)].val,
                          chain.nodes[static_cast<size_t>(nd.pb)].val,
                          limit, quot)) {
                return false;
            }
            if (quot != nd.val) return false;
            if (!(exp_sub(chain.nodes[static_cast<size_t>(nd.pa)].vec,
                          chain.nodes[static_cast<size_t>(nd.pb)].vec) == nd.vec)) {
                return false;
            }
        }
        vals.insert(nd.val);
    }
    for (const auto& tv : target_vecs) {
        u64 expected = 0;
        if (!eval_exp_vec(tv, basis, limit, expected)) return false;
        if (!vals.count(expected)) return false;
    }
    return true;
}

// Prune dead non-seed, non-target nodes from a VacChain (backward reachability from target_vecs).
inline VacChain prune_vac_chain(const VacChain& in,
                                const std::vector<ExpVec>& target_vecs) {
    const int n = static_cast<int>(in.nodes.size());
    std::unordered_set<ExpVec, ExpVecHash> tset(target_vecs.begin(), target_vecs.end());
    std::vector<uint8_t> keep(static_cast<size_t>(n), 0);
    std::vector<int> stk;
    for (int i = 0; i < n; ++i) {
        if (in.nodes[static_cast<size_t>(i)].op == 'S' ||
            tset.count(in.nodes[static_cast<size_t>(i)].vec)) {
            keep[static_cast<size_t>(i)] = 1;
            stk.push_back(i);
        }
    }
    while (!stk.empty()) {
        int u = stk.back();
        stk.pop_back();
        const auto& nd = in.nodes[static_cast<size_t>(u)];
        if (nd.op != 'S') {
            if (nd.pa >= 0 && !keep[static_cast<size_t>(nd.pa)]) {
                keep[static_cast<size_t>(nd.pa)] = 1;
                stk.push_back(nd.pa);
            }
            if (nd.pb >= 0 && !keep[static_cast<size_t>(nd.pb)]) {
                keep[static_cast<size_t>(nd.pb)] = 1;
                stk.push_back(nd.pb);
            }
        }
    }
    VacChain out;
    std::vector<int> remap(static_cast<size_t>(n), -1);
    for (int i = 0; i < n; ++i) {
        if (!keep[static_cast<size_t>(i)]) continue;
        VacNode nd = in.nodes[static_cast<size_t>(i)];
        if (nd.op != 'S') {
            nd.pa = remap[static_cast<size_t>(nd.pa)];
            nd.pb = remap[static_cast<size_t>(nd.pb)];
            out.ops++;
            if (nd.op == '/') out.div_ops++;
        }
        remap[static_cast<size_t>(i)] = static_cast<int>(out.nodes.size());
        out.nodes.push_back(nd);
    }
    out.all_covered = in.all_covered;
    return out;
}

// ============================================================================
// Core Signed VAC Beam Search + ILS Optimizer (Allows BOTH Mul + Exact Div!)
// ============================================================================

inline VacChain optimize_signed_vac(const std::vector<u64>& basis,
                                    const std::vector<ExpVec>& raw_targets,
                                    const std::vector<std::pair<ExpVec, u64>>& extra_seeds,
                                    u64 limit,
                                    int beam_width = 16,
                                    int ils_iters = 40,
                                    double budget_ms = 250.0,
                                    u64 seed = 42) {
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    const int K = static_cast<int>(basis.size());
    // Deduplicate valid non-zero target vectors
    std::vector<ExpVec> targets;
    std::vector<u64> target_vals;
    {
        std::unordered_set<ExpVec, ExpVecHash> seen;
        for (const auto& tv : raw_targets) {
            if (tv.dim != K || tv.is_zero()) continue;
            u64 v = 0;
            if (!eval_exp_vec(tv, basis, limit, v)) continue;
            if (seen.insert(tv).second) {
                targets.push_back(tv);
                target_vals.push_back(v);
            }
        }
    }

    // Build initial seed nodes (unit vectors + extra_seeds)
    std::vector<VacNode> seed_nodes;
    std::unordered_set<ExpVec, ExpVecHash> seed_seen;
    for (int j = 0; j < K; ++j) {
        if (basis[static_cast<size_t>(j)] <= 1ULL || basis[static_cast<size_t>(j)] > limit) continue;
        ExpVec uv;
        uv.dim = K;
        uv.e[static_cast<size_t>(j)] = 1;
        if (seed_seen.insert(uv).second) {
            seed_nodes.push_back(VacNode{uv, basis[static_cast<size_t>(j)], -1, -1, 'S'});
        }
    }
    for (const auto& [ev, val] : extra_seeds) {
        if (ev.dim == K && !ev.is_zero() && val >= 1ULL && val <= limit && seed_seen.insert(ev).second) {
            seed_nodes.push_back(VacNode{ev, val, -1, -1, 'S'});
        }
    }

    if (targets.empty()) {
        VacChain empty;
        empty.nodes = seed_nodes;
        empty.all_covered = true;
        return empty;
    }

    // Precompute candidate GCD and LCM hubs (strictly <= limit!) across target pairs.
    std::vector<ExpVec> special_hubs;
    {
        std::unordered_set<ExpVec, ExpVecHash> hset;
        const size_t nT = targets.size();
        for (size_t i = 0; i < nT; ++i) {
            for (size_t j = i + 1; j < nT; ++j) {
                ExpVec g = exp_min(targets[i], targets[j]);
                if (g.l1() >= 2 && hset.insert(g).second) {
                    special_hubs.push_back(g);
                }
                // LCM overshoot hub: valuable when both targets are within L1 distance <= 2 of lcm!
                ExpVec l = exp_max(targets[i], targets[j]);
                int d1 = exp_l1_dist(l, targets[i]);
                int d2 = exp_l1_dist(l, targets[j]);
                if (d1 >= 1 && d2 >= 1 && (d1 + d2) <= 3) {
                    u64 lv = 0;
                    if (eval_exp_vec(l, basis, limit, lv) && hset.insert(l).second) {
                        special_hubs.push_back(l);
                    }
                }
            }
        }
        // Also check 3-target LCM hubs when all 3 are at L1 distance 1 from their LCM!
        if (nT <= 36) {
            for (size_t i = 0; i < nT; ++i) {
                for (size_t j = i + 1; j < nT; ++j) {
                    ExpVec l2 = exp_max(targets[i], targets[j]);
                    if (exp_l1_dist(l2, targets[i]) > 1 || exp_l1_dist(l2, targets[j]) > 1) continue;
                    u64 lv2 = 0;
                    if (!eval_exp_vec(l2, basis, limit, lv2)) continue;
                    for (size_t k = j + 1; k < nT; ++k) {
                        ExpVec l3 = exp_max(l2, targets[k]);
                        if (exp_l1_dist(l3, targets[i]) <= 1 &&
                            exp_l1_dist(l3, targets[j]) <= 1 &&
                            exp_l1_dist(l3, targets[k]) <= 1) {
                            u64 lv3 = 0;
                            if (eval_exp_vec(l3, basis, limit, lv3) && hset.insert(l3).second) {
                                special_hubs.push_back(l3);
                            }
                        }
                    }
                }
            }
        }
    }

    const size_t nT = targets.size();
    std::unordered_map<ExpVec, size_t, ExpVecHash> target_index;
    for (size_t ti = 0; ti < nT; ++ti) target_index[targets[ti]] = ti;

    // Beam state representation
    struct BeamState {
        std::vector<VacNode> nodes;
        std::vector<uint8_t> covered;
        int uncovered_cnt = 0;
        int ops = 0;
        double score = 0.0;
        u64 fp = 0ULL;
    };

    auto eval_state_score = [&](const BeamState& st) -> double {
        if (st.uncovered_cnt == 0) return static_cast<double>(st.ops);
        double rem = 0.0;
        const size_t nn = st.nodes.size();
        for (size_t ti = 0; ti < nT; ++ti) {
            if (st.covered[ti]) continue;
            const ExpVec& tv = targets[ti];
            int best_d = tv.l1();
            bool one_op = false;
            for (size_t a = 0; a < nn; ++a) {
                const ExpVec& va = st.nodes[a].vec;
                int d = exp_l1_dist(tv, va);
                if (d < best_d) best_d = d;
                // Check if tv = va + vb or tv = va - vb is immediately 1 op away
                if (exp_ge(tv, va)) {
                    ExpVec need = exp_sub(tv, va);
                    for (size_t b = a; b < nn; ++b) {
                        if (st.nodes[b].vec == need) {
                            one_op = true;
                            break;
                        }
                    }
                } else if (exp_ge(va, tv)) {
                    ExpVec need = exp_sub(va, tv);
                    for (size_t b = 0; b < nn; ++b) {
                        if (st.nodes[b].vec == need) {
                            one_op = true;
                            break;
                        }
                    }
                }
                if (one_op) break;
            }
            if (one_op) rem += 0.92;
            else rem += 1.0 + 0.55 * static_cast<double>(std::max(0, best_d - 1));
        }
        return static_cast<double>(st.ops) + rem;
    };

    auto make_initial_state = [&](const std::vector<VacNode>& init_nodes) -> BeamState {
        BeamState st;
        st.nodes = init_nodes;
        st.covered.assign(nT, 0);
        st.uncovered_cnt = static_cast<int>(nT);
        st.ops = 0;
        st.fp = 0ULL;
        for (const auto& nd : st.nodes) {
            if (nd.op != 'S') st.ops++;
            st.fp ^= (nd.val * 11400714819323198485ULL);
            auto it = target_index.find(nd.vec);
            if (it != target_index.end() && !st.covered[it->second]) {
                st.covered[it->second] = 1;
                st.uncovered_cnt--;
            }
        }
        st.score = eval_state_score(st);
        return st;
    };

    // Deterministic completion fallback if beam cap reached before covering all targets.
    auto complete_greedy_binary = [&](BeamState& st) {
        std::unordered_map<ExpVec, int, ExpVecHash> vmap;
        for (int i = 0; i < static_cast<int>(st.nodes.size()); ++i) {
            vmap[st.nodes[static_cast<size_t>(i)].vec] = i;
        }
        auto add_node = [&](const ExpVec& ev, u64 val, int pa, int pb, char op) -> int {
            auto it = vmap.find(ev);
            if (it != vmap.end()) return it->second;
            int id = static_cast<int>(st.nodes.size());
            st.nodes.push_back(VacNode{ev, val, pa, pb, op});
            vmap[ev] = id;
            st.ops++;
            auto tit = target_index.find(ev);
            if (tit != target_index.end() && !st.covered[tit->second]) {
                st.covered[tit->second] = 1;
                st.uncovered_cnt--;
            }
            return id;
        };

        for (size_t ti = 0; ti < nT; ++ti) {
            if (st.covered[ti]) continue;
            const ExpVec& tv = targets[ti];
            // Pick closest reached vector va <= tv (or va >= tv for exact div!)
            int best_idx = -1;
            int best_dist = 1000000;
            bool best_div = false;
            for (int i = 0; i < static_cast<int>(st.nodes.size()); ++i) {
                const ExpVec& va = st.nodes[static_cast<size_t>(i)].vec;
                if (exp_ge(tv, va)) {
                    int d = exp_l1_dist(tv, va);
                    if (d < best_dist) { best_dist = d; best_idx = i; best_div = false; }
                } else if (exp_ge(va, tv)) {
                    int d = exp_l1_dist(va, tv);
                    if (d < best_dist) { best_dist = d; best_idx = i; best_div = true; }
                }
            }
            if (best_idx < 0) {
                // Start from first present unit vector inside tv
                for (int j = 0; j < K; ++j) {
                    if (tv.e[static_cast<size_t>(j)] > 0) {
                        ExpVec uv;
                        uv.dim = K;
                        uv.e[static_cast<size_t>(j)] = 1;
                        auto it = vmap.find(uv);
                        if (it != vmap.end()) {
                            best_idx = it->second;
                            best_div = false;
                            break;
                        }
                    }
                }
            }
            if (best_idx < 0) continue;

            if (best_div) {
                // Subtract remaining excess coordinates using exact division!
                int cur_id = best_idx;
                while (!(st.nodes[static_cast<size_t>(cur_id)].vec == tv)) {
                    ExpVec excess = exp_sub(st.nodes[static_cast<size_t>(cur_id)].vec, tv);
                    // Pick largest existing node <= excess
                    int sub_id = -1;
                    int sub_l1 = 0;
                    for (int i = 0; i < static_cast<int>(st.nodes.size()); ++i) {
                        if (exp_ge(excess, st.nodes[static_cast<size_t>(i)].vec)) {
                            int l = st.nodes[static_cast<size_t>(i)].vec.l1();
                            if (l > sub_l1) { sub_l1 = l; sub_id = i; }
                        }
                    }
                    if (sub_id < 0) break;
                    ExpVec nxt = exp_sub(st.nodes[static_cast<size_t>(cur_id)].vec,
                                         st.nodes[static_cast<size_t>(sub_id)].vec);
                    u64 q = 0;
                    if (!safe_div(st.nodes[static_cast<size_t>(cur_id)].val,
                                  st.nodes[static_cast<size_t>(sub_id)].val, limit, q)) {
                        break;
                    }
                    cur_id = add_node(nxt, q, cur_id, sub_id, '/');
                }
            } else {
                int cur_id = best_idx;
                while (!(st.nodes[static_cast<size_t>(cur_id)].vec == tv)) {
                    ExpVec rem = exp_sub(tv, st.nodes[static_cast<size_t>(cur_id)].vec);
                    // Pick largest existing node <= rem
                    int add_id = -1;
                    int add_l1 = 0;
                    for (int i = 0; i < static_cast<int>(st.nodes.size()); ++i) {
                        if (exp_ge(rem, st.nodes[static_cast<size_t>(i)].vec)) {
                            int l = st.nodes[static_cast<size_t>(i)].vec.l1();
                            if (l > add_l1) { add_l1 = l; add_id = i; }
                        }
                    }
                    if (add_id < 0) break;
                    ExpVec nxt = exp_add(st.nodes[static_cast<size_t>(cur_id)].vec,
                                         st.nodes[static_cast<size_t>(add_id)].vec);
                    u64 p = 0;
                    if (!safe_mul(st.nodes[static_cast<size_t>(cur_id)].val,
                                  st.nodes[static_cast<size_t>(add_id)].val, limit, p)) {
                        break;
                    }
                    cur_id = add_node(nxt, p, cur_id, add_id, '*');
                }
            }
        }
    };

    // Run Beam Search from a given starting state (reused by both main Beam and ILS!).
    auto run_beam_from = [&](const BeamState& start_st, int bw, int max_steps, double step_deadline_ms) -> VacChain {
        std::vector<BeamState> beam{start_st};
        VacChain best_done;
        best_done.ops = 1000000000;

        if (start_st.uncovered_cnt == 0) {
            best_done.nodes = start_st.nodes;
            best_done.all_covered = true;
            return prune_vac_chain(best_done, targets);
        }

        // Precompute max coordinate needed across all targets (plus +1 slack for LCM overshoot!)
        ExpVec max_exp;
        max_exp.dim = K;
        for (const auto& tv : targets) {
            for (int j = 0; j < K; ++j) {
                max_exp.e[static_cast<size_t>(j)] =
                    std::max(max_exp.e[static_cast<size_t>(j)], tv.e[static_cast<size_t>(j)]);
            }
        }

        struct CandMove {
            ExpVec vec;
            u64 val = 0;
            int pa = -1;
            int pb = -1;
            char op = '*';
            double priority = -1e9;
        };

        for (int step = 0; step < max_steps && !beam.empty(); ++step) {
            if (elapsed_ms() > step_deadline_ms) break;
            if (best_done.all_covered && beam[0].ops + 1 >= best_done.ops) break;

            std::vector<BeamState> next_beam;
            next_beam.reserve(static_cast<size_t>(bw * 6));
            std::unordered_set<u64> seen_fp;
            seen_fp.reserve(static_cast<size_t>(bw * 16));

            for (const auto& st : beam) {
                if (best_done.all_covered && st.ops + 1 >= best_done.ops) continue;

                const int nn = static_cast<int>(st.nodes.size());
                std::unordered_set<u64> has_val;
                has_val.reserve(static_cast<size_t>(nn * 2 + 8));
                for (const auto& nd : st.nodes) has_val.insert(nd.val);

                // Compute current per-target best distance so we measure exact progress!
                std::vector<int> cur_dist(nT, 1000);
                for (size_t ti = 0; ti < nT; ++ti) {
                    if (st.covered[ti]) { cur_dist[ti] = 0; continue; }
                    int bd = targets[ti].l1();
                    for (int a = 0; a < nn; ++a) {
                        int d = exp_l1_dist(targets[ti], st.nodes[static_cast<size_t>(a)].vec);
                        if (d < bd) bd = d;
                    }
                    cur_dist[ti] = bd;
                }

                std::vector<CandMove> moves;
                moves.reserve(64);
                std::unordered_set<u64> move_vals;

                auto consider_move = [&](const ExpVec& nv, u64 nval, int pa, int pb, char op) {
                    if (nval <= 1ULL || nval > limit || has_val.count(nval) || !move_vals.insert(nval).second) {
                        return;
                    }
                    // Reject vectors exceeding max target exponents (unless exact LCM hub)
                    bool within_max = exp_ge(max_exp, nv);
                    if (!within_max) return;

                    double gain = 0.0;
                    bool hits_target = false;
                    int div_ready_hits = 0;
                    int mul_ready_hits = 0;

                    for (size_t ti = 0; ti < nT; ++ti) {
                        if (st.covered[ti]) continue;
                        if (nv == targets[ti]) {
                            hits_target = true;
                            gain += 12.0;
                            continue;
                        }
                        int d = exp_l1_dist(targets[ti], nv);
                        if (d < cur_dist[ti]) {
                            gain += 1.6 * static_cast<double>(cur_dist[ti] - d);
                            if (d == 1) {
                                if (exp_ge(nv, targets[ti])) div_ready_hits++;
                                else if (exp_ge(targets[ti], nv)) mul_ready_hits++;
                            }
                        }
                    }
                    // Bonus for LCM/GCD super-hubs that put >= 2 uncovered targets at exact 1-op div/mul distance!
                    if (div_ready_hits >= 2) gain += 4.5 * static_cast<double>(div_ready_hits);
                    if (mul_ready_hits >= 2) gain += 4.0 * static_cast<double>(mul_ready_hits);
                    if (div_ready_hits + mul_ready_hits >= 2) gain += 2.0;
                    if (!hits_target && gain < 0.8) return;

                    // Slight bonus for exact division moves that hit targets or simplify exponents
                    if (op == '/') gain += 0.15;

                    moves.push_back(CandMove{nv, nval, pa, pb, op, gain});
                };

                // 1) Enumerate legal Mul moves (including squaring 2*va)
                const int scan_lim = std::min(nn, 52);
                for (int a = 0; a < scan_lim; ++a) {
                    const auto& na = st.nodes[static_cast<size_t>(a)];
                    for (int b = a; b < scan_lim; ++b) {
                        const auto& nb = st.nodes[static_cast<size_t>(b)];
                        u64 prod = 0;
                        if (!safe_mul(na.val, nb.val, limit, prod)) continue;
                        ExpVec nv = exp_add(na.vec, nb.vec);
                        consider_move(nv, prod, a, b, '*');
                    }
                }

                // 2) Enumerate legal Exact-Division moves (va - vb when va >= vb)
                for (int a = 0; a < scan_lim; ++a) {
                    const auto& na = st.nodes[static_cast<size_t>(a)];
                    for (int b = 0; b < scan_lim; ++b) {
                        if (a == b) continue;
                        const auto& nb = st.nodes[static_cast<size_t>(b)];
                        if (na.val <= nb.val || (na.val % nb.val) != 0ULL) continue;
                        if (!exp_ge(na.vec, nb.vec)) continue;
                        u64 quot = na.val / nb.val;
                        ExpVec nv = exp_sub(na.vec, nb.vec);
                        consider_move(nv, quot, a, b, '/');
                    }
                }

                if (moves.empty()) continue;

                // Keep top branching moves per beam state
                const size_t branch_k = (bw <= 4) ? 4 : 5;
                if (moves.size() > branch_k) {
                    std::partial_sort(moves.begin(), moves.begin() + static_cast<ptrdiff_t>(branch_k), moves.end(),
                                      [](const CandMove& x, const CandMove& y) {
                                          return x.priority > y.priority;
                                      });
                    moves.resize(branch_k);
                }

                for (const auto& mv : moves) {
                    u64 nfp = st.fp ^ (mv.val * 11400714819323198485ULL);
                    if (!seen_fp.insert(nfp).second) continue;

                    BeamState nst = st;
                    nst.nodes.push_back(VacNode{mv.vec, mv.val, mv.pa, mv.pb, mv.op});
                    nst.ops++;
                    nst.fp = nfp;
                    auto tit = target_index.find(mv.vec);
                    if (tit != target_index.end() && !nst.covered[tit->second]) {
                        nst.covered[tit->second] = 1;
                        nst.uncovered_cnt--;
                    }

                    if (nst.uncovered_cnt == 0) {
                        VacChain done;
                        done.nodes = nst.nodes;
                        done.all_covered = true;
                        done = prune_vac_chain(done, targets);
                        if (!best_done.all_covered || done.ops < best_done.ops) {
                            best_done = std::move(done);
                        }
                    } else {
                        nst.score = eval_state_score(nst);
                        next_beam.push_back(std::move(nst));
                    }
                }
            }

            if (next_beam.size() > static_cast<size_t>(bw)) {
                std::partial_sort(next_beam.begin(),
                                  next_beam.begin() + static_cast<ptrdiff_t>(bw),
                                  next_beam.end(),
                                  [](const BeamState& a, const BeamState& b) {
                                      if (a.score != b.score) return a.score < b.score;
                                      if (a.uncovered_cnt != b.uncovered_cnt) return a.uncovered_cnt < b.uncovered_cnt;
                                      return a.fp < b.fp;
                                  });
                next_beam.resize(static_cast<size_t>(bw));
            }
            beam = std::move(next_beam);
        }

        if (!best_done.all_covered && !beam.empty()) {
            BeamState fb = beam[0];
            complete_greedy_binary(fb);
            if (fb.uncovered_cnt == 0) {
                VacChain done;
                done.nodes = fb.nodes;
                done.all_covered = true;
                best_done = prune_vac_chain(done, targets);
            }
        }
        return best_done;
    };

    // Phase 1: Main Beam Search
    BeamState init_st = make_initial_state(seed_nodes);
    int max_steps = static_cast<int>(nT * 4 + 24);
    VacChain best = run_beam_from(init_st, beam_width, max_steps, budget_ms * 0.55);

    if (!best.all_covered) {
        BeamState fb = init_st;
        complete_greedy_binary(fb);
        if (fb.uncovered_cnt == 0) {
            VacChain done;
            done.nodes = fb.nodes;
            done.all_covered = true;
            best = prune_vac_chain(done, targets);
        }
    }
    if (!best.all_covered) return best;

    // Phase 2: Iterated Local Search (ILS) — Hub-Injection (LCM overshoot + GCD) & Node-Drop Re-Bridging
    std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ULL);

    // Helper: greedily build a specific ExpVec onto a BeamState using existing nodes

    auto build_hub_clean = [&](BeamState& st, const ExpVec& hub) -> bool {
        u64 hval = 0;
        if (!eval_exp_vec(hub, basis, limit, hval)) return false;
        for (const auto& nd : st.nodes) {
            if (nd.vec == hub) return true;
        }
        int cur_id = -1;
        int best_l1 = 0;
        for (int i = 0; i < static_cast<int>(st.nodes.size()); ++i) {
            if (exp_ge(hub, st.nodes[static_cast<size_t>(i)].vec)) {
                int l = st.nodes[static_cast<size_t>(i)].vec.l1();
                if (l > best_l1) { best_l1 = l; cur_id = i; }
            }
        }
        if (cur_id < 0) return false;
        int guard = 0;
        while (!(st.nodes[static_cast<size_t>(cur_id)].vec == hub) && ++guard <= 24) {
            ExpVec rem = exp_sub(hub, st.nodes[static_cast<size_t>(cur_id)].vec);
            int add_id = -1;
            int add_l1 = 0;
            for (int i = 0; i < static_cast<int>(st.nodes.size()); ++i) {
                if (exp_ge(rem, st.nodes[static_cast<size_t>(i)].vec)) {
                    int l = st.nodes[static_cast<size_t>(i)].vec.l1();
                    if (l > add_l1) { add_l1 = l; add_id = i; }
                }
            }
            if (add_id < 0) return false;
            int prev_id = cur_id;
            ExpVec nxt = exp_add(st.nodes[static_cast<size_t>(prev_id)].vec,
                                 st.nodes[static_cast<size_t>(add_id)].vec);
            u64 prod = 0;
            if (!safe_mul(st.nodes[static_cast<size_t>(prev_id)].val,
                          st.nodes[static_cast<size_t>(add_id)].val, limit, prod)) {
                return false;
            }
            cur_id = static_cast<int>(st.nodes.size());
            st.nodes.push_back(VacNode{nxt, prod, prev_id, add_id, '*'});
            st.ops++;
            st.fp ^= (prod * 11400714819323198485ULL);
            auto tit = target_index.find(nxt);
            if (tit != target_index.end() && !st.covered[tit->second]) {
                st.covered[tit->second] = 1;
                st.uncovered_cnt--;
            }
        }
        st.score = eval_state_score(st);
        return (st.nodes[static_cast<size_t>(cur_id)].vec == hub);
    };

    for (int it = 0; it < ils_iters && elapsed_ms() < budget_ms; ++it) {
        if ((it % 2 == 0) && !special_hubs.empty()) {
            // Move 1: Seed 1 or 2 LCM/GCD super-hubs up front (forcing overshoot + exact-div exploration!)
            BeamState pst = make_initial_state(seed_nodes);
            size_t h1 = static_cast<size_t>(it / 2) % special_hubs.size();
            if (!build_hub_clean(pst, special_hubs[h1])) continue;
            if (special_hubs.size() >= 2 && (rng() & 1ULL)) {
                size_t h2 = static_cast<size_t>(rng() % special_hubs.size());
                if (h2 != h1) build_hub_clean(pst, special_hubs[h2]);
            }
            VacChain cand = run_beam_from(pst, std::min(beam_width, 8), max_steps, budget_ms);
            if (cand.all_covered && cand.ops < best.ops &&
                verify_vac_chain(cand, basis, targets, limit)) {
                best = std::move(cand);
            }
        } else {
            // Move 2: Drop a non-seed, non-target intermediate from `best` and re-bridge!
            std::vector<int> non_target_ids;
            for (int i = 0; i < static_cast<int>(best.nodes.size()); ++i) {
                if (best.nodes[static_cast<size_t>(i)].op != 'S' &&
                    !target_index.count(best.nodes[static_cast<size_t>(i)].vec)) {
                    non_target_ids.push_back(i);
                }
            }
            if (non_target_ids.empty()) continue;
            int drop_id = non_target_ids[static_cast<size_t>(rng() % non_target_ids.size())];

            // Keep all nodes that do NOT depend on drop_id
            const int bn = static_cast<int>(best.nodes.size());
            std::vector<uint8_t> dead(static_cast<size_t>(bn), 0);
            dead[static_cast<size_t>(drop_id)] = 1;
            for (int i = drop_id + 1; i < bn; ++i) {
                const auto& nd = best.nodes[static_cast<size_t>(i)];
                if (nd.op != 'S' && (dead[static_cast<size_t>(nd.pa)] || dead[static_cast<size_t>(nd.pb)])) {
                    dead[static_cast<size_t>(i)] = 1;
                }
            }
            std::vector<VacNode> kept;
            std::vector<int> remap(static_cast<size_t>(bn), -1);
            for (int i = 0; i < bn; ++i) {
                if (dead[static_cast<size_t>(i)]) continue;
                VacNode nd = best.nodes[static_cast<size_t>(i)];
                if (nd.op != 'S') {
                    nd.pa = remap[static_cast<size_t>(nd.pa)];
                    nd.pb = remap[static_cast<size_t>(nd.pb)];
                }
                remap[static_cast<size_t>(i)] = static_cast<int>(kept.size());
                kept.push_back(nd);
            }
            BeamState pst = make_initial_state(kept);
            VacChain cand = run_beam_from(pst, std::min(beam_width, 8), max_steps, budget_ms);
            if (cand.all_covered && cand.ops < best.ops &&
                verify_vac_chain(cand, basis, targets, limit)) {
                best = std::move(cand);
            }
        }
    }

    return best;
}

// ============================================================================
// High-Level Module A Solver: Target Factorization + Signed VAC + GCD Shortcuts
// ============================================================================

struct VacSolveResult {
    bool ok = false;
    int vac_ops = 0;
    int vac_div_ops = 0;
    int gcd_shortcuts = 0;
    int basis_dim = 0;
};

struct TargetFactorRep {
    u64 target = 0;
    i64 shift = 0;       // M = target + shift, so target = M - shift
    u64 M = 0;
    ExpVec vec;
    u64 smooth_part = 1;
    u64 cofactor = 1;
    double est_cost = 1e9;
    bool use_vac = false;
};

inline VacSolveResult solve_vac_div(ValuePool& pool,
                                    const SmallCostTable& tbl,
                                    const std::vector<u64>& targets,
                                    int max_basis_dim = 18,
                                    int max_shift = 48,
                                    int beam_width = 16,
                                    int ils_iters = 36,
                                    double budget_ms = 350.0,
                                    u64 seed = 42) {
    VacSolveResult res;
    if (targets.empty()) { res.ok = true; return res; }
    const u64 limit = pool.limit;
    const size_t nT = targets.size();

    // Step 1: Harvest candidate shifts M = T + shift and factor them to find globally shared primes & cofactors!
    struct RawShiftCand {
        i64 shift = 0;
        u64 M = 0;
        std::vector<std::pair<u64, int>> pf;
        u64 rem = 1;
    };
    std::vector<std::vector<RawShiftCand>> all_cands(nT);
    std::unordered_map<u64, int> factor_freq;
    factor_freq.reserve(4096);

    // Collect shared pairwise exact GCDs > 1 (and shifted GCDs) as candidate composite basis atoms!
    std::unordered_map<u64, int> comp_gcd_freq;
    for (size_t i = 0; i < nT; ++i) {
        for (size_t j = i + 1; j < nT; ++j) {
            u64 g = std::gcd(targets[i], targets[j]);
            if (g >= 8ULL && g <= 2000000000ULL) {
                comp_gcd_freq[g]++;
            }
        }
    }

    // Factor exact targets (full trial + Pollard-Rho) and small shifts (fast trial up to 4096)
    for (size_t ti = 0; ti < nT; ++ti) {
        u64 T = targets[ti];
        if (pool.has(T)) continue;
        std::unordered_set<u64> seen_for_t;

        // Exact shift = 0 with full Pollard-Rho!
        {
            RawShiftCand rc;
            rc.shift = 0;
            rc.M = T;
            auto ffull = factorize_full(T, 6000);
            for (const auto& [p, e] : ffull) {
                if (p <= 1000000000ULL) {
                    rc.pf.emplace_back(p, e);
                    seen_for_t.insert(p);
                } else {
                    for (int k = 0; k < e; ++k) rc.rem *= p;
                }
            }
            all_cands[ti].push_back(std::move(rc));
        }

        // Small shifts +-1..max_shift (strictly guarded by M <= limit!)
        for (int s = -max_shift; s <= max_shift; ++s) {
            if (s == 0) continue;
            if (s < 0 && T <= static_cast<u64>(-s)) continue;
            u64 M = (s > 0) ? (T + static_cast<u64>(s)) : (T - static_cast<u64>(-s));
            if (M == 0ULL || M > limit) continue;

            RawShiftCand rc;
            rc.shift = s;
            rc.M = M;
            u64 cof = trial_factor_bounded(M, 4096ULL, rc.pf);
            if (cof > 4096ULL && cof <= 500000000000ULL && !is_prime(cof)) {
                std::vector<u64> rf;
                factor_rec(cof, rf, 1500);
                std::sort(rf.begin(), rf.end());
                u64 rem_left = 1ULL;
                for (u64 f : rf) {
                    if (f <= 50000000ULL) {
                        if (!rc.pf.empty() && rc.pf.back().first == f) rc.pf.back().second++;
                        else rc.pf.emplace_back(f, 1);
                    } else {
                        rem_left *= f;
                    }
                }
                rc.rem = rem_left;
            } else {
                rc.rem = cof;
            }
            // Only keep shifts that are genuinely smoother than random
            int smooth_bits = 0;
            for (const auto& [p, e] : rc.pf) smooth_bits += e * bit_len(p);
            if (rc.rem == 1ULL || smooth_bits * 2 >= bit_len(M)) {
                for (const auto& [p, e] : rc.pf) {
                    (void)e;
                    if (std::abs(s) <= 16) seen_for_t.insert(p);
                }
                all_cands[ti].push_back(std::move(rc));
            }
        }
        for (u64 p : seen_for_t) factor_freq[p]++;
    }

    // Step 2: Select top shared prime basis B (dimension <= max_basis_dim <= kMaxVacDim)
    std::vector<std::pair<double, u64>> scored_basis;
    for (const auto& [p, freq] : factor_freq) {
        if (p < 2ULL || p > limit) continue;
        if (freq < 2 && p > 13ULL) continue;
        double build_c = pool.has(p) ? 0.0 : static_cast<double>(tbl.est_cost(p));
        double sc = static_cast<double>(freq) * (1.2 + 0.35 * bit_len(p)) - 0.6 * build_c;
        if (sc > 0.5 || (p <= 13ULL && freq >= 2)) {
            scored_basis.emplace_back(sc, p);
        }
    }
    std::sort(scored_basis.begin(), scored_basis.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    const int dim_cap = std::min(max_basis_dim, kMaxVacDim);
    std::vector<u64> basis;
    std::unordered_map<u64, int> basis_idx;
    for (const auto& [sc, p] : scored_basis) {
        (void)sc;
        if (static_cast<int>(basis.size()) >= dim_cap) break;
        basis_idx[p] = static_cast<int>(basis.size());
        basis.push_back(p);
    }
    const int K = static_cast<int>(basis.size());
    res.basis_dim = K;

    // Step 3: Pick best representation (shift, ExpVec, cofactor) per target over chosen basis
    std::vector<TargetFactorRep> reps(nT);
    std::vector<ExpVec> vac_targets;

    for (size_t ti = 0; ti < nT; ++ti) {
        u64 T = targets[ti];
        reps[ti].target = T;
        if (pool.has(T)) {
            reps[ti].est_cost = 0.0;
            continue;
        }
        double direct_c = 1.0 + 0.72 * static_cast<double>(bit_len(T));
        reps[ti].est_cost = direct_c;

        for (const auto& rc : all_cands[ti]) {
            ExpVec ev;
            ev.dim = K;
            u64 sp = 1ULL;
            u64 cof = rc.rem;
            bool ok_sp = true;
            for (const auto& [p, e] : rc.pf) {
                auto it = basis_idx.find(p);
                if (it != basis_idx.end()) {
                    int idx = it->second;
                    int cur_e = std::min(255, static_cast<int>(ev.e[static_cast<size_t>(idx)]) + e);
                    ev.e[static_cast<size_t>(idx)] = static_cast<uint8_t>(cur_e);
                    for (int k = 0; k < e; ++k) {
                        if (!safe_mul(sp, p, limit, sp)) { ok_sp = false; break; }
                    }
                } else {
                    for (int k = 0; k < e; ++k) {
                        if (!safe_mul(cof, p, limit, cof)) { ok_sp = false; break; }
                    }
                }
                if (!ok_sp) break;
            }
            if (!ok_sp || sp <= 1ULL) continue;

            // Estimate op cost: smooth chain amortized + cofactor cost + shift cost
            u64 ashift = static_cast<u64>(rc.shift >= 0 ? rc.shift : -rc.shift);
            double shift_c = (ashift == 0ULL) ? 0.0
                             : (1.0 + (pool.has(ashift) ? 0.0 : 0.65 * tbl.est_cost(ashift)));
            double cof_c = (cof <= 1ULL) ? 0.0
                           : (1.0 + (pool.has(cof) ? 0.0 : static_cast<double>(tbl.est_cost(cof))));
            double sp_c = 1.0 + 0.35 * static_cast<double>(ev.l1());
            double tot_c = sp_c + cof_c + shift_c;
            if (tot_c < reps[ti].est_cost) {
                reps[ti].est_cost = tot_c;
                reps[ti].shift = rc.shift;
                reps[ti].M = rc.M;
                reps[ti].vec = ev;
                reps[ti].smooth_part = sp;
                reps[ti].cofactor = cof;
                reps[ti].use_vac = (ev.l1() >= 2);
            }
        }
        if (reps[ti].use_vac) {
            vac_targets.push_back(reps[ti].vec);
        }
    }

    // Step 4: Run Signed VAC Beam + ILS on all smooth target vectors!
    if (K > 0 && !vac_targets.empty()) {
        // Ensure basis primes exist in pool (only those actually referenced in vac_targets!)
        std::vector<uint8_t> used_b(static_cast<size_t>(K), 0);
        for (const auto& ev : vac_targets) {
            for (int j = 0; j < K; ++j) {
                if (ev.e[static_cast<size_t>(j)] > 0) used_b[static_cast<size_t>(j)] = 1;
            }
        }
        for (int j = 0; j < K; ++j) {
            if (used_b[static_cast<size_t>(j)]) {
                pool.ensure_value(basis[static_cast<size_t>(j)], tbl);
            }
        }

        // Also seed VAC with any values already in `pool` that factor completely over `basis`!
        std::vector<std::pair<ExpVec, u64>> extra_seeds;
        for (u64 pv : pool.vals) {
            if (pv <= 1ULL) continue;
            u64 rem = pv;
            ExpVec ev;
            ev.dim = K;
            for (int j = 0; j < K; ++j) {
                while (rem % basis[static_cast<size_t>(j)] == 0ULL && ev.e[static_cast<size_t>(j)] < 255) {
                    rem /= basis[static_cast<size_t>(j)];
                    ev.e[static_cast<size_t>(j)]++;
                }
            }
            if (rem == 1ULL && ev.l1() >= 2) {
                extra_seeds.emplace_back(ev, pv);
            }
        }

        VacChain chain = optimize_signed_vac(basis, vac_targets, extra_seeds, limit,
                                             beam_width, ils_iters, budget_ms * 0.75, seed);
        if (chain.all_covered && verify_vac_chain(chain, basis, vac_targets, limit)) {
            res.vac_ops = chain.ops;
            res.vac_div_ops = chain.div_ops;
            for (const auto& nd : chain.nodes) {
                if (nd.op == 'S') {
                    if (!pool.has(nd.val)) pool.ensure_value(nd.val, tbl);
                } else if (nd.op == '*') {
                    pool.emit_mul(chain.nodes[static_cast<size_t>(nd.pa)].val,
                                  chain.nodes[static_cast<size_t>(nd.pb)].val);
                } else if (nd.op == '/') {
                    pool.emit_div(chain.nodes[static_cast<size_t>(nd.pa)].val,
                                  chain.nodes[static_cast<size_t>(nd.pb)].val);
                }
            }
        }
    }

    // Step 5: Materialize targets in ascending order of estimated remaining cost,
    // integrating Multiplicative-Additive GCD Shortcuts (T_u = T_v +/- g*k) & Exact-Div!
    std::vector<uint8_t> done(nT, 0);
    for (size_t ti = 0; ti < nT; ++ti) {
        if (pool.has(targets[ti])) done[ti] = 1;
    }

    // First emit targets whose VAC core is already built and cofactor/shift are cheap
    std::vector<size_t> order(nT);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (reps[a].est_cost != reps[b].est_cost) return reps[a].est_cost < reps[b].est_cost;
        return targets[a] < targets[b];
    });

    for (size_t step = 0; step < nT; ++step) {
        // Pick the cheapest remaining target considering:
        //   (a) 1-op or 2-op from current pool
        //   (b) VAC representation (smooth_part * cofactor - shift)
        //   (c) GCD shortcut T_u = T_v +/- g * k (or (T_v / g +/- k) * g) from an already-built target/hub!
        //   (d) Direct rational/div shortcut T_u = (T_v +/- r) / d or q * T_v +/- r
        int best_ti = -1;
        int best_mode = 0; // 0=vac, 1=gcd_addsub, 2=gcd_divmul, 3=exact_div, 4=direct
        double best_c = 1e18;
        u64 best_src = 0, best_g = 0, best_k = 0;
        i64 best_r = 0;
        bool best_plus = true;

        for (size_t ti = 0; ti < nT; ++ti) {
            if (done[ti]) continue;
            u64 T = targets[ti];
            if (pool.has(T)) { done[ti] = 1; continue; }

            // Check VAC option
            double c_vac = 1e18;
            if (reps[ti].use_vac && pool.has(reps[ti].smooth_part)) {
                u64 cof = reps[ti].cofactor;
                u64 ash = static_cast<u64>(reps[ti].shift >= 0 ? reps[ti].shift : -reps[ti].shift);
                c_vac = (cof <= 1ULL ? 0.0 : (1.0 + (pool.has(cof) ? 0.0 : static_cast<double>(tbl.est_cost(cof))))) +
                        (ash == 0ULL ? 0.0 : (1.0 + (pool.has(ash) ? 0.0 : static_cast<double>(tbl.est_cost(ash)))));
                if (c_vac < best_c) {
                    best_c = c_vac;
                    best_ti = static_cast<int>(ti);
                    best_mode = 0;
                }
            }

            // Check Multiplicative-Additive GCD Shortcuts from already-built targets & large pool values!
            for (size_t tj = 0; tj < nT; ++tj) {
                if (!done[tj]) continue;
                u64 Tv = targets[tj];
                if (Tv == T || Tv < 4ULL) continue;

                // Direct exact-div shortcut: T = (Tv +- r) / d for small d <= 64
                if (Tv > T) {
                    u64 d = (Tv + T / 2ULL) / T;
                    if (d >= 2ULL && d <= 64ULL) {
                        u128 dT = static_cast<u128>(d) * static_cast<u128>(T);
                        if (dT <= static_cast<u128>(limit)) {
                            u64 dT64 = static_cast<u64>(dT);
                            u64 ar = uabs_diff(Tv, dT64);
                            if (ar <= 4096ULL) {
                                double c_div = 1.0 + (pool.has(d) ? 0.0 : static_cast<double>(tbl.est_cost(d))) +
                                               (ar == 0ULL ? 0.0 : (1.0 + (pool.has(ar) ? 0.0 : static_cast<double>(tbl.est_cost(ar)))));
                                if (c_div < best_c) {
                                    best_c = c_div;
                                    best_ti = static_cast<int>(ti);
                                    best_mode = 3;
                                    best_src = Tv;
                                    best_g = d;
                                    best_r = (dT64 >= Tv) ? static_cast<i64>(ar) : -static_cast<i64>(ar);
                                }
                            }
                        }
                    }
                }

                // GCD shortcut: g = gcd(T, Tv), diff = |T - Tv| = g * k
                u64 g = std::gcd(T, Tv);
                if (g >= 4ULL) {
                    u64 diff = uabs_diff(T, Tv);
                    u64 k = diff / g;
                    if (k >= 1ULL) {
                        // Mode 1: T = Tv +/- (g * k)
                        double cg = pool.has(g) ? 0.0 : static_cast<double>(tbl.est_cost(g));
                        double ck = (k == 1ULL || pool.has(k)) ? 0.0 : static_cast<double>(tbl.est_cost(k));
                        double c1 = cg + ck + (k == 1ULL ? 1.0 : 2.0);
                        if (c1 < best_c) {
                            best_c = c1;
                            best_ti = static_cast<int>(ti);
                            best_mode = 1;
                            best_src = Tv;
                            best_g = g;
                            best_k = k;
                            best_plus = (T > Tv);
                        }
                        // Mode 2 (exact-div): qv = Tv / g, qu = qv +/- k, T = qu * g
                        if (pool.has(g) && (Tv / g) >= 2ULL) {
                            double c2 = ck + 3.0;
                            if (c2 < best_c) {
                                best_c = c2;
                                best_ti = static_cast<int>(ti);
                                best_mode = 2;
                                best_src = Tv;
                                best_g = g;
                                best_k = k;
                                best_plus = (T > Tv);
                            }
                        }
                    }
                }
            }

            // Direct fallback estimate
            double c_dir = 2.0 + 0.75 * static_cast<double>(bit_len(T));
            if (c_dir < best_c) {
                best_c = c_dir;
                best_ti = static_cast<int>(ti);
                best_mode = 4;
            }
        }

        if (best_ti < 0) break;
        size_t ti = static_cast<size_t>(best_ti);
        u64 T = targets[ti];

        if (!pool.try_build_in_2(T)) {
            if (best_mode == 0) {
                // VAC representation: M = smooth_part * cofactor, T = M - shift
                u64 mid = reps[ti].smooth_part;
                if (reps[ti].cofactor > 1ULL) {
                    pool.ensure_value(reps[ti].cofactor, tbl);
                    if (pool.emit_mul(mid, reps[ti].cofactor)) {
                        mid = reps[ti].M;
                    }
                }
                if (reps[ti].shift != 0 && pool.has(mid)) {
                    u64 ash = static_cast<u64>(reps[ti].shift > 0 ? reps[ti].shift : -reps[ti].shift);
                    pool.ensure_value(ash, tbl);
                    if (reps[ti].shift > 0) pool.emit_sub(mid, ash);
                    else pool.emit_add(mid, ash);
                }
            } else if (best_mode == 1) {
                // T = Tv +/- (g * k)
                if (pool.ensure_value(best_g, tbl)) {
                    u64 delta = best_g;
                    bool ok = true;
                    if (best_k > 1ULL) {
                        ok = pool.emit_scaled(best_g, best_k, tbl);
                        delta = best_g * best_k;
                    }
                    if (ok && pool.has(delta)) {
                        if (best_plus) pool.emit_add(best_src, delta);
                        else pool.emit_sub(best_src, delta);
                        if (pool.has(T)) res.gcd_shortcuts++;
                    }
                }
            } else if (best_mode == 2) {
                // Exact-div GCD shortcut: qv = Tv / g, qu = qv +/- k, T = qu * g
                if (pool.ensure_value(best_g, tbl) && pool.emit_div(best_src, best_g)) {
                    u64 qv = best_src / best_g;
                    if (pool.ensure_value(best_k, tbl)) {
                        u64 qu = best_plus ? (qv + best_k) : (qv - best_k);
                        bool ok = best_plus ? pool.emit_add(qv, best_k) : pool.emit_sub(qv, best_k);
                        if (ok && pool.emit_mul(qu, best_g) && pool.has(T)) {
                            res.gcd_shortcuts++;
                        }
                    }
                }
            } else if (best_mode == 3) {
                // Exact division: T = (Tv + best_r) / best_g
                u64 num = best_src;
                bool ok = true;
                if (best_r != 0) {
                    u64 ar = static_cast<u64>(best_r > 0 ? best_r : -best_r);
                    ok = pool.ensure_value(ar, tbl) &&
                         (best_r > 0 ? pool.emit_add(best_src, ar) : pool.emit_sub(best_src, ar));
                    num = best_r > 0 ? (best_src + ar) : (best_src - ar);
                }
                if (ok && pool.ensure_value(best_g, tbl)) {
                    pool.emit_div(num, best_g);
                }
            }
            if (!pool.has(T)) {
                pool.ensure_value(T, tbl);
            }
        }
        done[ti] = pool.has(T) ? 1 : 0;
    }

    res.ok = true;
    for (u64 T : targets) {
        if (!pool.has(T)) { res.ok = false; break; }
    }
    return res;
}

}  // namespace struct_v6
