#pragma once

// Clean-room C++20 Module D: Exact Warm-Start Sub-DAG Grafting (--init-csv),
// Warm-Aware LLL/Exact-Div Shortcut Surgery, Dominant-Decade & Expensive-Tail
// Grafting, Multi-Order Union Splicing, and Off1 + LLL Value-Pool LNS Polish.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common.hpp"
#include "vac_div.hpp"
#include "lll_lattice.hpp"
#include "euclidean_hub.hpp"

namespace struct_v6 {

struct PoolCandidate {
    std::string name;
    std::string module;  // "vac_div", "lll_lattice", "euclidean_hub", "warm_graft", "hybrid"
    std::vector<u64> pruned_vals;
    size_t est_ops = 1000000;
};

struct DecadePartition {
    std::vector<u64> in_dom;
    std::vector<u64> out_dom;
    double frac_dom = 1.0;
};

inline DecadePartition find_dominant_decade(const std::vector<u64>& T, double width = 1.0) {
    DecadePartition res;
    const size_t n = T.size();
    if (n == 0) return res;
    std::vector<double> logs(n);
    for (size_t i = 0; i < n; ++i) {
        logs[i] = std::log10(static_cast<double>(std::max<u64>(1ULL, T[i])));
    }
    size_t best_cnt = 0;
    double best_lo = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double lo = logs[i];
        double hi = lo + width + 1e-12;
        size_t cnt = 0;
        for (size_t j = 0; j < n; ++j) {
            if (logs[j] >= lo && logs[j] <= hi) ++cnt;
        }
        if (cnt > best_cnt) {
            best_cnt = cnt;
            best_lo = lo;
        }
    }
    double best_hi = best_lo + width + 1e-12;
    for (size_t j = 0; j < n; ++j) {
        if (logs[j] >= best_lo && logs[j] <= best_hi) res.in_dom.push_back(T[j]);
        else res.out_dom.push_back(T[j]);
    }
    res.frac_dom = static_cast<double>(res.in_dom.size()) / static_cast<double>(n);
    return res;
}

// Extract backward ancestor cone of `keep_targets` from a verified ExecutedDag.
inline std::vector<u64> extract_cone_values(const ExecutedDag& dag,
                                            const std::vector<u64>& keep_targets) {
    const int N = static_cast<int>(dag.vals.size());
    std::vector<uint8_t> vis(static_cast<size_t>(N), 0);
    std::vector<int> stk;
    stk.reserve(static_cast<size_t>(N));

    for (int u = 0; u < N; ++u) {
        if (dag.is_start[static_cast<size_t>(u)]) vis[static_cast<size_t>(u)] = 1;
    }
    for (u64 t : keep_targets) {
        auto it = dag.val_to_first_node.find(t);
        if (it != dag.val_to_first_node.end()) stk.push_back(it->second);
    }
    while (!stk.empty()) {
        int u = stk.back();
        stk.pop_back();
        if (u < 0 || u >= N || vis[static_cast<size_t>(u)]) continue;
        vis[static_cast<size_t>(u)] = 1;
        int a = dag.pa[static_cast<size_t>(u)];
        int b = dag.pb[static_cast<size_t>(u)];
        if (a >= 0 && !vis[static_cast<size_t>(a)]) stk.push_back(a);
        if (b >= 0 && !vis[static_cast<size_t>(b)]) stk.push_back(b);
    }

    std::vector<u64> out;
    std::unordered_set<u64> seen;
    out.reserve(static_cast<size_t>(N));
    for (int u = 0; u < N; ++u) {
        if (vis[static_cast<size_t>(u)]) {
            u64 v = dag.vals[static_cast<size_t>(u)];
            if (seen.insert(v).second) out.push_back(v);
        }
    }
    return out;
}

inline ValuePool make_seeded_pool(const std::vector<u64>& starts,
                                  u64 limit,
                                  const std::vector<u64>& cone_vals) {
    ValuePool pool(starts, limit);
    for (u64 v : cone_vals) pool.add_trusted_seed(v);
    return pool;
}

inline std::vector<int> compute_target_exclusive_costs(const ExecutedDag& dag,
                                                       const std::vector<u64>& targets) {
    const int N = static_cast<int>(dag.vals.size());
    const size_t nT = targets.size();
    std::vector<int> owner(static_cast<size_t>(N), -1); // -1=unseen, >=0=unique target, -2=shared
    std::vector<uint8_t> vis(static_cast<size_t>(N), 0);
    std::vector<int> stk;
    stk.reserve(static_cast<size_t>(N));

    for (size_t ti = 0; ti < nT; ++ti) {
        std::fill(vis.begin(), vis.end(), 0);
        auto it = dag.val_to_first_node.find(targets[ti]);
        if (it == dag.val_to_first_node.end()) continue;
        stk.clear();
        stk.push_back(it->second);
        while (!stk.empty()) {
            int u = stk.back();
            stk.pop_back();
            if (u < 0 || u >= N || vis[static_cast<size_t>(u)]) continue;
            vis[static_cast<size_t>(u)] = 1;
            if (!dag.is_start[static_cast<size_t>(u)]) {
                int& own = owner[static_cast<size_t>(u)];
                if (own == -1) own = static_cast<int>(ti);
                else if (own != static_cast<int>(ti)) own = -2;
            }
            int a = dag.pa[static_cast<size_t>(u)];
            int b = dag.pb[static_cast<size_t>(u)];
            if (a >= 0) stk.push_back(a);
            if (b >= 0) stk.push_back(b);
        }
    }

    std::vector<int> excl(nT, 0);
    for (int u = 0; u < N; ++u) {
        int own = owner[static_cast<size_t>(u)];
        if (own >= 0) excl[static_cast<size_t>(own)]++;
    }
    return excl;
}

// ============================================================================
// Fast 1-Op Closure Table Over a Live Pool (for Exact 2-Op & 3-Op LNS / Graft)
// ============================================================================

struct Off1Node {
    u64 a = 0;
    u64 b = 0;
    char op = '+';
};

inline std::unordered_map<u64, Off1Node> build_off1_table(const std::vector<u64>& live,
                                                          u64 limit,
                                                          size_t max_entries = 180000) {
    std::unordered_map<u64, Off1Node> tbl;
    const size_t n = std::min<size_t>(live.size(), 260);
    tbl.reserve(std::min<size_t>(max_entries, n * n * 2 + 64));

    std::unordered_set<u64> lset(live.begin(), live.end());
    auto put = [&](u64 v, u64 a, u64 b, char op) {
        if (v == 0ULL || v > limit || lset.count(v) || tbl.size() >= max_entries) return;
        tbl.emplace(v, Off1Node{a, b, op});
    };

    for (size_t i = 0; i < n && tbl.size() < max_entries; ++i) {
        u64 a = live[i];
        for (size_t j = i; j < n && tbl.size() < max_entries; ++j) {
            u64 b = live[j];
            u64 r = 0;
            if (safe_add(a, b, limit, r)) put(r, a, b, '+');
            if (safe_mul(a, b, limit, r)) put(r, a, b, '*');
            if (a > b && safe_sub(a, b, limit, r)) put(r, a, b, '-');
            else if (b > a && safe_sub(b, a, limit, r)) put(r, b, a, '-');
            if (a >= b && safe_div(a, b, limit, r)) put(r, a, b, '/');
            else if (b > a && safe_div(b, a, limit, r)) put(r, b, a, '/');
        }
    }
    return tbl;
}

inline bool emit_off1_node(ValuePool& p, const Off1Node& nd) {
    if (nd.op == '+') return p.emit_add(nd.a, nd.b);
    if (nd.op == '-') return p.emit_sub(nd.a, nd.b);
    if (nd.op == '*') return p.emit_mul(nd.a, nd.b);
    return p.emit_div(nd.a, nd.b);
}

// Check if target value `W` can be derived in <= 2 ops from (base_vals, off1),
// returning (matched_u_in_off1, x_in_base, final_op, x_is_lhs).
inline bool find_2op_from_off1(u64 W,
                               const std::vector<u64>& base_vals,
                               u64 limit,
                               const std::unordered_map<u64, Off1Node>& off1,
                               u64& out_u,
                               Off1Node& out_unode,
                               u64& out_x,
                               char& out_op,
                               bool& out_x_lhs) {
    for (u64 x : base_vals) {
        if (W > x) {
            auto it = off1.find(W - x);
            if (it != off1.end()) {
                out_u = W - x; out_unode = it->second; out_x = x; out_op = '+'; out_x_lhs = false;
                return true;
            }
        }
        u64 sum = 0;
        if (safe_add(W, x, limit, sum)) {
            auto it = off1.find(sum);
            if (it != off1.end()) {
                out_u = sum; out_unode = it->second; out_x = x; out_op = '-'; out_x_lhs = false;
                return true;
            }
        }
        if (x > W) {
            auto it = off1.find(x - W);
            if (it != off1.end()) {
                out_u = x - W; out_unode = it->second; out_x = x; out_op = '-'; out_x_lhs = true;
                return true;
            }
        }
        if (x >= 2ULL && W % x == 0ULL) {
            auto it = off1.find(W / x);
            if (it != off1.end()) {
                out_u = W / x; out_unode = it->second; out_x = x; out_op = '*'; out_x_lhs = false;
                return true;
            }
        }
        u64 prod = 0;
        if (x >= 2ULL && safe_mul(W, x, limit, prod)) {
            auto it = off1.find(prod);
            if (it != off1.end()) {
                out_u = prod; out_unode = it->second; out_x = x; out_op = '/'; out_x_lhs = false;
                return true;
            }
        }
        if (x > W && x % W == 0ULL) {
            auto it = off1.find(x / W);
            if (it != off1.end()) {
                out_u = x / W; out_unode = it->second; out_x = x; out_op = '/'; out_x_lhs = true;
                return true;
            }
        }
    }
    return false;
}

inline bool emit_op_pair(ValuePool& p, u64 a, u64 b, char op) {
    if (op == '+') return p.emit_add(a, b);
    if (op == '-') return p.emit_sub(a, b);
    if (op == '*') return p.emit_mul(a, b);
    return p.emit_div(a, b);
}

// Try to derive `target` from `base_vals` in <= lim_ops new ops using:
//   1-op -> 2-op (Off1 x base) -> 3-op Parallel MITM (Off1 x Off1) ->
//   3-op Sequential MITM ((Off1 op2 base) op3 base) -> Warm-Aware LLL Exact-Div!
inline bool try_lll_or_off1_replace_target(u64 T,
                                           int excl_budget,
                                           const std::vector<u64>& base_vals,
                                           const std::vector<u64>& starts,
                                           u64 limit,
                                           const SmallCostTable& tbl,
                                           const std::unordered_map<u64, Off1Node>& off1,
                                           ValuePool& pool_out,
                                           bool allow_tie = false) {
    const int lim_ops = allow_tie ? excl_budget : (excl_budget - 1);
    if (lim_ops < 0) return false;
    ValuePool base_pool = make_seeded_pool(starts, limit, base_vals);
    if (base_pool.has(T)) {
        pool_out = std::move(base_pool);
        return true;
    }
    if (lim_ops < 1) return false;

    // 1. Check 1-op (<= 1 new op)
    if (base_pool.try_build_in_1(T)) {
        pool_out = std::move(base_pool);
        return true;
    }

    // 2. Check 2-op via Off1 x base (<= 2 new ops)
    if (lim_ops >= 2) {
        u64 u = 0, x = 0;
        Off1Node unode;
        char op = '+';
        bool xlhs = false;
        if (find_2op_from_off1(T, base_vals, limit, off1, u, unode, x, op, xlhs)) {
            ValuePool p = base_pool;
            if (emit_off1_node(p, unode) &&
                emit_op_pair(p, xlhs ? x : u, xlhs ? u : x, op) &&
                p.has(T)) {
                pool_out = std::move(p);
                return true;
            }
        }
    }

    // 3. Check 3-op Parallel MITM (T = u1 op3 u2, BOTH u1, u2 in Off1!) AND
    //    3-op Sequential MITM (T = (u op2 x) op3 y, u in Off1, x, y in base_vals!)
    if (lim_ops >= 3) {
        // 3a. Sequential 3-op: invert last op y in base_vals -> W = T inv_op3 y -> find_2op_from_off1(W)
        //     Prioritize smaller & mid-scale base_vals first for speed!
        const size_t n_seq = std::min<size_t>(base_vals.size(), 140);
        for (size_t yi = 0; yi < n_seq; ++yi) {
            u64 y = base_vals[yi];
            // Try all 6 inverse candidates W such that (W op3 y == T) or (y op3 W == T)
            struct InvCand { u64 W; char op; bool y_lhs; };
            InvCand cands[6];
            int nc = 0;
            if (T > y) cands[nc++] = {T - y, '+', false};
            u64 sum = 0;
            if (safe_add(T, y, limit, sum)) cands[nc++] = {sum, '-', false};
            if (y > T) cands[nc++] = {y - T, '-', true};
            if (y >= 2ULL && T % y == 0ULL) cands[nc++] = {T / y, '*', false};
            u64 prod = 0;
            if (y >= 2ULL && safe_mul(T, y, limit, prod)) cands[nc++] = {prod, '/', false};
            if (y > T && y % T == 0ULL) cands[nc++] = {y / T, '/', true};

            for (int c = 0; c < nc; ++c) {
                u64 u = 0, x = 0;
                Off1Node unode;
                char op2 = '+';
                bool xlhs = false;
                if (find_2op_from_off1(cands[c].W, base_vals, limit, off1, u, unode, x, op2, xlhs)) {
                    ValuePool p = base_pool;
                    if (emit_off1_node(p, unode) &&
                        emit_op_pair(p, xlhs ? x : u, xlhs ? u : x, op2) &&
                        emit_op_pair(p, cands[c].y_lhs ? y : cands[c].W,
                                     cands[c].y_lhs ? cands[c].W : y, cands[c].op) &&
                        p.has(T)) {
                        pool_out = std::move(p);
                        return true;
                    }
                }
            }
        }

        // 3b. Parallel 3-op MITM: T = u1 op3 u2 where BOTH u1, u2 in Off1!
        //     Scan up to 4500 entries of off1 (covers (a*b)+/-(c*d), (a+b)*(c+d), (a*b)/(c+d)!)
        size_t scanned = 0;
        for (const auto& [u1, nd1] : off1) {
            if (++scanned > 4500) break;
            auto try_pair = [&](u64 u2, char op3, bool u1_lhs) -> bool {
                auto it2 = off1.find(u2);
                if (it2 == off1.end()) return false;
                ValuePool p = base_pool;
                if (emit_off1_node(p, nd1) && emit_off1_node(p, it2->second) &&
                    emit_op_pair(p, u1_lhs ? u1 : u2, u1_lhs ? u2 : u1, op3) &&
                    p.has(T)) {
                    pool_out = std::move(p);
                    return true;
                }
                return false;
            };
            if (T > u1 && try_pair(T - u1, '+', true)) return true;
            u64 sum = 0;
            if (safe_add(T, u1, limit, sum) && try_pair(sum, '-', false)) return true;
            if (u1 > T && try_pair(u1 - T, '-', true)) return true;
            if (u1 >= 2ULL && T % u1 == 0ULL && try_pair(T / u1, '*', true)) return true;
            u64 prod = 0;
            if (u1 >= 2ULL && safe_mul(T, u1, limit, prod) && try_pair(prod, '/', false)) return true;
            if (u1 > T && u1 % T == 0ULL && try_pair(u1 / T, '/', true)) return true;
        }
    }

    // 4. Warm-Aware LLL Binary Rational Relation Search against nearby-scale values in `base_vals`!
    // Finds d * T = a * v_i +/- b * v_j + r with <= lim_ops new ops!
    if (lim_ops >= 3) {
        std::vector<u64> anchors;
        anchors.reserve(base_vals.size());
        double logT = std::log2(static_cast<double>(std::max<u64>(2ULL, T)));
        for (u64 v : base_vals) {
            if (v >= 16ULL && v != T) anchors.push_back(v);
        }
        std::sort(anchors.begin(), anchors.end(), [&](u64 x, u64 y) {
            double dx = std::abs(std::log2(static_cast<double>(x)) - logT);
            double dy = std::abs(std::log2(static_cast<double>(y)) - logT);
            if (dx != dy) return dx < dy;
            return x < y;
        });
        if (anchors.size() > 20) anchors.resize(20);

        const size_t nA = anchors.size();
        for (size_t i = 0; i < nA; ++i) {
            for (size_t j = i + 1; j < std::min<size_t>(nA, i + 7); ++j) {
                u64 v0 = anchors[i], v1 = anchors[j];
                std::vector<std::vector<i128>> B(3, std::vector<i128>(4, 0));
                constexpr i128 W = static_cast<i128>(1) << 18;
                B[0] = {W * static_cast<i128>(v0), 1, 0, 0};
                B[1] = {W * static_cast<i128>(v1), 0, 1, 0};
                B[2] = {W * static_cast<i128>(T),  0, 0, 1};
                lll_reduce(B, 0.99L, 120);

                for (size_t row = 0; row < 3; ++row) {
                    i128 c0 = B[row][1], c1 = B[row][2], c2 = B[row][3];
                    if (c2 == 0 || c0 == 0 || c1 == 0) continue;
                    i128 ac0 = c0 >= 0 ? c0 : -c0;
                    i128 ac1 = c1 >= 0 ? c1 : -c1;
                    i128 ac2 = c2 >= 0 ? c2 : -c2;
                    if (ac0 > 32 || ac1 > 32 || ac2 > 32) continue;

                    i128 res = c0 * static_cast<i128>(v0) +
                               c1 * static_cast<i128>(v1) +
                               c2 * static_cast<i128>(T);
                    i128 ares = res >= 0 ? res : -res;
                    if (ares > 4096) continue;

                    i64 sgn = (c2 > 0) ? 1 : -1;
                    i64 d = static_cast<i64>(ac2);
                    i64 a = -sgn * static_cast<i64>(c0);
                    i64 b = -sgn * static_cast<i64>(c1);
                    i64 r = sgn * static_cast<i64>(res);
                    double est_c = 1e9;
                    if (check_binary_lll_feasible(v0, v1, T, a, b, d, r, limit, tbl, base_pool, est_c)) {
                        if (est_c <= static_cast<double>(lim_ops) + 0.5) {
                            ValuePool p = base_pool;
                            size_t before = p.vals.size();
                            if (emit_binary_lll_edge(p, tbl, v0, v1, T, a, b, d, r)) {
                                int added = static_cast<int>(p.vals.size() - before);
                                if (added <= lim_ops) {
                                    pool_out = std::move(p);
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return false;
}

// ============================================================================
// Internal Hub-Cone Drop (`DropHub`) & Shared-Ancestor Pair/Triple Cluster Finder
// ============================================================================

struct HubDropCluster {
    std::vector<u64> drop_targets;
    std::vector<u64> keep_targets;
    std::vector<u64> cone_keep;
    int freed_ops = 0;
    u64 hub_val = 0;
    std::string kind; // "drop_hub" or "drop_pair"
};

inline std::vector<HubDropCluster> find_hub_drop_and_pair_clusters(
    const ExecutedDag& dag,
    const std::vector<u64>& targets,
    int max_clusters = 36) {
    const int N = static_cast<int>(dag.vals.size());
    const size_t nT = targets.size();
    if (nT < 3 || N == 0) return {};

    // Precompute backward ancestor cone bitset/vector per target
    std::vector<std::vector<uint8_t>> t_cones(nT, std::vector<uint8_t>(static_cast<size_t>(N), 0));
    std::vector<int> stk;
    stk.reserve(static_cast<size_t>(N));
    std::unordered_set<u64> tset(targets.begin(), targets.end());

    for (size_t ti = 0; ti < nT; ++ti) {
        auto it = dag.val_to_first_node.find(targets[ti]);
        if (it == dag.val_to_first_node.end()) continue;
        stk.clear();
        stk.push_back(it->second);
        auto& vis = t_cones[ti];
        while (!stk.empty()) {
            int u = stk.back();
            stk.pop_back();
            if (u < 0 || u >= N || vis[static_cast<size_t>(u)]) continue;
            vis[static_cast<size_t>(u)] = 1;
            int a = dag.pa[static_cast<size_t>(u)];
            int b = dag.pb[static_cast<size_t>(u)];
            if (a >= 0 && !vis[static_cast<size_t>(a)]) stk.push_back(a);
            if (b >= 0 && !vis[static_cast<size_t>(b)]) stk.push_back(b);
        }
    }

    int total_non_start = 0;
    for (int u = 0; u < N; ++u) {
        if (!dag.is_start[static_cast<size_t>(u)]) ++total_non_start;
    }

    std::vector<HubDropCluster> out;
    std::unordered_set<u64> seen_masks;

    auto add_cluster_from_drop_indices = [&](const std::vector<size_t>& drop_idx, u64 hub_v, const std::string& kind) {
        if (drop_idx.size() < 2 || drop_idx.size() >= nT) return;
        u64 mask = 0ULL;
        for (size_t idx : drop_idx) {
            if (idx < 64) mask |= (1ULL << idx);
        }
        if (!seen_masks.insert(mask).second) return;

        std::vector<uint8_t> is_drop(nT, 0);
        for (size_t idx : drop_idx) is_drop[idx] = 1;

        std::vector<uint8_t> keep_node(static_cast<size_t>(N), 0);
        for (int u = 0; u < N; ++u) {
            if (dag.is_start[static_cast<size_t>(u)]) keep_node[static_cast<size_t>(u)] = 1;
        }
        HubDropCluster cl;
        cl.hub_val = hub_v;
        cl.kind = kind;
        for (size_t ti = 0; ti < nT; ++ti) {
            if (is_drop[ti]) {
                cl.drop_targets.push_back(targets[ti]);
            } else {
                cl.keep_targets.push_back(targets[ti]);
                const auto& vc = t_cones[ti];
                for (int u = 0; u < N; ++u) {
                    if (vc[static_cast<size_t>(u)]) keep_node[static_cast<size_t>(u)] = 1;
                }
            }
        }
        int kept_non_start = 0;
        std::unordered_set<u64> seen_v;
        for (int u = 0; u < N; ++u) {
            if (keep_node[static_cast<size_t>(u)]) {
                if (!dag.is_start[static_cast<size_t>(u)]) ++kept_non_start;
                u64 v = dag.vals[static_cast<size_t>(u)];
                if (seen_v.insert(v).second) cl.cone_keep.push_back(v);
            }
        }
        cl.freed_ops = total_non_start - kept_non_start;
        if (cl.freed_ops >= static_cast<int>(cl.drop_targets.size()) + 2) {
            out.push_back(std::move(cl));
        }
    };

    // 1. Internal non-target hub drops: every node h whose dependent target set has size 2..10
    for (int h = 0; h < N; ++h) {
        if (dag.is_start[static_cast<size_t>(h)]) continue;
        if (tset.count(dag.vals[static_cast<size_t>(h)])) continue;
        std::vector<size_t> dep;
        for (size_t ti = 0; ti < nT; ++ti) {
            if (t_cones[ti][static_cast<size_t>(h)]) dep.push_back(ti);
        }
        if (dep.size() >= 2 && dep.size() <= 10) {
            add_cluster_from_drop_indices(dep, dag.vals[static_cast<size_t>(h)], "drop_hub");
        }
    }

    // 2. Shared-ancestor target PAIRS (breaks excl <= 2 barrier when two targets share exclusive hubs!)
    auto excl = compute_target_exclusive_costs(dag, targets);
    for (int u = 0; u < N; ++u) {
        if (dag.is_start[static_cast<size_t>(u)]) continue;
        int c0 = -1, c1 = -1, cnt = 0;
        for (size_t ti = 0; ti < nT; ++ti) {
            if (t_cones[ti][static_cast<size_t>(u)]) {
                if (cnt == 0) c0 = static_cast<int>(ti);
                else if (cnt == 1) c1 = static_cast<int>(ti);
                ++cnt;
                if (cnt > 2) break;
            }
        }
        if (cnt == 2) {
            add_cluster_from_drop_indices({static_cast<size_t>(c0), static_cast<size_t>(c1)},
                                          dag.vals[static_cast<size_t>(u)], "drop_pair");
        }
    }
    (void)excl;

    // Sort by (freed_ops / drop_targets.size()) blended with freed_ops (strict weak ordering!)
    std::sort(out.begin(), out.end(), [](const HubDropCluster& a, const HubDropCluster& b) {
        double sa = static_cast<double>(a.freed_ops) / static_cast<double>(a.drop_targets.size()) +
                    0.06 * static_cast<double>(a.freed_ops);
        double sb = static_cast<double>(b.freed_ops) / static_cast<double>(b.drop_targets.size()) +
                    0.06 * static_cast<double>(b.freed_ops);
        if (sa != sb) return sa > sb;
        if (a.freed_ops != b.freed_ops) return a.freed_ops > b.freed_ops;
        return a.hub_val < b.hub_val;
    });
    if (static_cast<int>(out.size()) > max_clusters) {
        out.resize(static_cast<size_t>(max_clusters));
    }
    return out;
}

// ============================================================================
// Sequential Greedy Exact 1/2/3-Op MITM + Free-Pool LLL Cluster Re-Bridger
// ============================================================================

inline bool resynthesize_cluster_mitm_lll(ValuePool& pool,
                                          const SmallCostTable& tbl,
                                          const std::vector<u64>& sub_targets,
                                          double budget_ms = 220.0) {
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    const size_t nS = sub_targets.size();
    std::vector<uint8_t> done(nS, 0);
    int rem = 0;
    for (size_t i = 0; i < nS; ++i) {
        if (pool.has(sub_targets[i])) done[i] = 1;
        else ++rem;
    }

    while (rem > 0 && elapsed_ms() < budget_ms) {
        // 1. Free 1-op sweep first (0 extra search cost!)
        bool progress = false;
        for (size_t i = 0; i < nS; ++i) {
            if (!done[i] && pool.try_build_in_1(sub_targets[i])) {
                done[i] = 1;
                --rem;
                progress = true;
            }
        }
        if (progress) continue;

        // 2. Build Off1 over current pool and find the cheapest remaining target in <= 3 ops (or LLL)!
        auto off1 = build_off1_table(pool.vals, pool.limit, 130000);
        int best_i = -1;
        int best_added = 1000000;
        ValuePool best_next;

        for (size_t i = 0; i < nS && elapsed_ms() < budget_ms; ++i) {
            if (done[i]) continue;
            // Try budget 2 first, then 3, then 5 (for LLL exact-div!)
            for (int try_b : {2, 3, 5}) {
                if (try_b >= best_added) break;
                ValuePool cand;
                if (try_lll_or_off1_replace_target(sub_targets[i], try_b, pool.vals, pool.starts,
                                                   pool.limit, tbl, off1, cand, true)) {
                    int added = static_cast<int>(cand.vals.size()) - static_cast<int>(pool.vals.size());
                    if (added < best_added) {
                        best_added = added;
                        best_i = static_cast<int>(i);
                        best_next = std::move(cand);
                    }
                    break;
                }
            }
        }

        if (best_i >= 0) {
            pool = std::move(best_next);
            done[static_cast<size_t>(best_i)] = 1;
            --rem;
        } else {
            // Fall back to building the smallest remaining target via ensure_value so it seeds the rest
            size_t pick = nS;
            for (size_t i = 0; i < nS; ++i) {
                if (!done[i] && (pick == nS || sub_targets[i] < sub_targets[pick])) pick = i;
            }
            if (pick == nS) break;
            pool.ensure_value(sub_targets[pick], tbl);
            done[pick] = pool.has(sub_targets[pick]) ? 1 : 0;
            --rem;
        }
    }

    for (u64 t : sub_targets) {
        if (!pool.has(t)) pool.ensure_value(t, tbl);
    }
    for (u64 t : sub_targets) {
        if (!pool.has(t)) return false;
    }
    return true;
}

// ============================================================================
// Generate All Warm-Grafted Candidates from an Incumbent Program (--init-csv)
// ============================================================================

inline std::vector<PoolCandidate> generate_warm_graft_candidates(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& init_prog,
    const SmallCostTable& tbl,
    const std::vector<PoolCandidate>& cold_cands,
    double budget_ms = 2500.0,
    u64 seed = 42) {
    std::vector<PoolCandidate> out;
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    std::vector<u64> starts, targets;
    for (int64_t v : puzzle.starting_values) starts.push_back(static_cast<u64>(v));
    for (int64_t v : puzzle.targets) targets.push_back(static_cast<u64>(v));
    const u64 limit = static_cast<u64>(puzzle.value_limit);
    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);

    ExecutedDag dag = trace_program_dag(puzzle, init_prog);
    std::vector<u64> warm_vals;
    std::unordered_set<u64> warm_set;
    for (u64 v : dag.vals) {
        if (warm_set.insert(v).second) warm_vals.push_back(v);
    }
    const size_t warm_ops = init_prog.size();

    auto register_cand = [&](const std::string& name, const std::string& mod, const std::vector<u64>& raw) {
        std::unordered_set<u64> rset(raw.begin(), raw.end());
        for (u64 t : targets) {
            if (!rset.count(t)) return;
        }
        auto pv = prune_value_set(spec, raw);
        size_t ops = count_non_start(pv, starts);
        if (ops <= warm_ops + 2) {
            out.push_back(PoolCandidate{name, mod, std::move(pv), ops});
        }
    };

    // ------------------------------------------------------------------------
    // Graft 1: Warm-Aware LLL & Off1 Exact-Div Shortcut Surgery (per target!)
    // ------------------------------------------------------------------------
    {
        auto excl = compute_target_exclusive_costs(dag, targets);
        std::vector<size_t> order(targets.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return excl[a] > excl[b]; });

        std::vector<u64> cur_vals = warm_vals;
        int surgery_hits = 0;

        for (size_t ti : order) {
            if (excl[ti] < 2 || elapsed_ms() > budget_ms * 0.30) break;
            std::vector<u64> other_targets;
            other_targets.reserve(targets.size());
            for (size_t j = 0; j < targets.size(); ++j) {
                if (j != ti) other_targets.push_back(targets[j]);
            }
            auto cone_other = extract_cone_values(dag, other_targets);
            auto off1 = build_off1_table(cone_other, limit, 90000);
            ValuePool rep_pool;
            if (try_lll_or_off1_replace_target(targets[ti], excl[ti], cone_other, starts,
                                               limit, tbl, off1, rep_pool)) {
                auto pv = prune_value_set(spec, rep_pool.vals);
                size_t new_ops = count_non_start(pv, starts);
                if (new_ops < warm_ops) {
                    out.push_back(PoolCandidate{"warm_lll_surgery_t" + std::to_string(ti),
                                                "warm_graft", pv, new_ops});
                }
                // Also accumulate into combined surgery union!
                for (u64 v : rep_pool.vals) cur_vals.push_back(v);
                ++surgery_hits;
            }
        }
        if (surgery_hits > 0) {
            register_cand("warm_lll_surgery_all", "warm_graft", cur_vals);
        }
    }

    // ------------------------------------------------------------------------
    // Graft 2: Multi-Order Union Splicing (V_warm U V_cold) for Every Cold Module
    // ------------------------------------------------------------------------
    for (size_t ci = 0; ci < cold_cands.size() && elapsed_ms() < budget_ms * 0.55; ++ci) {
        const auto& cc = cold_cands[ci];
        std::vector<u64> merged = warm_vals;
        merged.insert(merged.end(), cc.pruned_vals.begin(), cc.pruned_vals.end());

        std::unordered_set<u64> cold_set(cc.pruned_vals.begin(), cc.pruned_vals.end());
        std::unordered_set<u64> warm_only, cold_only;
        for (u64 v : warm_vals) {
            if (!cold_set.count(v)) warm_only.insert(v);
        }
        for (u64 v : cc.pruned_vals) {
            if (!warm_set.count(v)) cold_only.insert(v);
        }

        // Order A: Prefer dropping warm-only intermediates (accepts v6 algebraic sub-DAGs!)
        {
            auto pv = prune_value_set_ordered(spec, merged, warm_only, true);
            size_t ops = count_non_start(pv, starts);
            if (ops <= warm_ops + 1) {
                out.push_back(PoolCandidate{"warm_splice_pref_" + cc.name, cc.module, std::move(pv), ops});
            }
        }
        // Order B: Prefer dropping cold-only intermediates (cherry-picks strictly winning shortcuts!)
        {
            auto pv = prune_value_set_ordered(spec, merged, cold_only, true);
            size_t ops = count_non_start(pv, starts);
            if (ops <= warm_ops + 1) {
                out.push_back(PoolCandidate{"warm_splice_keep_" + cc.name, cc.module, std::move(pv), ops});
            }
        }
        // Order C: Smallest-first neutral union pruning
        {
            static const std::unordered_set<u64> empty_drop;
            auto pv = prune_value_set_ordered(spec, merged, empty_drop, false);
            size_t ops = count_non_start(pv, starts);
            if (ops <= warm_ops + 1) {
                out.push_back(PoolCandidate{"warm_splice_bal_" + cc.name, cc.module, std::move(pv), ops});
            }
        }
    }

    // ------------------------------------------------------------------------
    // Graft 3: Dominant-Decade Structured-Half Grafting (Huge on `mixed`!)
    // ------------------------------------------------------------------------
    auto part = find_dominant_decade(targets, 1.0);
    if (part.out_dom.size() >= 2 && part.in_dom.size() >= 4 && part.frac_dom <= 0.90 &&
        elapsed_ms() < budget_ms * 0.78) {
        auto cone_dom = extract_cone_values(dag, part.in_dom);
        // Module A (VAC mul+div) seeded with Cone(C_dom)
        {
            ValuePool p = make_seeded_pool(starts, limit, cone_dom);
            solve_vac_div(p, tbl, part.out_dom, 18, 48, 14, 24, 250.0, seed + 11);
            register_cand("warm_dom_vac", "vac_div", p.vals);
        }
        // Module B (Free-Pool-Anchored LLL + Exact-Div Hyper-DAG) seeded with Cone(C_dom)
        {
            ValuePool p = make_seeded_pool(starts, limit, cone_dom);
            solve_lll_target_dag_with_anchors(p, tbl, part.out_dom, cone_dom, 48, 14, 260.0);
            register_cand("warm_dom_lll", "lll_lattice", p.vals);
        }
        // Sequential 1/2/3-op MITM + LLL Re-Bridge seeded with Cone(C_dom)
        {
            ValuePool p = make_seeded_pool(starts, limit, cone_dom);
            resynthesize_cluster_mitm_lll(p, tbl, part.out_dom, 260.0);
            register_cand("warm_dom_mitm", "warm_graft", p.vals);
        }
        // Module C (Euclidean Hub + Joint q/r DAG) seeded with Cone(C_dom)
        {
            ValuePool p = make_seeded_pool(starts, limit, cone_dom);
            auto hubs_out = discover_euclidean_hubs_v6(part.out_dom, limit, tbl, p, 7.5, 16, 180.0);
            if (!hubs_out.empty()) {
                solve_euclidean_hubs_v6(p, tbl, part.out_dom, hubs_out, 6, 220.0);
                register_cand("warm_dom_euc", "euclidean_hub", p.vals);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Graft 4: Expensive-Tail Algebraic Grafting (Top 40% & 65% most expensive targets!)
    // ------------------------------------------------------------------------
    if (targets.size() >= 6 && elapsed_ms() < budget_ms * 0.96) {
        auto excl = compute_target_exclusive_costs(dag, targets);
        std::vector<size_t> idx(targets.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return excl[a] > excl[b]; });

        for (double frac : {0.40, 0.65}) {
            if (elapsed_ms() > budget_ms * 0.96) break;
            size_t n_rep = std::max<size_t>(3, static_cast<size_t>(std::round(frac * static_cast<double>(targets.size()))));
            if (n_rep >= targets.size()) continue;
            std::vector<u64> rep_targets, keep_targets;
            for (size_t k = 0; k < targets.size(); ++k) {
                if (k < n_rep) rep_targets.push_back(targets[idx[k]]);
                else keep_targets.push_back(targets[idx[k]]);
            }
            auto cone_keep = extract_cone_values(dag, keep_targets);
            std::string tag = (frac < 0.5) ? "40" : "65";

            // VAC mul+div on expensive tail
            {
                ValuePool p = make_seeded_pool(starts, limit, cone_keep);
                solve_vac_div(p, tbl, rep_targets, 18, 48, 12, 20, 200.0, seed + 31);
                register_cand("warm_tail" + tag + "_vac", "vac_div", p.vals);
            }
            // Free-Pool-Anchored LLL Target DAG on expensive tail
            {
                ValuePool p = make_seeded_pool(starts, limit, cone_keep);
                solve_lll_target_dag_with_anchors(p, tbl, rep_targets, cone_keep, 48, 12, 220.0);
                register_cand("warm_tail" + tag + "_lll", "lll_lattice", p.vals);
            }
            // Exact 1/2/3-op MITM + LLL Re-Bridge on expensive tail
            {
                ValuePool p = make_seeded_pool(starts, limit, cone_keep);
                resynthesize_cluster_mitm_lll(p, tbl, rep_targets, 220.0);
                register_cand("warm_tail" + tag + "_mitm", "warm_graft", p.vals);
            }
            // Euclidean Hub + Joint q/r DAG on expensive tail
            {
                ValuePool p = make_seeded_pool(starts, limit, cone_keep);
                auto hubs_t = discover_euclidean_hubs_v6(rep_targets, limit, tbl, p, 8.0, 14, 140.0);
                if (!hubs_t.empty()) {
                    solve_euclidean_hubs_v6(p, tbl, rep_targets, hubs_t, 5, 180.0);
                    register_cand("warm_tail" + tag + "_euc", "euclidean_hub", p.vals);
                }
            }
        }
    }

    return out;
}

// ============================================================================
// Iterative Value-Pool LNS Polish (Off1 + LLL Exact-Div) on CompiledProgram
// ============================================================================

inline void polish_compiled_v6(const santa2026::Puzzle& puzzle,
                               const SmallCostTable& tbl,
                               CompiledProgram& best,
                               double budget_ms = 2000.0,
                               u64 seed = 777) {
    if (!best.valid) return;
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    std::vector<u64> starts, targets;
    for (int64_t v : puzzle.starting_values) starts.push_back(static_cast<u64>(v));
    for (int64_t v : puzzle.targets) targets.push_back(static_cast<u64>(v));
    const u64 limit = static_cast<u64>(puzzle.value_limit);
    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);

    for (int pass = 0; pass < 4 && elapsed_ms() < budget_ms; ++pass) {
        bool improved = false;
        ExecutedDag dag = trace_program_dag(puzzle, best.program);
        auto excl = compute_target_exclusive_costs(dag, targets);

        std::vector<size_t> order(targets.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return excl[a] > excl[b]; });

        for (size_t ti : order) {
            if (excl[ti] < 2 || elapsed_ms() > budget_ms) break;
            std::vector<u64> other_targets;
            other_targets.reserve(targets.size());
            for (size_t j = 0; j < targets.size(); ++j) {
                if (j != ti) other_targets.push_back(targets[j]);
            }
            auto cone_other = extract_cone_values(dag, other_targets);
            auto off1 = build_off1_table(cone_other, limit, 150000);
            ValuePool rep;
            if (try_lll_or_off1_replace_target(targets[ti], excl[ti], cone_other, starts,
                                               limit, tbl, off1, rep)) {
                auto pv = prune_value_set(spec, rep.vals);
                size_t est = count_non_start(pv, starts);
                if (static_cast<int>(est) <= best.ops) {
                    std::string mod = (best.module == "warm_init") ? "warm_graft" : best.module;
                    auto cp = compile_and_verify(puzzle, pv, best.strategy + "+lns_v6",
                                                 mod, 120.0, seed + ti + static_cast<size_t>(pass * 97), false);
                    if (cp.valid && (cp.ops < best.ops ||
                                     (cp.ops == best.ops && cp.peak_regs < best.peak_regs))) {
                        best = std::move(cp);
                        improved = true;
                        break; // refresh ExecutedDag immediately!
                    }
                }
            }
        }
        if (!improved) break;
    }
}

}  // namespace struct_v6
