#pragma once

// Clean-room C++20 Module 3: Exact/Beam Multi-Output Local Sub-DAG Window Rewriter
// Extracts 4..20-op connected internal sub-DAGs (<= 6 boundary outputs) and re-synthesizes
// them using exact D1/B1 multi-output hub collisions, exact-division (`/`) & bilinear
// rewrites, and admissible-pruned multi-output beam search.

#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace struct_lns {

struct SubDagWindow {
    std::vector<int> nodes;      // non-start node indices in W
    std::vector<int> in_nodes;   // external nodes outside W feeding into W
    std::vector<int> out_nodes;  // nodes in W that are targets or read outside W
    int leverage = 0;            // |W| - |Out(W)|
};

struct WindowStats {
    int windows_extracted = 0;
    int windows_tried = 0;
    int wins = 0;
    int ops_saved = 0;
};

// Build D1 set of all 1-op values from `S` (using `+`, `-`, `*`, exact `/`)
inline void build_d1_set(
    const std::vector<u64>& S,
    const std::unordered_set<u64>& S_set,
    u64 limit,
    std::unordered_set<u64>& d1_out) {
    d1_out.clear();
    const size_t K = S.size();
    d1_out.reserve(K * K * 2 + 64);
    if (!S.empty() && !S_set.count(1ULL)) d1_out.insert(1ULL);
    for (size_t i = 0; i < K; ++i) {
        u64 a = S[i];
        for (size_t j = i; j < K; ++j) {
            u64 b = S[j];
            u64 v = 0;
            if (safe_add(a, b, limit, v) && !S_set.count(v)) d1_out.insert(v);
            if (safe_mul(a, b, limit, v) && !S_set.count(v)) d1_out.insert(v);
            if (b > a) {
                if (safe_sub(b, a, limit, v) && !S_set.count(v)) d1_out.insert(v);
                if (safe_div(b, a, limit, v) && !S_set.count(v)) d1_out.insert(v);
            } else if (a > b) {
                if (safe_sub(a, b, limit, v) && !S_set.count(v)) d1_out.insert(v);
                if (safe_div(a, b, limit, v) && !S_set.count(v)) d1_out.insert(v);
            }
        }
    }
}

// Check if `y` is reachable in 1 op from `full_set` (with compact list `S_full`)
inline bool is_1op_from_set(
    u64 y,
    const std::vector<u64>& S_full,
    const std::unordered_set<u64>& full_set,
    u64 limit) noexcept {
    if (full_set.count(y)) return true;
    if (y == 1ULL && !S_full.empty()) return true;  // a / a
    for (u64 b : S_full) {
        if (y > b && full_set.count(y - b)) return true;
        u64 s = 0;
        if (safe_add(y, b, limit, s) && full_set.count(s)) return true;
        if (b > y && full_set.count(b - y)) return true;
        if (b > 1 && y % b == 0 && full_set.count(y / b)) return true;
        u64 p = 0;
        if (b > 1 && safe_mul(y, b, limit, p) && full_set.count(p)) return true;
        if (b > y && b % y == 0 && full_set.count(b / y)) return true;
    }
    return false;
}

// Compute backward 1-op set B1(y, S): all x in [1, limit] such that x op b = y or b op x = y for b in S
inline void build_b1_vec(
    u64 y,
    const std::vector<u64>& S,
    u64 limit,
    std::vector<u64>& b1_out) {
    b1_out.clear();
    b1_out.reserve(S.size() * 4);
    for (u64 b : S) {
        if (y > b) b1_out.push_back(y - b);
        u64 s = 0;
        if (safe_add(y, b, limit, s)) b1_out.push_back(s);
        if (b > y) b1_out.push_back(b - y);
        if (b > 1 && y % b == 0) b1_out.push_back(y / b);
        u64 p = 0;
        if (b > 1 && safe_mul(y, b, limit, p)) b1_out.push_back(p);  // exact `/` backward!
        if (b > y && b % y == 0) b1_out.push_back(b / y);
    }
    std::sort(b1_out.begin(), b1_out.end());
    b1_out.erase(std::unique(b1_out.begin(), b1_out.end()), b1_out.end());
}

// Enumerate diverse connected sub-DAG windows W with 3 <= |W| <= 20, 1 <= |Out(W)| <= 6, |W| > |Out(W)|
inline std::vector<SubDagWindow> extract_windows(const DagState& dag, size_t max_windows = 140) {
    const int N = dag.n_nodes;
    std::vector<SubDagWindow> out;
    std::unordered_set<u64> seen_fp;

    auto register_window = [&](std::vector<int> nodes) {
        // Keep only non-start active nodes
        std::sort(nodes.begin(), nodes.end());
        nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
        nodes.erase(std::remove_if(nodes.begin(), nodes.end(), [&](int u) {
            return u < dag.n_starts || u >= N || dag.reach_count[static_cast<size_t>(u)] == 0;
        }), nodes.end());
        if (nodes.size() < 3 || nodes.size() > 20) return;

        // Verify connectivity (undirected) and compute In(W), Out(W)
        std::vector<uint8_t> in_w(static_cast<size_t>(N), 0);
        for (int u : nodes) in_w[static_cast<size_t>(u)] = 1;

        std::vector<int> in_nodes;
        std::vector<int> out_nodes;
        std::unordered_set<int> in_seen;
        for (int u : nodes) {
            int a = dag.pa[static_cast<size_t>(u)];
            int b = dag.pb[static_cast<size_t>(u)];
            if (a >= 0 && !in_w[static_cast<size_t>(a)] && in_seen.insert(a).second) in_nodes.push_back(a);
            if (b >= 0 && !in_w[static_cast<size_t>(b)] && in_seen.insert(b).second) in_nodes.push_back(b);

            bool ext = dag.is_target[static_cast<size_t>(u)] != 0;
            if (!ext) {
                for (int c : dag.children[static_cast<size_t>(u)]) {
                    if (dag.reach_count[static_cast<size_t>(c)] > 0 && !in_w[static_cast<size_t>(c)]) {
                        ext = true;
                        break;
                    }
                }
            }
            if (ext) out_nodes.push_back(u);
        }

        if (out_nodes.empty() || out_nodes.size() > 6 || in_nodes.size() > 14) return;
        int lev = static_cast<int>(nodes.size()) - static_cast<int>(out_nodes.size());
        if (lev < 1) return;

        u64 fp = 14695981039346656037ULL;
        for (int u : nodes) {
            fp ^= static_cast<u64>(u + 1);
            fp *= 1099511628211ULL;
        }
        if (!seen_fp.insert(fp).second) return;

        out.push_back(SubDagWindow{std::move(nodes), std::move(in_nodes), std::move(out_nodes), lev});
    };

    // Type 1: Backward dominated cones & bounded 2..3-hop backward cones from every active node
    for (int root = dag.n_starts; root < N; ++root) {
        if (dag.reach_count[static_cast<size_t>(root)] == 0) continue;
        // 1a) Exclusive backward cone of `root` (nodes whose consumers are all inside the cone)
        {
            std::vector<int> cone{root};
            std::vector<uint8_t> in_c(static_cast<size_t>(N), 0);
            in_c[static_cast<size_t>(root)] = 1;
            bool grew = true;
            while (grew && cone.size() < 16) {
                grew = false;
                size_t cur_sz = cone.size();
                for (size_t i = 0; i < cur_sz && cone.size() < 16; ++i) {
                    int u = cone[i];
                    for (int p : {dag.pa[static_cast<size_t>(u)], dag.pb[static_cast<size_t>(u)]}) {
                        if (p < dag.n_starts || in_c[static_cast<size_t>(p)]) continue;
                        if (dag.is_target[static_cast<size_t>(p)]) continue;
                        bool all_in = true;
                        for (int ch : dag.children[static_cast<size_t>(p)]) {
                            if (dag.reach_count[static_cast<size_t>(ch)] > 0 && !in_c[static_cast<size_t>(ch)]) {
                                all_in = false;
                                break;
                            }
                        }
                        if (all_in) {
                            in_c[static_cast<size_t>(p)] = 1;
                            cone.push_back(p);
                            grew = true;
                        }
                    }
                }
            }
            if (cone.size() >= 3) register_window(cone);
        }

        // 1b) 2-hop and 3-hop backward BFS windows (allows multiple exits <= 6!)
        for (int max_sz : {6, 11}) {
            std::vector<int> bfs;
            std::queue<int> q;
            std::vector<uint8_t> vis(static_cast<size_t>(N), 0);
            q.push(root);
            vis[static_cast<size_t>(root)] = 1;
            while (!q.empty() && static_cast<int>(bfs.size()) < max_sz) {
                int u = q.front();
                q.pop();
                bfs.push_back(u);
                for (int p : {dag.pa[static_cast<size_t>(u)], dag.pb[static_cast<size_t>(u)]}) {
                    if (p >= dag.n_starts && !vis[static_cast<size_t>(p)]) {
                        vis[static_cast<size_t>(p)] = 1;
                        q.push(p);
                    }
                }
            }
            if (bfs.size() >= 3) register_window(bfs);
        }
    }

    // Type 2: Pair-output shared-ancestor windows (isolates 2-output shared sub-DAGs!)
    // Collect active nodes with rc <= 4 or targets
    std::vector<int> cand_outs;
    for (int u = dag.n_starts; u < N; ++u) {
        if (dag.reach_count[static_cast<size_t>(u)] > 0 &&
            (dag.is_target[static_cast<size_t>(u)] || dag.children[static_cast<size_t>(u)].size() >= 2)) {
            cand_outs.push_back(u);
        }
    }
    // Pair nodes that share a direct parent or grandparent
    std::unordered_map<int, std::vector<int>> by_parent;
    for (int u : cand_outs) {
        int a = dag.pa[static_cast<size_t>(u)];
        int b = dag.pb[static_cast<size_t>(u)];
        if (a >= dag.n_starts) by_parent[a].push_back(u);
        if (b >= dag.n_starts && b != a) by_parent[b].push_back(u);
    }
    for (const auto& [par, users] : by_parent) {
        if (users.size() < 2 || users.size() > 6) continue;
        std::vector<int> win = users;
        win.push_back(par);
        // Pull in immediate non-start parents of `par` and `users`
        size_t base_sz = win.size();
        for (size_t i = 0; i < base_sz && win.size() < 16; ++i) {
            int u = win[i];
            int a = dag.pa[static_cast<size_t>(u)];
            int b = dag.pb[static_cast<size_t>(u)];
            if (a >= dag.n_starts) win.push_back(a);
            if (b >= dag.n_starts) win.push_back(b);
        }
        register_window(win);
    }

    // Type 3: Sliding topological windows (captures internal constant/hub clusters like steps 0..34!)
    for (int len : {6, 10, 14, 18}) {
        int stride = std::max(2, len / 2);
        for (int s = dag.n_starts; s + len <= N; s += stride) {
            std::vector<int> slice;
            slice.reserve(static_cast<size_t>(len));
            for (int u = s; u < s + len; ++u) slice.push_back(u);
            register_window(slice);
        }
    }

    // Sort by highest compression leverage first (preferring compact output count!)
    std::sort(out.begin(), out.end(), [](const SubDagWindow& a, const SubDagWindow& b) {
        if (a.leverage != b.leverage) return a.leverage > b.leverage;
        if (a.out_nodes.size() != b.out_nodes.size()) return a.out_nodes.size() < b.out_nodes.size();
        return a.nodes.size() < b.nodes.size();
    });
    if (out.size() > max_windows) out.resize(max_windows);
    return out;
}

// Multi-output exact + admissible-pruned beam synthesizer for `U0` from `Base` (with `full_safe` free!)
// Returns true iff ALL values in `U0` are synthesized in <= `max_ops` new ops.
inline bool resynth_window_outputs(
    const std::vector<u64>& base_compact,
    const std::vector<u64>& full_safe,
    const std::unordered_set<u64>& full_safe_set,
    const std::vector<u64>& U0,
    u64 limit,
    int max_ops,
    int beam_width,
    std::vector<u64>& out_added) {
    out_added.clear();
    if (U0.empty()) return true;
    if (static_cast<int>(U0.size()) > max_ops) return false;

    // Fast Check 0: See how many outputs in U0 are already 1-op from full_safe!
    std::vector<u64> free_1op;
    std::vector<u64> rem_U;
    for (u64 y : U0) {
        if (full_safe_set.count(y)) continue;
        if (is_1op_from_set(y, full_safe, full_safe_set, limit)) free_1op.push_back(y);
        else rem_U.push_back(y);
    }
    if (rem_U.empty()) {
        if (static_cast<int>(free_1op.size()) <= max_ops) {
            out_added = std::move(free_1op);
            return true;
        }
        return false;
    }

    // Build Beam State starting after emitting any immediate 1-op outputs (which ALSO become available!)
    struct BState {
        std::vector<u64> S;              // compact active base (<= 48 vals) for fast D1/B1
        std::unordered_set<u64> S_set;   // full_safe_set U added
        std::vector<u64> added;
        std::vector<u64> U;              // remaining uncovered outputs
        double score = 0.0;
    };

    BState init;
    init.S = base_compact;
    init.S_set = full_safe_set;
    for (u64 y : free_1op) {
        if (init.S_set.insert(y).second) {
            init.added.push_back(y);
            if (init.S.size() < 48) init.S.push_back(y);
        }
    }
    init.U = rem_U;
    // Check if adding free_1op immediately unlocked another output in rem_U!
    {
        bool progress = true;
        while (progress && !init.U.empty()) {
            progress = false;
            std::vector<u64> still;
            for (u64 y : init.U) {
                if (is_1op_from_set(y, init.S, init.S_set, limit)) {
                    if (init.S_set.insert(y).second) {
                        init.added.push_back(y);
                        if (init.S.size() < 48) init.S.push_back(y);
                    }
                    progress = true;
                } else {
                    still.push_back(y);
                }
            }
            init.U = std::move(still);
        }
    }
    if (init.U.empty()) {
        if (static_cast<int>(init.added.size()) <= max_ops) {
            out_added = std::move(init.added);
            return true;
        }
        return false;
    }
    if (static_cast<int>(init.added.size() + init.U.size()) > max_ops) return false;

    // Fast exact single-output or multi-output 2-op check when budget is tight
    std::vector<BState> beam;
    beam.push_back(std::move(init));

    const int max_depth = std::min(max_ops, 16);
    for (int depth = 0; depth < max_depth; ++depth) {
        std::vector<BState> next_beam;
        next_beam.reserve(static_cast<size_t>(beam_width) * 5);

        for (const auto& st : beam) {
            if (static_cast<int>(st.added.size() + st.U.size()) > max_ops) continue;

            // Build D1(st.S) and B1(y, st.S) for each uncovered y in st.U
            std::unordered_set<u64> d1;
            build_d1_set(st.S, st.S_set, limit, d1);

            // Check for forced 1-op hit in d1
            u64 forced_y = 0;
            for (u64 y : st.U) {
                if (d1.count(y)) {
                    forced_y = y;
                    break;
                }
            }
            if (forced_y != 0) {
                BState ns = st;
                ns.S_set.insert(forced_y);
                if (ns.S.size() < 52) ns.S.push_back(forced_y);
                ns.added.push_back(forced_y);
                ns.U.erase(std::remove(ns.U.begin(), ns.U.end(), forced_y), ns.U.end());
                if (ns.U.empty()) {
                    if (static_cast<int>(ns.added.size()) <= max_ops) {
                        out_added = std::move(ns.added);
                        return true;
                    }
                    continue;
                }
                ns.score = static_cast<double>(ns.added.size()) + 1.5 * static_cast<double>(ns.U.size());
                next_beam.push_back(std::move(ns));
                continue;
            }

            // If remaining slack is 0 (added + U == max_ops), only 1-op hits could finish!
            if (static_cast<int>(st.added.size() + st.U.size()) >= max_ops) continue;

            // Compute B1(y, st.S) for every y in st.U and count multi-output hub collisions!
            std::vector<std::vector<u64>> b1s(st.U.size());
            std::unordered_map<u64, int> b1_hits;
            b1_hits.reserve(st.U.size() * st.S.size() * 4 + 32);
            for (size_t ui = 0; ui < st.U.size(); ++ui) {
                build_b1_vec(st.U[ui], st.S, limit, b1s[ui]);
                for (u64 h : b1s[ui]) ++b1_hits[h];
            }

            // Detect 2-op multi-output collision hubs: h_col with b1_hits[h_col] >= 2 and h_col not in d1
            // Check if any step-1 value x in B1(h_col, st.S) is in d1!
            std::unordered_set<u64> col_step1;
            if (st.U.size() >= 2 && static_cast<int>(st.added.size() + st.U.size() + 2) <= max_ops) {
                std::vector<u64> col_hubs;
                for (const auto& [h, cnt] : b1_hits) {
                    if (cnt >= 2 && !d1.count(h) && !st.S_set.count(h)) {
                        col_hubs.push_back(h);
                        if (col_hubs.size() >= 32) break;
                    }
                }
                std::vector<u64> b1_h;
                for (u64 hc : col_hubs) {
                    build_b1_vec(hc, st.S, limit, b1_h);
                    for (u64 x : b1_h) {
                        if (d1.count(x)) col_step1.insert(x);
                    }
                }
            }

            // Score all candidates h in d1
            std::vector<std::pair<double, u64>> scored;
            scored.reserve(d1.size());
            for (u64 h : d1) {
                double sc = 0.0;
                auto it = b1_hits.find(h);
                if (it != b1_hits.end()) {
                    sc += 1000.0 * static_cast<double>(it->second);
                    if (it->second >= 2) sc += 500.0;  // multi-output hub bonus!
                }
                if (col_step1.count(h)) sc += 450.0;
                // Reward exact divisors / quotients / near-matches to uncovered outputs
                for (u64 y : st.U) {
                    if (h >= 2 && y % h == 0) sc += 180.0;
                    if (h > y && h % y == 0) sc += 140.0;  // exact `/` bridge!
                    u64 diff = (y >= h) ? (y - h) : (h - y);
                    if (diff > 0 && diff <= 256) sc += 120.0 / (1.0 + std::log2(static_cast<double>(diff) + 1.0));
                }
                if (sc > 0.0) scored.push_back({sc, h});
            }

            // If no d1 element scored > 0, check 2-op bridge for the smallest uncovered y via FastSynth!
            if (scored.empty() && static_cast<int>(st.added.size() + st.U.size() + 2) <= max_ops) {
                u64 y0 = *std::min_element(st.U.begin(), st.U.end());
                double ly = std::log2(static_cast<double>(y0) + 1.0);
                for (u64 h : d1) {
                    double lh = std::log2(static_cast<double>(h) + 1.0);
                    double sc = 30.0 / (1.0 + std::abs(ly - lh));
                    scored.push_back({sc, h});
                }
            }

            if (scored.empty()) continue;
            const size_t branch = std::min<size_t>(scored.size(), 5);
            std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(branch),
                              scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

            for (size_t k = 0; k < branch; ++k) {
                u64 h = scored[k].second;
                BState ns = st;
                ns.S_set.insert(h);
                if (ns.S.size() < 52) ns.S.push_back(h);
                ns.added.push_back(h);

                // Immediately emit any outputs in ns.U that just became 1-op reachable via `h`!
                bool progress = true;
                while (progress && !ns.U.empty()) {
                    progress = false;
                    std::vector<u64> still;
                    for (u64 y : ns.U) {
                        if (is_1op_from_set(y, ns.S, ns.S_set, limit)) {
                            if (ns.S_set.insert(y).second) {
                                ns.added.push_back(y);
                                if (ns.S.size() < 52) ns.S.push_back(y);
                            }
                            progress = true;
                        } else {
                            still.push_back(y);
                        }
                    }
                    ns.U = std::move(still);
                }

                if (ns.U.empty()) {
                    if (static_cast<int>(ns.added.size()) <= max_ops) {
                        out_added = std::move(ns.added);
                        return true;
                    }
                    continue;
                }
                if (static_cast<int>(ns.added.size() + ns.U.size()) <= max_ops) {
                    ns.score = static_cast<double>(ns.added.size()) +
                               1.6 * static_cast<double>(ns.U.size()) -
                               0.0005 * scored[k].first;
                    next_beam.push_back(std::move(ns));
                }
            }
        }

        if (next_beam.empty()) break;
        std::sort(next_beam.begin(), next_beam.end(), [](const BState& a, const BState& b) {
            if (a.U.size() != b.U.size()) return a.U.size() < b.U.size();
            return a.score < b.score;
        });

        beam.clear();
        std::unordered_set<u64> seen_fp;
        for (auto& st : next_beam) {
            std::vector<u64> sv = st.added;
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

// Main Module 3 pass: sweeps connected 3..20-op internal sub-DAG windows and commits any strictly shorter replacement
inline void run_window_rewriter_pass(
    const PuzzleRecord& pz,
    VerifiedSolution& best_sol,
    WindowStats& stats,
    Clock::time_point deadline,
    u64 seed) {
    const u64 limit = pz.spec.value_limit;

    for (int sweep = 0; sweep < 5; ++sweep) {
        if (Clock::now() >= deadline) break;
        DagState dag;
        if (!dag.build(pz, best_sol.program)) break;

        auto windows = extract_windows(dag, 120);
        stats.windows_extracted += static_cast<int>(windows.size());
        bool sweep_improved = false;

        for (size_t wi = 0; wi < windows.size(); ++wi) {
            if (Clock::now() >= deadline) break;
            const auto& win = windows[wi];

            std::vector<uint8_t> in_w(static_cast<size_t>(dag.n_nodes), 0);
            for (int u : win.nodes) in_w[static_cast<size_t>(u)] = 1;

            // Compute Desc(W) via forward BFS so Safe(W) = G \ (W U Desc(W))
            std::vector<uint8_t> desc(static_cast<size_t>(dag.n_nodes), 0);
            std::queue<int> dq;
            for (int u : win.nodes) {
                desc[static_cast<size_t>(u)] = 1;
                dq.push(u);
            }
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

            std::vector<u64> full_safe;
            std::unordered_set<u64> full_safe_set;
            std::vector<u64> keep_outside_w;
            full_safe.reserve(static_cast<size_t>(dag.n_nodes));
            full_safe_set.reserve(static_cast<size_t>(dag.n_nodes) * 2);
            keep_outside_w.reserve(static_cast<size_t>(dag.n_nodes));

            for (int u = 0; u < dag.n_nodes; ++u) {
                if (dag.is_start[static_cast<size_t>(u)] || dag.reach_count[static_cast<size_t>(u)] > 0) {
                    u64 v = dag.vals[static_cast<size_t>(u)];
                    if (!desc[static_cast<size_t>(u)] && full_safe_set.insert(v).second) {
                        full_safe.push_back(v);
                    }
                    if (!in_w[static_cast<size_t>(u)]) {
                        keep_outside_w.push_back(v);
                    }
                }
            }

            // Collect unique boundary output values U0 not already in full_safe_set
            std::vector<u64> U0;
            std::unordered_set<u64> u_seen;
            for (int u : win.out_nodes) {
                u64 v = dag.vals[static_cast<size_t>(u)];
                if (!full_safe_set.count(v) && u_seen.insert(v).second) {
                    U0.push_back(v);
                }
            }

            // Build compact Base = In(W) + top useful nodes from full_safe (<= 34 total for ultra-fast D1!)
            std::vector<u64> base_compact;
            std::unordered_set<u64> bc_seen;
            for (int u : win.in_nodes) {
                u64 v = dag.vals[static_cast<size_t>(u)];
                if (full_safe_set.count(v) && bc_seen.insert(v).second) base_compact.push_back(v);
            }
            // Add small constants & divisors/near-matches from full_safe
            std::vector<std::pair<int, u64>> extra_safe;
            for (int u = 0; u < dag.n_nodes; ++u) {
                if (desc[static_cast<size_t>(u)]) continue;
                u64 v = dag.vals[static_cast<size_t>(u)];
                if (bc_seen.count(v)) continue;
                int prio = dag.reach_count[static_cast<size_t>(u)];
                if (v <= 64) prio += 30;
                else if (v <= 512) prio += 15;
                for (u64 y : U0) {
                    if (v >= 2 && y % v == 0) prio += 40;
                    if (v > y && v % y == 0) prio += 30;
                    u64 diff = (y >= v) ? (y - v) : (v - y);
                    if (diff > 0 && diff <= 256) prio += 35;
                }
                extra_safe.push_back({prio, v});
            }
            std::sort(extra_safe.begin(), extra_safe.end(), [](const auto& a, const auto& b) {
                return a.first > b.first;
            });
            for (auto [pr, v] : extra_safe) {
                (void)pr;
                if (base_compact.size() >= 34) break;
                if (bc_seen.insert(v).second) base_compact.push_back(v);
            }

            ++stats.windows_tried;
            int max_ops = static_cast<int>(win.nodes.size()) - 1;
            std::vector<u64> new_added;
            if (!resynth_window_outputs(base_compact, full_safe, full_safe_set, U0, limit,
                                        max_ops, 20, new_added)) {
                continue;
            }
            if (static_cast<int>(new_added.size()) >= static_cast<int>(win.nodes.size())) continue;

            std::vector<u64> cand = keep_outside_w;
            cand.insert(cand.end(), new_added.begin(), new_added.end());
            int before = best_sol.ops;
            VerifiedSolution vs = schedule_and_verify_values(
                pz, cand, best_sol.ops, best_sol.peak_live,
                seed ^ (static_cast<u64>(sweep) * 100003ULL + wi * 997ULL), true);
            if (vs.valid && (vs.ops < best_sol.ops ||
                             (vs.ops == best_sol.ops && vs.peak_live < best_sol.peak_live))) {
                best_sol = std::move(vs);
                int saved = before - best_sol.ops;
                if (saved > 0) {
                    ++stats.wins;
                    stats.ops_saved += saved;
                }
                sweep_improved = true;
                break;  // Rebuild DAG and windows immediately after accepting improvement!
            }
        }

        if (!sweep_improved) break;
    }
}

}  // namespace struct_lns
