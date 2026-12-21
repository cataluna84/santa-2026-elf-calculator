#pragma once

#include "dag.hpp"
#include "liveness.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mps {

struct DagFeatures {
    std::vector<int> height;      // longest path from start to u
    std::vector<int> depth;       // longest path from u to a sink
    std::vector<int> ershov;      // Sethi-Ullman / Ershov register estimate (bottom-up)
    std::vector<int> anc_count;   // number of computed ancestors of u
    std::vector<int> desc_count;  // number of descendants of u
    std::vector<int> priv_cone;   // exclusive private-cone size of u (nodes reaching only u's cone)
    std::vector<uint64_t> zobrist;
    std::vector<std::vector<uint64_t>> anc_bits;  // bitset of computed ancestors per node
    int n_words = 0;
};

inline DagFeatures compute_dag_features(const ValueDag& dag, uint64_t seed) {
    DagFeatures f;
    const int V = dag.num_nodes;
    const int S = dag.num_starts;
    const int N = dag.num_ops;

    f.height.assign(static_cast<size_t>(V), 0);
    f.depth.assign(static_cast<size_t>(V), 0);
    f.ershov.assign(static_cast<size_t>(V), 1);
    f.anc_count.assign(static_cast<size_t>(V), 0);
    f.desc_count.assign(static_cast<size_t>(V), 0);
    f.priv_cone.assign(static_cast<size_t>(V), 1);
    f.zobrist.resize(static_cast<size_t>(V));

    Rng rng(seed ^ 0x517cc1b727220a95ULL);
    for (int v = 0; v < V; ++v) f.zobrist[static_cast<size_t>(v)] = rng.next_u64();

    // Compute a canonical topological order of computed nodes via Kahn's algorithm.
    std::vector<int> indeg(static_cast<size_t>(V), 0);
    for (int u = S; u < V; ++u) {
        for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
            int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
            if (p >= S) ++indeg[static_cast<size_t>(u)];
        }
    }
    std::vector<int> topo;
    topo.reserve(static_cast<size_t>(N));
    for (int u = S; u < V; ++u) {
        if (indeg[static_cast<size_t>(u)] == 0) topo.push_back(u);
    }
    for (size_t idx = 0; idx < topo.size(); ++idx) {
        int u = topo[idx];
        for (int c : dag.children[static_cast<size_t>(u)]) {
            if (--indeg[static_cast<size_t>(c)] == 0) topo.push_back(c);
        }
    }

    // Ancestor bitsets & Ershov numbers (forward pass)
    f.n_words = (N + 63) / 64;
    f.anc_bits.assign(static_cast<size_t>(V), std::vector<uint64_t>(static_cast<size_t>(f.n_words), 0));
    for (int u : topo) {
        int h = 0;
        int np = dag.num_uparents[static_cast<size_t>(u)];
        int e0 = 0, e1 = 0;
        auto& bits_u = f.anc_bits[static_cast<size_t>(u)];
        int bit_u = u - S;
        bits_u[static_cast<size_t>(bit_u >> 6)] |= (1ULL << (bit_u & 63));
        for (int k = 0; k < np; ++k) {
            int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
            h = std::max(h, f.height[static_cast<size_t>(p)] + 1);
            if (k == 0) e0 = f.ershov[static_cast<size_t>(p)];
            else e1 = f.ershov[static_cast<size_t>(p)];
            const auto& bp = f.anc_bits[static_cast<size_t>(p)];
            for (int w = 0; w < f.n_words; ++w) bits_u[static_cast<size_t>(w)] |= bp[static_cast<size_t>(w)];
        }
        f.height[static_cast<size_t>(u)] = h;
        if (np == 0) f.ershov[static_cast<size_t>(u)] = 1;
        else if (np == 1) f.ershov[static_cast<size_t>(u)] = std::max(1, e0);
        else f.ershov[static_cast<size_t>(u)] = (e0 == e1) ? (e0 + 1) : std::max(e0, e1);

        int cnt = 0;
        for (int w = 0; w < f.n_words; ++w) cnt += std::popcount(bits_u[static_cast<size_t>(w)]);
        f.anc_count[static_cast<size_t>(u)] = cnt;
    }

    // Descendant bitsets & depth (reverse pass)
    std::vector<std::vector<uint64_t>> desc_bits(
        static_cast<size_t>(V), std::vector<uint64_t>(static_cast<size_t>(f.n_words), 0));
    for (int idx = static_cast<int>(topo.size()) - 1; idx >= 0; --idx) {
        int u = topo[static_cast<size_t>(idx)];
        int d = 0;
        auto& du = desc_bits[static_cast<size_t>(u)];
        int bit_u = u - S;
        du[static_cast<size_t>(bit_u >> 6)] |= (1ULL << (bit_u & 63));
        for (int c : dag.children[static_cast<size_t>(u)]) {
            d = std::max(d, f.depth[static_cast<size_t>(c)] + 1);
            const auto& dc = desc_bits[static_cast<size_t>(c)];
            for (int w = 0; w < f.n_words; ++w) du[static_cast<size_t>(w)] |= dc[static_cast<size_t>(w)];
        }
        f.depth[static_cast<size_t>(u)] = d;
        int cnt = 0;
        for (int w = 0; w < f.n_words; ++w) cnt += std::popcount(du[static_cast<size_t>(w)]);
        f.desc_count[static_cast<size_t>(u)] = cnt;
    }

    // Private cone size for each node u: count ancestors whose only consumers stay inside anc(u)
    // Approximate quickly via single-consumer chain accumulation (exact for tree-like cones).
    for (int u : topo) {
        int pc = 1;
        for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
            int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
            if (p >= S && dag.children[static_cast<size_t>(p)].size() == 1) {
                pc += f.priv_cone[static_cast<size_t>(p)];
            }
        }
        f.priv_cone[static_cast<size_t>(u)] = pc;
    }

    return f;
}

// ============================================================================
// Strategy 1: Sethi-Ullman / Ershov-Number Post-Order DFS Scheduling
// ============================================================================
inline std::vector<int> schedule_sethi_ullman_dfs(
    const ValueDag& dag,
    const DagFeatures& feat,
    int root_order_mode,
    bool largest_branch_first,
    Rng& rng) {
    const int V = dag.num_nodes;
    const int S = dag.num_starts;
    const int N = dag.num_ops;

    // Collect sink / target roots (all sinks plus any non-sink targets, though sinks cover all).
    std::vector<int> roots;
    for (int u = S; u < V; ++u) {
        if (dag.children[static_cast<size_t>(u)].empty()) roots.push_back(u);
    }

    // Order roots according to mode
    if (root_order_mode == 0) {
        std::sort(roots.begin(), roots.end(), [&](int a, int b) {
            return feat.ershov[static_cast<size_t>(a)] > feat.ershov[static_cast<size_t>(b)];
        });
    } else if (root_order_mode == 1) {
        std::sort(roots.begin(), roots.end(), [&](int a, int b) {
            return feat.anc_count[static_cast<size_t>(a)] < feat.anc_count[static_cast<size_t>(b)];
        });
    } else if (root_order_mode == 2) {
        std::sort(roots.begin(), roots.end(), [&](int a, int b) {
            return feat.anc_count[static_cast<size_t>(a)] > feat.anc_count[static_cast<size_t>(b)];
        });
    } else if (root_order_mode == 3 && !roots.empty()) {
        // Shared-hub TSP greedy ordering of sinks!
        // Start from a random sink, then repeatedly pick the unvisited sink maximizing
        // (overlap with already-scheduled ancestors - new unscheduled ancestors).
        std::vector<uint8_t> used(roots.size(), 0);
        std::vector<uint64_t> done_bits(static_cast<size_t>(feat.n_words), 0);
        std::vector<int> ordered;
        ordered.reserve(roots.size());

        int cur = rng.next_int(static_cast<int>(roots.size()));
        used[static_cast<size_t>(cur)] = 1;
        ordered.push_back(roots[static_cast<size_t>(cur)]);
        for (int w = 0; w < feat.n_words; ++w) {
            done_bits[static_cast<size_t>(w)] |= feat.anc_bits[static_cast<size_t>(roots[static_cast<size_t>(cur)])][static_cast<size_t>(w)];
        }

        for (size_t step = 1; step < roots.size(); ++step) {
            int best_idx = -1;
            double best_sc = -1e18;
            for (size_t i = 0; i < roots.size(); ++i) {
                if (used[i]) continue;
                int r = roots[i];
                const auto& rb = feat.anc_bits[static_cast<size_t>(r)];
                int shared = 0;
                int extra = 0;
                for (int w = 0; w < feat.n_words; ++w) {
                    shared += std::popcount(rb[static_cast<size_t>(w)] & done_bits[static_cast<size_t>(w)]);
                    extra += std::popcount(rb[static_cast<size_t>(w)] & ~done_bits[static_cast<size_t>(w)]);
                }
                // Strongly prefer roots that need very few extra ancestors and reuse many done ancestors
                double sc = 2.0 * shared - 3.0 * extra + rng.next_f64() * 0.5;
                if (sc > best_sc) {
                    best_sc = sc;
                    best_idx = static_cast<int>(i);
                }
            }
            used[static_cast<size_t>(best_idx)] = 1;
            int r = roots[static_cast<size_t>(best_idx)];
            ordered.push_back(r);
            for (int w = 0; w < feat.n_words; ++w) {
                done_bits[static_cast<size_t>(w)] |= feat.anc_bits[static_cast<size_t>(r)][static_cast<size_t>(w)];
            }
        }
        roots = std::move(ordered);
    } else {
        for (int i = static_cast<int>(roots.size()) - 1; i > 0; --i) {
            std::swap(roots[static_cast<size_t>(i)], roots[static_cast<size_t>(rng.next_int(i + 1))]);
        }
    }

    std::vector<uint8_t> visited(static_cast<size_t>(V), 0);
    for (int k = 0; k < S; ++k) visited[static_cast<size_t>(k)] = 1;
    std::vector<int> ord;
    ord.reserve(static_cast<size_t>(N));

    auto dfs = [&](auto& self, int u) -> void {
        if (visited[static_cast<size_t>(u)]) return;
        visited[static_cast<size_t>(u)] = 1;
        int np = dag.num_uparents[static_cast<size_t>(u)];
        if (np == 1) {
            self(self, dag.uparents[static_cast<size_t>(u)][0]);
        } else if (np == 2) {
            int a = dag.uparents[static_cast<size_t>(u)][0];
            int b = dag.uparents[static_cast<size_t>(u)][1];
            int ea = feat.ershov[static_cast<size_t>(a)] * 100 + feat.priv_cone[static_cast<size_t>(a)];
            int eb = feat.ershov[static_cast<size_t>(b)] * 100 + feat.priv_cone[static_cast<size_t>(b)];
            bool a_first = largest_branch_first ? (ea >= eb) : (ea <= eb);
            if (ea == eb && (rng.next_u64() & 1ULL)) a_first = !a_first;
            if (a_first) {
                self(self, a);
                self(self, b);
            } else {
                self(self, b);
                self(self, a);
            }
        }
        ord.push_back(u);
    };

    for (int r : roots) dfs(dfs, r);
    // Safety: emit any unvisited node (should not happen in pruned DAG)
    for (int u = S; u < V; ++u) dfs(dfs, u);
    return ord;
}

// ============================================================================
// Strategy 2: Forward Min-Live-Delta Randomized Priority-List Scheduler
// ============================================================================
struct ForwardWeights {
    double w_delta = -12.0;      // prefer negative live delta (freeing parents)
    double w_dying = 6.0;        // prefer killing parents immediately
    double w_rem_min = -2.5;     // prefer reducing a parent's remaining consumers toward 0
    double w_leaf = 4.0;         // prefer leaf targets (free themselves immediately)
    double w_outdeg = -1.2;      // avoid opening high-fanout hubs prematurely
    double w_recency = 1.5;      // prefer consuming recently created values (close local cones!)
    double w_ershov = 0.0;       // +/- Ershov priority
    double w_depth = 0.0;        // +/- critical-path depth
    double w_priv = 0.5;         // prefer closing larger private cones
    double w_noise = 0.8;        // stochastic noise
};

inline std::vector<int> schedule_forward_priority(
    const ValueDag& dag,
    const DagFeatures& feat,
    const ForwardWeights& w,
    Rng& rng) {
    const int V = dag.num_nodes;
    const int S = dag.num_starts;
    const int N = dag.num_ops;

    std::vector<int> rem_in(static_cast<size_t>(V), 0);
    std::vector<int> rem_out(static_cast<size_t>(V), 0);
    std::vector<int> created_at(static_cast<size_t>(V), -1);
    for (int v = 0; v < V; ++v) rem_out[static_cast<size_t>(v)] = static_cast<int>(dag.children[static_cast<size_t>(v)].size());
    for (int u = S; u < V; ++u) {
        for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
            int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
            if (p >= S) ++rem_in[static_cast<size_t>(u)];
        }
    }

    std::vector<int> ready;
    ready.reserve(static_cast<size_t>(N));
    for (int u = S; u < V; ++u) {
        if (rem_in[static_cast<size_t>(u)] == 0) ready.push_back(u);
    }

    std::vector<int> ord;
    ord.reserve(static_cast<size_t>(N));

    for (int t = 0; t < N; ++t) {
        int best_idx = 0;
        double best_sc = -1e18;
        for (size_t idx = 0; idx < ready.size(); ++idx) {
            const int u = ready[idx];
            const int np = dag.num_uparents[static_cast<size_t>(u)];
            int dying_cnt = 0;
            int min_rem = 1000;
            int max_rec = -1;
            for (int k = 0; k < np; ++k) {
                int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
                int ro = rem_out[static_cast<size_t>(p)];
                if (ro == 1) ++dying_cnt;
                if (ro < min_rem) min_rem = ro;
                if (created_at[static_cast<size_t>(p)] > max_rec) max_rec = created_at[static_cast<size_t>(p)];
            }
            if (np == 0) min_rem = 0;
            const int is_leaf = dag.children[static_cast<size_t>(u)].empty() ? 1 : 0;
            const int delta = (is_leaf ? 0 : 1) - dying_cnt;  // exact net change in live count after step t
            const double rec_norm = (max_rec >= 0 && t > 0) ? (static_cast<double>(max_rec) / static_cast<double>(t)) : 0.0;

            double sc = w.w_delta * static_cast<double>(delta) +
                        w.w_dying * static_cast<double>(dying_cnt) +
                        w.w_rem_min * static_cast<double>(min_rem) +
                        w.w_leaf * static_cast<double>(is_leaf) +
                        w.w_outdeg * static_cast<double>(rem_out[static_cast<size_t>(u)]) +
                        w.w_recency * rec_norm +
                        w.w_ershov * static_cast<double>(feat.ershov[static_cast<size_t>(u)]) +
                        w.w_depth * static_cast<double>(feat.depth[static_cast<size_t>(u)]) +
                        w.w_priv * static_cast<double>(feat.priv_cone[static_cast<size_t>(u)]) +
                        w.w_noise * rng.next_f64();

            if (sc > best_sc) {
                best_sc = sc;
                best_idx = static_cast<int>(idx);
            }
        }

        const int u = ready[static_cast<size_t>(best_idx)];
        ready[static_cast<size_t>(best_idx)] = ready.back();
        ready.pop_back();

        ord.push_back(u);
        created_at[static_cast<size_t>(u)] = t;

        for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
            int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
            --rem_out[static_cast<size_t>(p)];
        }
        for (int c : dag.children[static_cast<size_t>(u)]) {
            if (--rem_in[static_cast<size_t>(c)] == 0) ready.push_back(c);
        }
    }
    return ord;
}

// ============================================================================
// Strategy 3: Reverse-Topological (Sink-to-Source) Min-Cutwidth Priority Scheduler
// ============================================================================
struct ReverseWeights {
    double w_cut_delta = -14.0;   // minimize (new_parents_entering_cut - u_leaving_cut)
    double w_in_cut = 8.0;        // prioritize nodes currently active in reverse cut
    double w_shared_par = 5.0;    // prioritize nodes whose parents are ALREADY in reverse cut!
    double w_anc = -0.05;         // +/- ancestor cone size
    double w_height = 0.2;        // +/- height
    double w_noise = 0.8;
};

inline std::vector<int> schedule_reverse_priority(
    const ValueDag& dag,
    const DagFeatures& feat,
    const ReverseWeights& w,
    Rng& rng) {
    const int V = dag.num_nodes;
    const int S = dag.num_starts;
    const int N = dag.num_ops;

    std::vector<int> rem_children(static_cast<size_t>(V), 0);
    std::vector<uint8_t> in_cut(static_cast<size_t>(V), 0);

    std::vector<int> ready;
    ready.reserve(static_cast<size_t>(N));
    for (int u = S; u < V; ++u) {
        rem_children[static_cast<size_t>(u)] = static_cast<int>(dag.children[static_cast<size_t>(u)].size());
        if (rem_children[static_cast<size_t>(u)] == 0) ready.push_back(u);
    }

    std::vector<int> rev_ord;
    rev_ord.reserve(static_cast<size_t>(N));

    for (int step = 0; step < N; ++step) {
        int best_idx = 0;
        double best_sc = -1e18;
        for (size_t idx = 0; idx < ready.size(); ++idx) {
            const int u = ready[idx];
            const int u_in = in_cut[static_cast<size_t>(u)] ? 1 : 0;
            int new_par = 0;
            int already_par = 0;
            for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
                int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
                if (in_cut[static_cast<size_t>(p)]) ++already_par;
                else ++new_par;
            }
            const int cut_delta = new_par - u_in;
            double sc = w.w_cut_delta * static_cast<double>(cut_delta) +
                        w.w_in_cut * static_cast<double>(u_in) +
                        w.w_shared_par * static_cast<double>(already_par) +
                        w.w_anc * static_cast<double>(feat.anc_count[static_cast<size_t>(u)]) +
                        w.w_height * static_cast<double>(feat.height[static_cast<size_t>(u)]) +
                        w.w_noise * rng.next_f64();
            if (sc > best_sc) {
                best_sc = sc;
                best_idx = static_cast<int>(idx);
            }
        }

        const int u = ready[static_cast<size_t>(best_idx)];
        ready[static_cast<size_t>(best_idx)] = ready.back();
        ready.pop_back();

        rev_ord.push_back(u);
        in_cut[static_cast<size_t>(u)] = 0;

        for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
            int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
            in_cut[static_cast<size_t>(p)] = 1;
            if (p >= S) {
                if (--rem_children[static_cast<size_t>(p)] == 0) ready.push_back(p);
            }
        }
    }

    std::reverse(rev_ord.begin(), rev_ord.end());
    return rev_ord;
}

// ============================================================================
// Strategy 4: Forward Zobrist-Deduplicated Multi-Width Beam Search
// ============================================================================
inline std::vector<int> schedule_forward_beam(
    const ValueDag& dag,
    const DagFeatures& feat,
    int beam_width,
    int max_expand_per_state,
    Rng& rng) {
    const int V = dag.num_nodes;
    const int S = dag.num_starts;
    const int N = dag.num_ops;
    if (N == 0) return {};

    struct BeamState {
        std::vector<int> ord;
        std::vector<uint8_t> rem_in;
        std::vector<uint16_t> rem_out;
        std::vector<int> ready;
        int cur_live = 0;   // number of values currently alive after ord.back()
        int peak = 0;
        int steps_at_peak = 0;
        int64_t sum_live = 0;
        uint64_t zhash = 0;
    };

    BeamState init;
    init.ord.reserve(static_cast<size_t>(N));
    init.rem_in.assign(static_cast<size_t>(V), 0);
    init.rem_out.assign(static_cast<size_t>(V), 0);
    for (int v = 0; v < V; ++v) {
        init.rem_out[static_cast<size_t>(v)] = static_cast<uint16_t>(dag.children[static_cast<size_t>(v)].size());
    }
    for (int k = 0; k < S; ++k) {
        if (init.rem_out[static_cast<size_t>(k)] > 0) ++init.cur_live;
    }
    for (int u = S; u < V; ++u) {
        for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
            int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
            if (p >= S) ++init.rem_in[static_cast<size_t>(u)];
        }
        if (init.rem_in[static_cast<size_t>(u)] == 0) init.ready.push_back(u);
    }

    std::vector<BeamState> beam;
    beam.push_back(std::move(init));

    struct Cand {
        int parent_idx;
        int ready_pos;
        int u;
        int new_peak;
        int new_at_peak;
        int new_live;
        int64_t new_sum;
        uint64_t zhash;
        double rank_key;
    };

    std::vector<Cand> cands;
    std::vector<std::pair<double, int>> local_order;
    std::unordered_map<uint64_t, size_t> seen_hash;

    for (int t = 0; t < N; ++t) {
        cands.clear();
        seen_hash.clear();
        seen_hash.reserve(static_cast<size_t>(beam.size() * static_cast<size_t>(max_expand_per_state) * 2 + 16));

        for (int b_idx = 0; b_idx < static_cast<int>(beam.size()); ++b_idx) {
            const auto& st = beam[static_cast<size_t>(b_idx)];
            local_order.clear();
            for (int rpos = 0; rpos < static_cast<int>(st.ready.size()); ++rpos) {
                int u = st.ready[static_cast<size_t>(rpos)];
                int dying = 0;
                int min_ro = 1000;
                for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
                    int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
                    int ro = st.rem_out[static_cast<size_t>(p)];
                    if (ro == 1) ++dying;
                    if (ro < min_ro) min_ro = ro;
                }
                int is_leaf = (st.rem_out[static_cast<size_t>(u)] == 0) ? 1 : 0;
                int delta = (is_leaf ? 0 : 1) - dying;
                double heur = -10.0 * delta - 1.5 * min_ro - 0.5 * st.rem_out[static_cast<size_t>(u)] + 0.3 * rng.next_f64();
                local_order.push_back({heur, rpos});
            }
            const int lim = std::min(static_cast<int>(local_order.size()), max_expand_per_state);
            if (lim < static_cast<int>(local_order.size())) {
                std::nth_element(local_order.begin(), local_order.begin() + lim, local_order.end(),
                                 [](const auto& x, const auto& y) { return x.first > y.first; });
            }

            for (int e = 0; e < lim; ++e) {
                int rpos = local_order[static_cast<size_t>(e)].second;
                int u = st.ready[static_cast<size_t>(rpos)];
                int dying = 0;
                for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
                    int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
                    if (st.rem_out[static_cast<size_t>(p)] == 1) ++dying;
                }
                const int sp = st.cur_live - dying;
                const int sl = sp + (dying > 1 ? dying : 1);
                const int is_leaf = (st.rem_out[static_cast<size_t>(u)] == 0) ? 1 : 0;
                const int nlive = sp + (is_leaf ? 0 : 1);
                const int npk = std::max(st.peak, sl);
                const int nat = (npk > st.peak) ? 1 : (st.steps_at_peak + (sl == npk ? 1 : 0));
                const int64_t nsum = st.sum_live + sl;
                const uint64_t zh = st.zhash ^ feat.zobrist[static_cast<size_t>(u)];

                double rkey = 100000.0 * npk + 250.0 * nat + 18.0 * nlive + 0.05 * static_cast<double>(nsum) +
                              0.2 * rng.next_f64();

                auto it = seen_hash.find(zh);
                if (it != seen_hash.end()) {
                    if (rkey < cands[it->second].rank_key) {
                        cands[it->second] = Cand{b_idx, rpos, u, npk, nat, nlive, nsum, zh, rkey};
                    }
                } else {
                    seen_hash[zh] = cands.size();
                    cands.push_back(Cand{b_idx, rpos, u, npk, nat, nlive, nsum, zh, rkey});
                }
            }
        }

        const int keep = std::min(static_cast<int>(cands.size()), beam_width);
        if (keep < static_cast<int>(cands.size())) {
            std::nth_element(cands.begin(), cands.begin() + keep, cands.end(),
                             [](const Cand& a, const Cand& b) { return a.rank_key < b.rank_key; });
            cands.resize(static_cast<size_t>(keep));
        }

        std::vector<BeamState> next_beam;
        next_beam.reserve(static_cast<size_t>(keep));
        for (const auto& c : cands) {
            BeamState ns = beam[static_cast<size_t>(c.parent_idx)];
            ns.ord.push_back(c.u);
            ns.ready[static_cast<size_t>(c.ready_pos)] = ns.ready.back();
            ns.ready.pop_back();
            for (int k = 0; k < dag.num_uparents[static_cast<size_t>(c.u)]; ++k) {
                int p = dag.uparents[static_cast<size_t>(c.u)][static_cast<size_t>(k)];
                --ns.rem_out[static_cast<size_t>(p)];
            }
            for (int ch : dag.children[static_cast<size_t>(c.u)]) {
                if (--ns.rem_in[static_cast<size_t>(ch)] == 0) ns.ready.push_back(ch);
            }
            ns.cur_live = c.new_live;
            ns.peak = c.new_peak;
            ns.steps_at_peak = c.new_at_peak;
            ns.sum_live = c.new_sum;
            ns.zhash = c.zhash;
            next_beam.push_back(std::move(ns));
        }
        beam = std::move(next_beam);
    }

    int best_b = 0;
    Score best_s;
    for (int i = 0; i < static_cast<int>(beam.size()); ++i) {
        Score s{beam[static_cast<size_t>(i)].peak, beam[static_cast<size_t>(i)].steps_at_peak,
                beam[static_cast<size_t>(i)].sum_live};
        if (i == 0 || s < best_s) {
            best_s = s;
            best_b = i;
        }
    }
    return beam[static_cast<size_t>(best_b)].ord;
}

// ============================================================================
// Strategy 5: Reverse Zobrist-Deduplicated Multi-Width Beam Search
// ============================================================================
inline std::vector<int> schedule_reverse_beam(
    const ValueDag& dag,
    const DagFeatures& feat,
    int beam_width,
    int max_expand_per_state,
    Rng& rng) {
    const int V = dag.num_nodes;
    const int S = dag.num_starts;
    const int N = dag.num_ops;
    if (N == 0) return {};

    struct RevState {
        std::vector<int> rev_ord;
        std::vector<uint16_t> rem_ch;
        std::vector<uint8_t> in_cut;
        std::vector<int> ready;
        int cur_cut = 0;
        int max_cut = 0;
        int steps_at_max = 0;
        int64_t sum_cut = 0;
        uint64_t zhash = 0;
    };

    RevState init;
    init.rev_ord.reserve(static_cast<size_t>(N));
    init.rem_ch.assign(static_cast<size_t>(V), 0);
    init.in_cut.assign(static_cast<size_t>(V), 0);
    for (int u = S; u < V; ++u) {
        init.rem_ch[static_cast<size_t>(u)] = static_cast<uint16_t>(dag.children[static_cast<size_t>(u)].size());
        if (init.rem_ch[static_cast<size_t>(u)] == 0) init.ready.push_back(u);
    }

    std::vector<RevState> beam;
    beam.push_back(std::move(init));

    struct Cand {
        int parent_idx;
        int ready_pos;
        int u;
        int new_cut;
        int new_max;
        int new_at;
        int64_t new_sum;
        uint64_t zhash;
        double rank_key;
    };
    std::vector<Cand> cands;
    std::vector<std::pair<double, int>> local_order;
    std::unordered_map<uint64_t, size_t> seen_hash;

    for (int step = 0; step < N; ++step) {
        cands.clear();
        seen_hash.clear();
        seen_hash.reserve(static_cast<size_t>(beam.size() * static_cast<size_t>(max_expand_per_state) * 2 + 16));

        for (int b_idx = 0; b_idx < static_cast<int>(beam.size()); ++b_idx) {
            const auto& st = beam[static_cast<size_t>(b_idx)];
            local_order.clear();
            for (int rpos = 0; rpos < static_cast<int>(st.ready.size()); ++rpos) {
                int u = st.ready[static_cast<size_t>(rpos)];
                int u_in = st.in_cut[static_cast<size_t>(u)] ? 1 : 0;
                int new_p = 0, old_p = 0;
                for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
                    int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
                    if (st.in_cut[static_cast<size_t>(p)]) ++old_p;
                    else ++new_p;
                }
                double heur = -12.0 * (new_p - u_in) + 4.0 * old_p + 0.3 * rng.next_f64();
                local_order.push_back({heur, rpos});
            }
            const int lim = std::min(static_cast<int>(local_order.size()), max_expand_per_state);
            if (lim < static_cast<int>(local_order.size())) {
                std::nth_element(local_order.begin(), local_order.begin() + lim, local_order.end(),
                                 [](const auto& x, const auto& y) { return x.first > y.first; });
            }
            for (int e = 0; e < lim; ++e) {
                int rpos = local_order[static_cast<size_t>(e)].second;
                int u = st.ready[static_cast<size_t>(rpos)];
                int u_in = st.in_cut[static_cast<size_t>(u)] ? 1 : 0;
                int new_p = 0;
                for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
                    int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
                    if (!st.in_cut[static_cast<size_t>(p)]) ++new_p;
                }
                // Exact forward step_live at u when u is placed here:
                // Values spanning across u = st.cur_cut - u_in.
                // Parents dying at u in forward order = new_p! (Since their FIRST reverse encounter is their LAST forward use!)
                const int sp = st.cur_cut - u_in;
                const int sl = sp + (new_p > 1 ? new_p : 1);
                const int ncut = sp + new_p;
                const int nmax = std::max(st.max_cut, sl);
                const int nat = (nmax > st.max_cut) ? 1 : (st.steps_at_max + (sl == nmax ? 1 : 0));
                const int64_t nsum = st.sum_cut + sl;
                const uint64_t zh = st.zhash ^ feat.zobrist[static_cast<size_t>(u)];
                double rkey = 100000.0 * nmax + 250.0 * nat + 18.0 * ncut + 0.05 * static_cast<double>(nsum) +
                              0.2 * rng.next_f64();

                auto it = seen_hash.find(zh);
                if (it != seen_hash.end()) {
                    if (rkey < cands[it->second].rank_key) {
                        cands[it->second] = Cand{b_idx, rpos, u, ncut, nmax, nat, nsum, zh, rkey};
                    }
                } else {
                    seen_hash[zh] = cands.size();
                    cands.push_back(Cand{b_idx, rpos, u, ncut, nmax, nat, nsum, zh, rkey});
                }
            }
        }

        const int keep = std::min(static_cast<int>(cands.size()), beam_width);
        if (keep < static_cast<int>(cands.size())) {
            std::nth_element(cands.begin(), cands.begin() + keep, cands.end(),
                             [](const Cand& a, const Cand& b) { return a.rank_key < b.rank_key; });
            cands.resize(static_cast<size_t>(keep));
        }

        std::vector<RevState> next_beam;
        next_beam.reserve(static_cast<size_t>(keep));
        for (const auto& c : cands) {
            RevState ns = beam[static_cast<size_t>(c.parent_idx)];
            ns.rev_ord.push_back(c.u);
            ns.ready[static_cast<size_t>(c.ready_pos)] = ns.ready.back();
            ns.ready.pop_back();
            ns.in_cut[static_cast<size_t>(c.u)] = 0;
            for (int k = 0; k < dag.num_uparents[static_cast<size_t>(c.u)]; ++k) {
                int p = dag.uparents[static_cast<size_t>(c.u)][static_cast<size_t>(k)];
                ns.in_cut[static_cast<size_t>(p)] = 1;
                if (p >= S && --ns.rem_ch[static_cast<size_t>(p)] == 0) ns.ready.push_back(p);
            }
            ns.cur_cut = c.new_cut;
            ns.max_cut = c.new_max;
            ns.steps_at_max = c.new_at;
            ns.sum_cut = c.new_sum;
            ns.zhash = c.zhash;
            next_beam.push_back(std::move(ns));
        }
        beam = std::move(next_beam);
    }

    int best_b = 0;
    Score best_s;
    for (int i = 0; i < static_cast<int>(beam.size()); ++i) {
        Score s{beam[static_cast<size_t>(i)].max_cut, beam[static_cast<size_t>(i)].steps_at_max,
                beam[static_cast<size_t>(i)].sum_cut};
        if (i == 0 || s < best_s) {
            best_s = s;
            best_b = i;
        }
    }
    auto res = std::move(beam[static_cast<size_t>(best_b)].rev_ord);
    std::reverse(res.begin(), res.end());
    return res;
}

struct PortfolioEntry {
    std::vector<int> ord;
    Score score;
    int strategy_id = 0;  // 0=init, 1=sethi_dfs, 2=fwd_prio, 3=rev_prio, 4=fwd_beam, 5=rev_beam
};

// Run Stage A portfolio (1,000+ diverse starts + forward/reverse beam searches) and return top K unique schedules.
inline std::vector<PortfolioEntry> run_stage_a_portfolio(
    const ValueDag& dag,
    const std::vector<int>& init_ord,
    uint64_t seed,
    int num_fwd_prio = 520,
    int num_rev_prio = 520,
    int num_dfs = 80,
    int top_k = 16) {
    DagFeatures feat = compute_dag_features(dag, seed);
    Rng rng(seed ^ 0xa0761d6478bd642fULL);

    std::vector<PortfolioEntry> pool;
    pool.reserve(static_cast<size_t>(top_k * 4));

    auto consider = [&](std::vector<int>&& ord, int strat) {
        ScheduleState st;
        st.ord = std::move(ord);
        st.evaluate(dag);
        // Check duplicate order signature
        if (static_cast<int>(pool.size()) < top_k) {
            pool.push_back(PortfolioEntry{std::move(st.ord), st.score, strat});
            std::sort(pool.begin(), pool.end(), [](const auto& a, const auto& b) { return a.score < b.score; });
            return;
        }
        if (st.score < pool.back().score) {
            for (const auto& e : pool) {
                if (e.score == st.score && e.ord == st.ord) return;
            }
            pool.back() = PortfolioEntry{std::move(st.ord), st.score, strat};
            std::sort(pool.begin(), pool.end(), [](const auto& a, const auto& b) { return a.score < b.score; });
        }
    };

    // 0. Always include original init_ord
    consider(std::vector<int>(init_ord), 0);

    // 1. Sethi-Ullman / Ershov DFS + Shared-Hub TSP target ordering
    for (int i = 0; i < num_dfs; ++i) {
        int mode = (i < 6) ? (i % 3) : (i < num_dfs - 16 ? 3 : 4);
        bool lbf = (i & 1) == 0;
        consider(schedule_sethi_ullman_dfs(dag, feat, mode, lbf, rng), 1);
    }

    // 2. Forward Min-Live-Delta Randomized Priority Portfolio
    for (int i = 0; i < num_fwd_prio; ++i) {
        ForwardWeights w;
        if (i == 0) {
            w.w_noise = 0.0;
        } else {
            w.w_delta = -(8.0 + 14.0 * rng.next_f64());
            w.w_dying = 2.0 + 10.0 * rng.next_f64();
            w.w_rem_min = -(0.5 + 4.5 * rng.next_f64());
            w.w_leaf = 1.0 + 8.0 * rng.next_f64();
            w.w_outdeg = -(0.2 + 3.0 * rng.next_f64());
            w.w_recency = -1.0 + 6.0 * rng.next_f64();
            w.w_ershov = -0.6 + 1.2 * rng.next_f64();
            w.w_depth = -0.4 + 0.8 * rng.next_f64();
            w.w_priv = -0.5 + 2.0 * rng.next_f64();
            w.w_noise = (i < 60) ? (0.1 + 0.6 * rng.next_f64()) : (0.5 + 3.5 * rng.next_f64());
        }
        consider(schedule_forward_priority(dag, feat, w, rng), 2);
    }

    // 3. Reverse-Topological Min-Cutwidth Priority Portfolio
    for (int i = 0; i < num_rev_prio; ++i) {
        ReverseWeights w;
        if (i == 0) {
            w.w_noise = 0.0;
        } else {
            w.w_cut_delta = -(8.0 + 16.0 * rng.next_f64());
            w.w_in_cut = 2.0 + 12.0 * rng.next_f64();
            w.w_shared_par = 1.0 + 10.0 * rng.next_f64();
            w.w_anc = -0.15 + 0.25 * rng.next_f64();
            w.w_height = -0.5 + 1.0 * rng.next_f64();
            w.w_noise = (i < 60) ? (0.1 + 0.6 * rng.next_f64()) : (0.5 + 3.5 * rng.next_f64());
        }
        consider(schedule_reverse_priority(dag, feat, w, rng), 3);
    }

    // 4. Forward Multi-Width Beam Search (W = 32, 64, 128)
    for (int bw : {32, 64, 128}) {
        consider(schedule_forward_beam(dag, feat, bw, 8, rng), 4);
    }
    consider(schedule_forward_beam(dag, feat, 64, 12, rng), 4);

    // 5. Reverse Multi-Width Beam Search (W = 32, 64, 128)
    for (int bw : {32, 64, 128}) {
        consider(schedule_reverse_beam(dag, feat, bw, 8, rng), 5);
    }
    consider(schedule_reverse_beam(dag, feat, 64, 12, rng), 5);

    return pool;
}

}  // namespace mps
