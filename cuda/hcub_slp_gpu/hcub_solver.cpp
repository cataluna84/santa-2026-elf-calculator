#include "hcub_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <unordered_map>
#include <unordered_set>

#include "reg_sched.hpp"

namespace hcub_slp {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_sec(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// ---------------- Conversion Helpers to/from reg_sched ----------------

reg_sched::PuzzleSpec to_sched_spec(const Puzzle& p) {
    reg_sched::PuzzleSpec spec;
    spec.starting_values = p.starting_values;
    spec.targets = p.targets;
    spec.value_limit = p.value_limit;
    spec.num_registers = p.registers;
    return spec;
}

reg_sched::Op to_sched_op(Op op) {
    switch (op) {
        case OP_ADD: return reg_sched::Op::Add;
        case OP_SUB: return reg_sched::Op::Sub;
        case OP_MUL: return reg_sched::Op::Mul;
        case OP_DIV: return reg_sched::Op::Div;
    }
    return reg_sched::Op::Add;
}

Op from_sched_op(reg_sched::Op op) {
    switch (op) {
        case reg_sched::Op::Add: return OP_ADD;
        case reg_sched::Op::Sub: return OP_SUB;
        case reg_sched::Op::Mul: return OP_MUL;
        case reg_sched::Op::Div: return OP_DIV;
    }
    return OP_ADD;
}

std::vector<reg_sched::Instruction> to_sched_prog(const std::vector<Instruction>& prog) {
    std::vector<reg_sched::Instruction> out;
    out.reserve(prog.size());
    for (const auto& ins : prog) {
        out.push_back(reg_sched::Instruction{
            to_sched_op(ins.op),
            static_cast<uint8_t>(ins.i),
            static_cast<uint8_t>(ins.j),
            static_cast<uint8_t>(ins.d)});
    }
    return out;
}

std::vector<Instruction> from_sched_prog(const std::vector<reg_sched::Instruction>& prog) {
    std::vector<Instruction> out;
    out.reserve(prog.size());
    for (const auto& ins : prog) {
        out.push_back(Instruction{
            from_sched_op(ins.op),
            static_cast<int>(ins.i),
            static_cast<int>(ins.j),
            static_cast<int>(ins.d)});
    }
    return out;
}

// ---------------- SSA DAG Representation & Cluster Analysis ----------------

struct SsaNode {
    uint64_t val = 0;
    int pred_a = -1;
    int pred_b = -1;
    Op op = OP_ADD;
    bool is_start = false;
    int sched_step = -1;   // -1 for starts, 0..Nops-1 for scheduled program step
    int last_use = -1;     // last step reading this node (for peak-cut analysis)
};

struct SsaDag {
    int n_starts = 0;
    std::vector<SsaNode> nodes;
    std::vector<int> live_at_step;
    int peak_live = 0;
};

SsaDag lift_program_to_ssa(const Puzzle& p, const std::vector<Instruction>& prog, const VerifyDiag& diag) {
    SsaDag dag;
    dag.n_starts = static_cast<int>(p.starting_values.size());
    dag.live_at_step = diag.live_at_step;
    dag.peak_live = diag.peak_live_regs;
    dag.nodes.reserve(static_cast<size_t>(dag.n_starts) + prog.size());

    std::array<int, 64> reg_node{};
    reg_node.fill(-1);
    for (int s = 0; s < dag.n_starts; ++s) {
        SsaNode nd;
        nd.val = p.starting_values[static_cast<size_t>(s)];
        nd.is_start = true;
        nd.sched_step = -1;
        nd.last_use = -1;
        reg_node[s] = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(nd);
    }

    for (int step = 0; step < static_cast<int>(prog.size()); ++step) {
        const auto& ins = prog[static_cast<size_t>(step)];
        int na = reg_node[ins.i];
        int nb = reg_node[ins.j];
        uint64_t out_v = 0;
        eval_op(ins.op, dag.nodes[na].val, dag.nodes[nb].val, p.value_limit, out_v);
        if (step > dag.nodes[na].last_use) dag.nodes[na].last_use = step;
        if (step > dag.nodes[nb].last_use) dag.nodes[nb].last_use = step;

        SsaNode nd;
        nd.val = out_v;
        nd.pred_a = na;
        nd.pred_b = nb;
        nd.op = ins.op;
        nd.is_start = false;
        nd.sched_step = step;
        nd.last_use = step;
        int nid = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(nd);
        reg_node[ins.d] = nid;
    }
    return dag;
}

struct DagAnatomy {
    std::vector<uint64_t> unique_targets;
    std::vector<int> target_node;
    std::vector<uint64_t> user_mask;      // bit ti set iff node u is in ancestor cone of target ti (supports up to 64 targets)
    std::vector<int> rc;                  // popcount(user_mask[u])
    std::vector<int> outdeg;
    std::vector<uint8_t> on_peak_cut;     // 1 iff node u is live across a peak_live - 1..peak_live step
    std::vector<int> excl_1;              // exclusive ops for single target ti
};

DagAnatomy analyze_dag_anatomy(const Puzzle& p, const SsaDag& dag) {
    DagAnatomy an;
    std::vector<uint64_t> ut = p.targets;
    std::sort(ut.begin(), ut.end());
    ut.erase(std::unique(ut.begin(), ut.end()), ut.end());
    an.unique_targets = std::move(ut);

    const int NT = static_cast<int>(an.unique_targets.size());
    const int N = static_cast<int>(dag.nodes.size());
    an.target_node.assign(static_cast<size_t>(NT), -1);
    for (int ti = 0; ti < NT; ++ti) {
        uint64_t tv = an.unique_targets[static_cast<size_t>(ti)];
        for (int u = 0; u < N; ++u) {
            if (dag.nodes[u].val == tv) {
                an.target_node[ti] = u;
                break;
            }
        }
    }

    an.user_mask.assign(static_cast<size_t>(N), 0ULL);
    an.rc.assign(static_cast<size_t>(N), 0);
    an.outdeg.assign(static_cast<size_t>(N), 0);

    for (int u = 0; u < N; ++u) {
        if (!dag.nodes[u].is_start) {
            if (dag.nodes[u].pred_a >= 0) ++an.outdeg[dag.nodes[u].pred_a];
            if (dag.nodes[u].pred_b >= 0 && dag.nodes[u].pred_b != dag.nodes[u].pred_a) {
                ++an.outdeg[dag.nodes[u].pred_b];
            }
        }
    }

    // Propagate ancestor target masks backward from each target (up to 64 targets)
    std::vector<uint8_t> vis(static_cast<size_t>(N), 0U);
    std::vector<int> stk;
    stk.reserve(static_cast<size_t>(N));
    int nt_cap = std::min(NT, 64);
    for (int ti = 0; ti < nt_cap; ++ti) {
        int root = an.target_node[ti];
        if (root < 0) continue;
        uint64_t bit = (1ULL << ti);
        std::fill(vis.begin(), vis.end(), 0U);
        stk.clear();
        stk.push_back(root);
        vis[root] = 1U;
        while (!stk.empty()) {
            int u = stk.back();
            stk.pop_back();
            if (!dag.nodes[u].is_start) {
                an.user_mask[u] |= bit;
                int a = dag.nodes[u].pred_a;
                int b = dag.nodes[u].pred_b;
                if (a >= 0 && !vis[a]) { vis[a] = 1U; stk.push_back(a); }
                if (b >= 0 && !vis[b]) { vis[b] = 1U; stk.push_back(b); }
            }
        }
    }
    for (int u = 0; u < N; ++u) {
        an.rc[u] = __builtin_popcountll(an.user_mask[u]);
    }

    an.excl_1.assign(static_cast<size_t>(NT), 0);
    for (int ti = 0; ti < nt_cap; ++ti) {
        uint64_t bit = (1ULL << ti);
        int cnt = 0;
        for (int u = 0; u < N; ++u) {
            if (!dag.nodes[u].is_start && an.user_mask[u] == bit) ++cnt;
        }
        an.excl_1[ti] = cnt;
    }

    // Identify peak live register cut window
    an.on_peak_cut.assign(static_cast<size_t>(N), 0U);
    if (!dag.live_at_step.empty()) {
        int thresh = std::max(1, dag.peak_live - 1);
        int t_lo = static_cast<int>(dag.live_at_step.size());
        int t_hi = -1;
        for (int s = 0; s < static_cast<int>(dag.live_at_step.size()); ++s) {
            if (dag.live_at_step[static_cast<size_t>(s)] >= thresh) {
                if (s < t_lo) t_lo = s;
                if (s > t_hi) t_hi = s;
            }
        }
        if (t_hi >= t_lo) {
            for (int u = 0; u < N; ++u) {
                if (!dag.nodes[u].is_start &&
                    dag.nodes[u].sched_step <= t_hi &&
                    dag.nodes[u].last_use >= t_lo) {
                    an.on_peak_cut[u] = 1U;
                }
            }
        }
    }

    return an;
}

struct TargetCluster {
    uint64_t mask = 0;
    std::vector<int> target_indices;
    int k = 0;
    int freed_ops = 0;
    int peak_cut_freed = 0;
    int fanout1_freed = 0;
    double score = 0.0;
    uint8_t family = 0;  // 0:rc2_6_ancestor, 1:max_freed_cone, 2:peak_cut, 3:value_corr_diverse
};

int eval_cluster_metrics(
    uint64_t cmask,
    const SsaDag& dag,
    const DagAnatomy& an,
    int& out_peak_freed,
    int& out_f1_freed) {
    int freed = 0;
    int pf = 0;
    int f1 = 0;
    const int N = static_cast<int>(dag.nodes.size());
    for (int u = 0; u < N; ++u) {
        if (dag.nodes[u].is_start) continue;
        uint64_t um = an.user_mask[u];
        if (um != 0ULL && (um & ~cmask) == 0ULL) {
            ++freed;
            if (an.on_peak_cut[u]) ++pf;
            if (an.outdeg[u] == 1) ++f1;
        }
    }
    out_peak_freed = pf;
    out_f1_freed = f1;
    return freed;
}

std::vector<TargetCluster> generate_correlated_clusters(
    const SsaDag& dag,
    const DagAnatomy& an,
    int cur_peak,
    std::mt19937_64& rng) {
    const int NT = std::min(static_cast<int>(an.unique_targets.size()), 64);
    const int N = static_cast<int>(dag.nodes.size());
    std::unordered_set<uint64_t> seen_masks;
    std::vector<TargetCluster> clusters;

    auto add_cluster = [&](uint64_t cmask, uint8_t fam) {
        int k = __builtin_popcountll(cmask);
        if (k < 1 || k > 8) return;
        if (!seen_masks.insert(cmask).second) return;
        int pf = 0, f1 = 0;
        int freed = eval_cluster_metrics(cmask, dag, an, pf, f1);
        if (freed < k + 2) return;  // no room to compress

        TargetCluster tc;
        tc.mask = cmask;
        tc.k = k;
        tc.freed_ops = freed;
        tc.peak_cut_freed = pf;
        tc.fanout1_freed = f1;
        tc.family = fam;
        for (int ti = 0; ti < NT; ++ti) {
            if (cmask & (1ULL << ti)) tc.target_indices.push_back(ti);
        }
        double per_t = static_cast<double>(freed) / static_cast<double>(k);
        double peak_bonus = (cur_peak >= 46) ? (static_cast<double>(pf) * 1.4) : (static_cast<double>(pf) * 0.15);
        double k_pref = (k >= 3 && k <= 6) ? 1.5 : 0.6;
        tc.score = per_t * 3.0 + static_cast<double>(freed) * 0.35 + static_cast<double>(f1) * 0.15 + peak_bonus + k_pref;
        clusters.push_back(std::move(tc));
    };

    // Family 0: High-exclusive single-target rip-outs (k = 1, unlocked by 8-op GPU backward peel beam & reg-relief!)
    for (int ti = 0; ti < NT; ++ti) {
        if (an.excl_1[ti] >= 3) {
            add_cluster(1ULL << ti, 0U);
        }
    }

    // Family 1: Exact weak-shared rc = 2..6 ancestor clusters (+ greedy expansion to k=4,5,6,8)
    for (int u = 0; u < N; ++u) {
        if (dag.nodes[u].is_start) continue;
        if (an.rc[u] >= 2 && an.rc[u] <= 6) {
            uint64_t base_m = an.user_mask[u];
            add_cluster(base_m, 0U);
            // Expand by +1..+2 correlated targets
            uint64_t cur_m = base_m;
            int cur_k = __builtin_popcountll(cur_m);
            for (int step = 0; step < 2 && cur_k < 8; ++step) {
                int best_t = -1;
                int best_gain = -1;
                int dummy1 = 0, dummy2 = 0;
                int cur_f = eval_cluster_metrics(cur_m, dag, an, dummy1, dummy2);
                for (int ti = 0; ti < NT; ++ti) {
                    if (cur_m & (1ULL << ti)) continue;
                    int nf = eval_cluster_metrics(cur_m | (1ULL << ti), dag, an, dummy1, dummy2);
                    int g = nf - cur_f;
                    if (g > best_gain) { best_gain = g; best_t = ti; }
                }
                if (best_t >= 0) {
                    cur_m |= (1ULL << best_t);
                    ++cur_k;
                    if (cur_k == 3 || cur_k == 4 || cur_k == 5 || cur_k == 6 || cur_k == 8) {
                        add_cluster(cur_m, 0U);
                    }
                }
            }
        }
    }

    // Family 2: High-fanout1 / max-freed-ops greedy clusters of sizes k = 2, 3, 4, 5, 6, 8
    std::vector<int> order(static_cast<size_t>(NT));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return an.excl_1[a] > an.excl_1[b];
    });
    int seeds_f2 = std::min(NT, 14);
    for (int s = 0; s < seeds_f2; ++s) {
        uint64_t cur_m = (1ULL << order[static_cast<size_t>(s)]);
        for (int k = 2; k <= 8; ++k) {
            int best_t = -1;
            int best_f = -1;
            int d1 = 0, d2 = 0;
            for (int ti = 0; ti < NT; ++ti) {
                if (cur_m & (1ULL << ti)) continue;
                int nf = eval_cluster_metrics(cur_m | (1ULL << ti), dag, an, d1, d2);
                if (nf > best_f) { best_f = nf; best_t = ti; }
            }
            if (best_t < 0) break;
            cur_m |= (1ULL << best_t);
            if (k == 2 || k == 3 || k == 4 || k == 5 || k == 6 || k == 8) {
                add_cluster(cur_m, 1U);
            }
        }
    }

    // Family 3: Register-bottleneck clusters straddling peak_live cut (for pk >= 45)
    if (cur_peak >= 45) {
        std::vector<int> peak_order(static_cast<size_t>(NT));
        std::iota(peak_order.begin(), peak_order.end(), 0);
        std::vector<int> t_peak_score(static_cast<size_t>(NT), 0);
        for (int u = 0; u < N; ++u) {
            if (!dag.nodes[u].is_start && an.on_peak_cut[u] && an.rc[u] >= 1 && an.rc[u] <= 8) {
                int w = (an.rc[u] == 1) ? 8 : (12 / an.rc[u]);
                for (int ti = 0; ti < NT; ++ti) {
                    if (an.user_mask[u] & (1ULL << ti)) t_peak_score[ti] += w;
                }
            }
        }
        std::sort(peak_order.begin(), peak_order.end(), [&](int a, int b) {
            return t_peak_score[a] > t_peak_score[b];
        });
        for (int s = 0; s < std::min(NT, 10); ++s) {
            uint64_t cur_m = (1ULL << peak_order[static_cast<size_t>(s)]);
            for (int k = 2; k <= 8; ++k) {
                int best_t = -1;
                int best_sc = -1;
                for (int ti = 0; ti < NT; ++ti) {
                    if (cur_m & (1ULL << ti)) continue;
                    int pf = 0, f1 = 0;
                    int nf = eval_cluster_metrics(cur_m | (1ULL << ti), dag, an, pf, f1);
                    int sc = pf * 5 + nf;
                    if (sc > best_sc) { best_sc = sc; best_t = ti; }
                }
                if (best_t < 0) break;
                cur_m |= (1ULL << best_t);
                if (k == 2 || k == 3 || k == 4 || k == 5 || k == 6 || k == 8) {
                    add_cluster(cur_m, 2U);
                }
            }
        }
    }

    // Family 4: Value-correlated / cross-cone diverse clusters (pairing high-excl targets that DON'T yet share ancestors!)
    {
        // Sorted by target value (adjacent in magnitude => shared high-bit quotient/difference hubs!)
        for (int k : {2, 3, 4, 6}) {
            for (int i = 0; i + k <= NT; i += std::max(1, k / 2)) {
                uint64_t cm = 0ULL;
                for (int j = 0; j < k; ++j) cm |= (1ULL << (i + j));
                add_cluster(cm, 3U);
            }
        }
        // Random high-excl pairs/quads/hexes to escape fixed clustering
        std::vector<int> high_excl;
        for (int ti = 0; ti < NT; ++ti) {
            if (an.excl_1[ti] >= 2) high_excl.push_back(ti);
        }
        if (high_excl.size() >= 4U) {
            for (int trial = 0; trial < 28; ++trial) {
                static constexpr int kChoices[5] = {2, 3, 4, 5, 6};
                int k = kChoices[trial % 5];
                if (static_cast<int>(high_excl.size()) < k) continue;
                std::shuffle(high_excl.begin(), high_excl.end(), rng);
                uint64_t cm = 0ULL;
                for (int j = 0; j < k; ++j) cm |= (1ULL << high_excl[static_cast<size_t>(j)]);
                add_cluster(cm, 3U);
            }
        }
    }

    std::sort(clusters.begin(), clusters.end(), [](const TargetCluster& a, const TargetCluster& b) {
        return a.score > b.score;
    });
    return clusters;
}

// ---------------- Incremental Delta-Accelerated Target Chain Finder ----------------

void find_delta_chains_for_target(
    int target_idx,
    uint64_t T,
    const std::vector<uint64_t>& delta_vals,
    const std::vector<uint64_t>& P_base,
    const std::unordered_set<uint64_t>& P_base_set,
    const GpuHcubEngine& gpu,
    uint64_t limit,
    int max_ops,
    std::vector<TargetChain>& out) {
    if (delta_vals.empty() || max_ops <= 0) return;

    std::unordered_set<uint64_t> delta_set(delta_vals.begin(), delta_vals.end());
    auto in_state = [&](uint64_t x) -> bool {
        return P_base_set.count(x) > 0 || delta_set.count(x) > 0;
    };

    if (in_state(T)) {
        TargetChain tc;
        tc.target_idx = target_idx;
        tc.target_val = T;
        tc.net_ops = 0;
        tc.pattern = 0U;
        out.push_back(std::move(tc));
        return;
    }

    const auto& d1_sorted = gpu.host_d1();
    const auto& d1_map = gpu.host_d1_map();

    auto emit_chain = [&](const std::vector<StepOp>& st, uint8_t pat) {
        // Compute exact net ops relative to P_base U delta_vals
        std::unordered_set<uint64_t> avail = P_base_set;
        avail.insert(delta_vals.begin(), delta_vals.end());
        int net = 0;
        for (const auto& s : st) {
            if (!avail.count(s.a) || !avail.count(s.b)) return;
            uint64_t v = 0;
            if (!eval_op(s.op, s.a, s.b, limit, v) || v != s.out) return;
            if (!avail.count(v)) {
                avail.insert(v);
                ++net;
            }
        }
        if (!avail.count(T) || net > max_ops) return;
        for (const auto& ex : out) {
            if (ex.net_ops == net && ex.steps.size() == st.size() &&
                !ex.steps.empty() && !st.empty() &&
                ex.steps.back().a == st.back().a &&
                ex.steps.back().b == st.back().b &&
                ex.steps.back().op == st.back().op) {
                return;
            }
        }
        TargetChain tc;
        tc.target_idx = target_idx;
        tc.target_val = T;
        tc.steps = st;
        tc.net_ops = net;
        tc.pattern = pat;
        out.push_back(std::move(tc));
    };

    std::vector<StepOp> st;
    st.reserve(6);

    for (uint64_t d : delta_vals) {
        if (d == 0ULL) continue;

        auto test_x = [&](uint64_t x, Op final_op, bool d_is_left) {
            if (x == 0ULL || x > limit) return;
            // 1-op from P_state
            if (in_state(x)) {
                st.clear();
                st.push_back(d_is_left ? StepOp{final_op, d, x, T} : StepOp{final_op, x, d, T});
                emit_chain(st, 0U);
                return;
            }
            // 2-op via D1(P_base)
            if (max_ops >= 2) {
                auto it = d1_map.find(x);
                if (it != d1_map.end()) {
                    st.clear();
                    const D1Rec& r = d1_sorted[it->second];
                    st.push_back(StepOp{static_cast<Op>(r.op), P_base[r.ia], P_base[r.ib], r.val});
                    st.push_back(d_is_left ? StepOp{final_op, d, x, T} : StepOp{final_op, x, d, T});
                    emit_chain(st, 1U);
                }
            }
        };

        if (T > d) test_x(T - d, OP_ADD, true);
        if (T <= limit - d) test_x(T + d, OP_SUB, false);
        if (d > T) test_x(d - T, OP_SUB, true);
        if (d >= 2ULL && (T % d) == 0ULL) test_x(T / d, OP_MUL, true);
        uint64_t td = 0;
        if (d >= 2ULL && mul_le_limit(T, d, limit, td)) test_x(td, OP_DIV, false);
        if (d >= T && (d % T) == 0ULL) test_x(d / T, OP_DIV, true);

        // Multiplicative d * p +- {0, P_state, D1(P_base)}
        if (max_ops >= 2 && d >= 2ULL && d <= T) {
            uint64_t q = T / d;
            auto it = std::lower_bound(P_base.begin(), P_base.end(), q);
            int pos = static_cast<int>(it - P_base.begin());
            int lo = std::max(0, pos - 1);
            int hi = std::min(static_cast<int>(P_base.size()) - 1, pos);
            for (int pi = lo; pi <= hi; ++pi) {
                uint64_t p = P_base[static_cast<size_t>(pi)];
                uint64_t prod = 0;
                if (!mul_le_limit(d, p, limit, prod)) continue;
                if (prod == T) continue;
                uint64_t r = (T > prod) ? (T - prod) : (prod - T);
                Op rop = (T > prod) ? OP_ADD : OP_SUB;
                if (in_state(r)) {
                    st.clear();
                    st.push_back(StepOp{OP_MUL, d, p, prod});
                    st.push_back(StepOp{rop, prod, r, T});
                    emit_chain(st, 5U);
                } else if (max_ops >= 3) {
                    auto dit = d1_map.find(r);
                    if (dit != d1_map.end()) {
                        const D1Rec& dr = d1_sorted[dit->second];
                        st.clear();
                        st.push_back(StepOp{static_cast<Op>(dr.op), P_base[dr.ia], P_base[dr.ib], dr.val});
                        st.push_back(StepOp{OP_MUL, d, p, prod});
                        st.push_back(StepOp{rop, prod, r, T});
                        emit_chain(st, 6U);
                    }
                }
            }
        }

        // Multiplicative d * d1 +- {0, P_state, D1(P_base)}
        if (max_ops >= 3 && d >= 2ULL && d <= T && !d1_sorted.empty()) {
            uint64_t q = T / d;
            D1Rec key{};
            key.val = q;
            auto it = std::lower_bound(d1_sorted.begin(), d1_sorted.end(), key,
                                       [](const D1Rec& a, const D1Rec& b) { return a.val < b.val; });
            int pos = static_cast<int>(it - d1_sorted.begin());
            int lo = std::max(0, pos - 2);
            int hi = std::min(static_cast<int>(d1_sorted.size()) - 1, pos + 2);
            for (int j = lo; j <= hi; ++j) {
                const D1Rec& dr = d1_sorted[static_cast<size_t>(j)];
                uint64_t prod = 0;
                if (!mul_le_limit(d, dr.val, limit, prod)) continue;
                if (prod == T) {
                    st.clear();
                    st.push_back(StepOp{static_cast<Op>(dr.op), P_base[dr.ia], P_base[dr.ib], dr.val});
                    st.push_back(StepOp{OP_MUL, d, dr.val, T});
                    emit_chain(st, 6U);
                    continue;
                }
                uint64_t r = (T > prod) ? (T - prod) : (prod - T);
                Op rop = (T > prod) ? OP_ADD : OP_SUB;
                if (in_state(r)) {
                    st.clear();
                    st.push_back(StepOp{static_cast<Op>(dr.op), P_base[dr.ia], P_base[dr.ib], dr.val});
                    st.push_back(StepOp{OP_MUL, d, dr.val, prod});
                    st.push_back(StepOp{rop, prod, r, T});
                    emit_chain(st, 6U);
                } else if (max_ops >= 4) {
                    auto rit = d1_map.find(r);
                    if (rit != d1_map.end()) {
                        const D1Rec& rr = d1_sorted[rit->second];
                        st.clear();
                        st.push_back(StepOp{static_cast<Op>(dr.op), P_base[dr.ia], P_base[dr.ib], dr.val});
                        st.push_back(StepOp{static_cast<Op>(rr.op), P_base[rr.ia], P_base[rr.ib], rr.val});
                        st.push_back(StepOp{OP_MUL, d, dr.val, prod});
                        st.push_back(StepOp{rop, prod, r, T});
                        emit_chain(st, 6U);
                    }
                }
            }
        }
    }
}

// ---------------- Whole-Cluster Hcub Chokudai / Beam Search ----------------

struct ClusterSolution {
    std::vector<StepOp> steps;
    int net_ops = 0;
    bool used_hcub_bridge = false;
};

struct BeamState {
    std::vector<StepOp> steps;
    std::vector<uint64_t> delta_vals;
    uint8_t rem_mask = 0;
    int ops_used = 0;
    uint8_t est_dist[8]{};
    bool used_hcub_bridge = false;
    uint64_t sig_hash = 0;

    int sum_est(int k) const {
        int s = 0;
        for (int i = 0; i < k; ++i) {
            if (rem_mask & (1U << i)) s += est_dist[i];
        }
        return s;
    }

    int score(int k) const {
        return ops_used * 10 + sum_est(k) * 10 - (used_hcub_bridge ? 2 : 0);
    }
};

// Append steps to a state, deduplicating against P_base U state.delta_vals
bool append_steps_to_state(
    const BeamState& base,
    const std::vector<StepOp>& add_steps,
    const std::unordered_set<uint64_t>& P_base_set,
    const std::vector<uint64_t>& C_vals,
    uint64_t limit,
    int max_budget,
    bool mark_bridge,
    BeamState& out) {
    out = base;
    if (mark_bridge) out.used_hcub_bridge = true;

    std::unordered_set<uint64_t> avail = P_base_set;
    avail.insert(out.delta_vals.begin(), out.delta_vals.end());

    for (const auto& s : add_steps) {
        if (!avail.count(s.a) || !avail.count(s.b)) return false;
        uint64_t v = 0;
        if (!eval_op(s.op, s.a, s.b, limit, v) || v != s.out) return false;
        if (!avail.count(v)) {
            avail.insert(v);
            out.steps.push_back(s);
            out.delta_vals.push_back(v);
            ++out.ops_used;
            if (out.ops_used > max_budget) return false;
        }
    }

    // Update rem_mask for any cluster targets now covered
    const int k = static_cast<int>(C_vals.size());
    for (int i = 0; i < k; ++i) {
        if ((out.rem_mask & (1U << i)) && avail.count(C_vals[static_cast<size_t>(i)])) {
            out.rem_mask &= static_cast<uint8_t>(~(1U << i));
            out.est_dist[i] = 0U;
        }
    }

    // Compute canonical signature hash (rem_mask + XOR of delta_vals)
    uint64_t h = splitmix64(out.rem_mask + 1ULL);
    for (uint64_t dv : out.delta_vals) h ^= splitmix64(dv);
    out.sig_hash = h;
    return true;
}

// Extract exact warm sub-DAG chains for each target in cluster C using ONLY excl(C) nodes
// so the cluster beam can ALWAYS complete hard targets while replacing any correlated subset
// with a new Hcub bridge (and automatically sharing any common intermediate values!).
std::vector<TargetChain> extract_warm_cluster_chains(
    const SsaDag& dag,
    const DagAnatomy& an,
    const TargetCluster& cl,
    const std::unordered_set<uint64_t>& P_base_set,
    uint64_t value_limit) {
    const int k = cl.k;
    std::vector<TargetChain> warm(static_cast<size_t>(k));
    const int N = static_cast<int>(dag.nodes.size());

    for (int i = 0; i < k; ++i) {
        int ti = cl.target_indices[static_cast<size_t>(i)];
        uint64_t tv = an.unique_targets[static_cast<size_t>(ti)];
        warm[static_cast<size_t>(i)].target_idx = i;
        warm[static_cast<size_t>(i)].target_val = tv;
        warm[static_cast<size_t>(i)].pattern = 11U;
        if (P_base_set.count(tv)) {
            warm[static_cast<size_t>(i)].net_ops = 0;
            continue;
        }
        int tnode = an.target_node[static_cast<size_t>(ti)];
        if (tnode < 0) continue;

        // Backward walk from tnode stopping at any node already in P_base_set
        std::vector<uint8_t> need(static_cast<size_t>(N), 0U);
        std::vector<int> stk{tnode};
        need[static_cast<size_t>(tnode)] = 1U;
        while (!stk.empty()) {
            int u = stk.back();
            stk.pop_back();
            const auto& nd = dag.nodes[static_cast<size_t>(u)];
            if (nd.is_start || P_base_set.count(nd.val)) continue;
            if (nd.pred_a >= 0 && !need[static_cast<size_t>(nd.pred_a)] &&
                !P_base_set.count(dag.nodes[static_cast<size_t>(nd.pred_a)].val)) {
                need[static_cast<size_t>(nd.pred_a)] = 1U;
                stk.push_back(nd.pred_a);
            }
            if (nd.pred_b >= 0 && !need[static_cast<size_t>(nd.pred_b)] &&
                !P_base_set.count(dag.nodes[static_cast<size_t>(nd.pred_b)].val)) {
                need[static_cast<size_t>(nd.pred_b)] = 1U;
                stk.push_back(nd.pred_b);
            }
        }
        std::vector<StepOp> steps;
        for (int u = 0; u < N; ++u) {
            if (!need[static_cast<size_t>(u)]) continue;
            const auto& nd = dag.nodes[static_cast<size_t>(u)];
            if (nd.is_start || P_base_set.count(nd.val)) continue;
            uint64_t va = dag.nodes[static_cast<size_t>(nd.pred_a)].val;
            uint64_t vb = dag.nodes[static_cast<size_t>(nd.pred_b)].val;
            steps.push_back(StepOp{nd.op, va, vb, nd.val});
        }
        int net = 0;
        if (!steps.empty() && verify_steps_from_pool(steps, P_base_set, value_limit, net) &&
            steps.back().out == tv) {
            warm[static_cast<size_t>(i)].steps = std::move(steps);
            warm[static_cast<size_t>(i)].net_ops = net;
        }
    }
    return warm;
}
std::vector<ClusterSolution> solve_cluster_hcub(
    const std::vector<uint64_t>& P_base_in,
    const std::vector<uint64_t>& C_vals,
    const std::vector<TargetChain>& warm_chains,
    uint64_t value_limit,
    int max_budget,
    GpuHcubEngine& gpu,
    const SolverConfig& cfg) {
    std::vector<ClusterSolution> solutions;
    const int k = static_cast<int>(C_vals.size());
    if (k < 1 || k > 8 || max_budget < k) return solutions;

    // Step 1: Build root GPU reachability tables for P_base
    gpu.build_tables(P_base_in, value_limit);
    const std::vector<uint64_t>& P_base = gpu.host_pool();
    std::unordered_set<uint64_t> P_base_set(P_base.begin(), P_base.end());

    // Fast multi-pattern scan (<= 6 ops) across all targets in C
    int max_single = std::min(6, std::max(3, max_budget - (k - 1)));
    std::vector<std::vector<TargetChain>> root_chains;
    gpu.scan_targets(C_vals, max_single, root_chains);

    // Step 1b: 4-Layer GPU Backward Peel Beam (up to 9 ops, Horner P/D1 + exact div)
    //          + export peel-cone nodes for multi-target exact & near-collision intersection!
    std::vector<PeelConeNode> all_cone_nodes;
    const int peel_beam_w = (k <= 3) ? 3072 : 1536;
    const int cone_per_t = (k >= 2) ? ((k <= 4) ? 1024 : 768) : 0;
    if (k >= 2) all_cone_nodes.reserve(static_cast<size_t>(k * cone_per_t));

    for (int i = 0; i < k; ++i) {
        if (P_base_set.count(C_vals[static_cast<size_t>(i)])) continue;
        int warm_ops = (i < static_cast<int>(warm_chains.size()) && !warm_chains[static_cast<size_t>(i)].steps.empty())
                           ? warm_chains[static_cast<size_t>(i)].net_ops
                           : 8;
        int cap_i = std::min(9, std::max(7, warm_ops + 1));
        if (k == 1) cap_i = std::min(9, max_budget);
        std::vector<TargetChain> peel_chains;
        gpu.run_backward_peel_beam(
            C_vals[static_cast<size_t>(i)], i, cap_i, peel_beam_w,
            peel_chains, (k >= 2) ? &all_cone_nodes : nullptr, cone_per_t);
        for (auto& pc : peel_chains) {
            root_chains[static_cast<size_t>(i)].push_back(std::move(pc));
        }
        // Always include the target's exact warm fallback chain (from excl(C)) so hard targets
        // never starve a partial-cluster Hcub bridge win!
        if (i < static_cast<int>(warm_chains.size()) && !warm_chains[static_cast<size_t>(i)].steps.empty()) {
            root_chains[static_cast<size_t>(i)].push_back(warm_chains[static_cast<size_t>(i)]);
        }
        auto& vec = root_chains[static_cast<size_t>(i)];
        std::sort(vec.begin(), vec.end(), [](const TargetChain& a, const TargetChain& b) {
            if (a.net_ops != b.net_ops) return a.net_ops < b.net_ops;
            return a.pattern < b.pattern;
        });
        if (vec.size() > 16U) vec.resize(16U);
    }

    // Fast path for k == 1: directly emit verified single-target improvements / relief candidates
    if (k == 1) {
        for (const auto& tc : root_chains[0]) {
            if (tc.pattern == 11U) continue;  // skip identical warm fallback for k==1
            if (tc.net_ops <= max_budget) {
                solutions.push_back(ClusterSolution{tc.steps, tc.net_ops, false});
                if (solutions.size() >= 8U) break;
            }
        }
        return solutions;
    }

    std::vector<int> root_dist(static_cast<size_t>(k), 9);
    bool any_in_d1 = false;
    bool any_in_d2 = false;
    uint8_t init_rem = 0U;
    for (int i = 0; i < k; ++i) {
        if (!P_base_set.count(C_vals[static_cast<size_t>(i)])) {
            init_rem |= static_cast<uint8_t>(1U << i);
        }
        if (!root_chains[static_cast<size_t>(i)].empty()) {
            root_dist[static_cast<size_t>(i)] = root_chains[static_cast<size_t>(i)][0].net_ops;
            if (root_dist[static_cast<size_t>(i)] <= 1) any_in_d1 = true;
            if (root_dist[static_cast<size_t>(i)] <= 2) any_in_d2 = true;
        }
    }
    int init_rem_cnt = __builtin_popcount(init_rem);
    int root_lb = init_rem_cnt + (any_in_d1 ? 0 : (any_in_d2 ? 1 : 2));
    if (root_lb > max_budget) return solutions;

    // Step 2: GPU Backward Cone Intersection + Peel-Cone Exact/Near-Collision Bridges + Forward Hcub
    std::vector<MultiBridgeProposal> root_back_bridges;
    std::vector<ForwardBridgeProposal> root_fwd_bridges;
    if (init_rem_cnt >= 2) {
        gpu.find_backward_bridges(C_vals, root_dist, root_back_bridges);
        std::vector<MultiBridgeProposal> peel_bridges;
        gpu.find_peel_cone_bridges(C_vals, root_dist, all_cone_nodes, peel_bridges);
        for (auto& pb : peel_bridges) root_back_bridges.push_back(std::move(pb));
        std::sort(root_back_bridges.begin(), root_back_bridges.end(),
                  [](const MultiBridgeProposal& a, const MultiBridgeProposal& b) {
                      if (a.total_gain != b.total_gain) return a.total_gain > b.total_gain;
                      if (a.legs.size() != b.legs.size()) return a.legs.size() > b.legs.size();
                      return a.bridge_ops < b.bridge_ops;
                  });
        if (root_back_bridges.size() > 64U) root_back_bridges.resize(64U);
        gpu.score_d1_hcub(C_vals, root_dist, root_fwd_bridges);
    }

    int cur_best_ops = max_budget + 1;
    std::unordered_set<uint64_t> sol_hashes;

    auto record_solution = [&](const BeamState& st) {
        if (st.rem_mask != 0U || st.ops_used > max_budget) return;
        if (st.ops_used > cur_best_ops + 1) return;
        if (!sol_hashes.insert(st.sig_hash).second) return;
        ClusterSolution cs;
        cs.steps = st.steps;
        cs.net_ops = st.ops_used;
        cs.used_hcub_bridge = st.used_hcub_bridge;
        solutions.push_back(std::move(cs));
        if (st.ops_used < cur_best_ops) cur_best_ops = st.ops_used;
    };

    // Helper: update est_dist for a state using root_chains + incremental delta chains
    auto get_best_chains_for_state = [&](
        const BeamState& st,
        int ti,
        int cap_ops,
        std::vector<TargetChain>& out_c) {
        out_c.clear();
        // Start with top-3 root chains (net ops might drop due to shared intermediates in delta_vals!)
        std::unordered_set<uint64_t> avail = P_base_set;
        avail.insert(st.delta_vals.begin(), st.delta_vals.end());
        const auto& rc = root_chains[static_cast<size_t>(ti)];
        for (size_t j = 0; j < std::min<size_t>(rc.size(), 4U); ++j) {
            int net = 0;
            for (const auto& s : rc[j].steps) {
                if (!avail.count(s.out)) ++net;
            }
            if (net <= cap_ops) {
                TargetChain copy = rc[j];
                copy.net_ops = net;
                out_c.push_back(std::move(copy));
            }
        }
        find_delta_chains_for_target(
            ti, C_vals[static_cast<size_t>(ti)], st.delta_vals,
            P_base, P_base_set, gpu, value_limit, cap_ops, out_c);
        std::sort(out_c.begin(), out_c.end(), [](const TargetChain& a, const TargetChain& b) {
            return a.net_ops < b.net_ops;
        });
        if (out_c.size() > 3U) out_c.resize(3U);
    };

    // Helper: fast greedy completion rollout from any partial state
    auto try_greedy_rollout = [&](BeamState st) {
        while (st.rem_mask != 0U) {
            int rem_cnt = __builtin_popcount(st.rem_mask);
            int budget_left = std::min(max_budget, cur_best_ops) - st.ops_used;
            if (rem_cnt > budget_left) return;

            int best_ti = -1;
            TargetChain best_tc;
            best_tc.net_ops = 999;
            std::vector<TargetChain> cands;
            for (int ti = 0; ti < k; ++ti) {
                if (!(st.rem_mask & (1U << ti))) continue;
                int cap = std::min(10, budget_left - (rem_cnt - 1));
                get_best_chains_for_state(st, ti, cap, cands);
                if (!cands.empty() && cands[0].net_ops < best_tc.net_ops) {
                    best_tc = cands[0];
                    best_ti = ti;
                }
            }
            if (best_ti < 0) return;
            BeamState nxt;
            if (!append_steps_to_state(st, best_tc.steps, P_base_set, C_vals, value_limit,
                                       std::min(max_budget, cur_best_ops), false, nxt)) {
                return;
            }
            st = std::move(nxt);
        }
        record_solution(st);
    };

    // Step 3: Layered Beam Search (layers 0..max_budget)
    std::vector<std::vector<BeamState>> layers(static_cast<size_t>(max_budget + 1));
    std::vector<std::unordered_set<uint64_t>> layer_seen(static_cast<size_t>(max_budget + 1));

    auto push_state = [&](BeamState&& st) {
        if (st.rem_mask == 0U) {
            record_solution(st);
            return;
        }
        int rem_cnt = __builtin_popcount(st.rem_mask);
        int eff_budget = std::min(max_budget, cur_best_ops);
        if (st.ops_used + rem_cnt > eff_budget) return;
        if (st.ops_used > max_budget) return;
        if (!layer_seen[static_cast<size_t>(st.ops_used)].insert(st.sig_hash).second) return;
        layers[static_cast<size_t>(st.ops_used)].push_back(std::move(st));
    };

    BeamState root;
    root.rem_mask = init_rem;
    root.ops_used = 0;
    for (int i = 0; i < k; ++i) root.est_dist[i] = static_cast<uint8_t>(root_dist[static_cast<size_t>(i)]);
    root.sig_hash = splitmix64(root.rem_mask + 1ULL);
    push_state(std::move(root));

    // Inject Root Backward Cone Intersection Multi-Target Bridges immediately!
    size_t max_bb = std::min<size_t>(root_back_bridges.size(), 16U);
    for (size_t bi = 0; bi < max_bb; ++bi) {
        const auto& mb = root_back_bridges[bi];
        // Macro A: emit bridge v + all its hit legs together
        {
            std::vector<StepOp> macro = mb.bridge_steps;
            for (const auto& leg : mb.legs) {
                macro.insert(macro.end(), leg.leg_steps.begin(), leg.leg_steps.end());
            }
            BeamState st;
            if (append_steps_to_state(layers[0][0], macro, P_base_set, C_vals, value_limit, max_budget, true, st)) {
                // Re-estimate remaining target distances
                std::vector<TargetChain> tmp;
                for (int ti = 0; ti < k; ++ti) {
                    if (st.rem_mask & (1U << ti)) {
                        get_best_chains_for_state(st, ti, 10, tmp);
                        st.est_dist[ti] = tmp.empty() ? 9U : static_cast<uint8_t>(tmp[0].net_ops);
                    }
                }
                try_greedy_rollout(st);
                push_state(std::move(st));
            }
        }
        // Macro B: emit bridge v alone into P_state
        {
            BeamState st;
            if (append_steps_to_state(layers[0][0], mb.bridge_steps, P_base_set, C_vals, value_limit, max_budget, true, st)) {
                std::vector<TargetChain> tmp;
                for (int ti = 0; ti < k; ++ti) {
                    if (st.rem_mask & (1U << ti)) {
                        get_best_chains_for_state(st, ti, 10, tmp);
                        st.est_dist[ti] = tmp.empty() ? 9U : static_cast<uint8_t>(tmp[0].net_ops);
                    }
                }
                push_state(std::move(st));
            }
        }
    }

    // Inject Root Forward Hcub D1 Bridges!
    size_t max_fb = std::min<size_t>(root_fwd_bridges.size(), 16U);
    for (size_t fi = 0; fi < max_fb; ++fi) {
        const auto& fb = root_fwd_bridges[fi];
        BeamState st;
        std::vector<StepOp> one{fb.step};
        if (append_steps_to_state(layers[0][0], one, P_base_set, C_vals, value_limit, max_budget, true, st)) {
            for (int ti = 0; ti < k; ++ti) {
                if (st.rem_mask & (1U << ti)) {
                    st.est_dist[ti] = std::min(st.est_dist[ti], fb.new_dists[ti]);
                }
            }
            push_state(std::move(st));
        }
    }

    // Expand layers 0..max_budget - 1
    int gpu_refreshes_used = 0;
    std::vector<TargetChain> cands;

    for (int layer_ops = 0; layer_ops < max_budget; ++layer_ops) {
        auto& cur_vec = layers[static_cast<size_t>(layer_ops)];
        if (cur_vec.empty()) continue;

        // Prune layer to beam_width by Hcub score
        std::sort(cur_vec.begin(), cur_vec.end(), [&](const BeamState& a, const BeamState& b) {
            return a.score(k) < b.score(k);
        });
        if (static_cast<int>(cur_vec.size()) > cfg.beam_width) {
            cur_vec.resize(static_cast<size_t>(cfg.beam_width));
        }

        // Fast greedy rollout on top 4 states of this layer
        int n_roll = std::min<int>(static_cast<int>(cur_vec.size()), 4);
        for (int r = 0; r < n_roll; ++r) {
            try_greedy_rollout(cur_vec[static_cast<size_t>(r)]);
        }

        // Expand each state in beam
        int n_exp = std::min<int>(static_cast<int>(cur_vec.size()), 24);
        for (int si = 0; si < n_exp; ++si) {
            const BeamState st = cur_vec[static_cast<size_t>(si)];
            int rem_cnt = __builtin_popcount(st.rem_mask);
            int eff_budget = std::min(max_budget, cur_best_ops);
            if (st.ops_used + rem_cnt > eff_budget) continue;

            // Choose up to 3 remaining targets: cheapest, 2nd cheapest, and hardest
            std::vector<int> rem_tis;
            for (int ti = 0; ti < k; ++ti) {
                if (st.rem_mask & (1U << ti)) rem_tis.push_back(ti);
            }
            std::sort(rem_tis.begin(), rem_tis.end(), [&](int a, int b) {
                return st.est_dist[a] < st.est_dist[b];
            });
            std::vector<int> pick_tis;
            pick_tis.push_back(rem_tis.front());
            if (rem_tis.size() >= 2U) pick_tis.push_back(rem_tis[1]);
            if (rem_tis.size() >= 3U && rem_tis.back() != pick_tis.back()) {
                pick_tis.push_back(rem_tis.back());
            }

            int cap = std::min(10, eff_budget - st.ops_used - (rem_cnt - 1));
            for (int ti : pick_tis) {
                get_best_chains_for_state(st, ti, cap, cands);
                int take = std::min<int>(static_cast<int>(cands.size()), 2);
                for (int ci = 0; ci < take; ++ci) {
                    BeamState nxt;
                    if (!append_steps_to_state(st, cands[static_cast<size_t>(ci)].steps,
                                               P_base_set, C_vals, value_limit, eff_budget, false, nxt)) {
                        continue;
                    }
                    // Quick update of est_dist on nxt
                    for (int oj = 0; oj < k; ++oj) {
                        if (!(nxt.rem_mask & (1U << oj))) continue;
                        std::vector<TargetChain> dtmp;
                        find_delta_chains_for_target(
                            oj, C_vals[static_cast<size_t>(oj)], nxt.delta_vals,
                            P_base, P_base_set, gpu, value_limit,
                            std::min(static_cast<int>(nxt.est_dist[oj]), 5), dtmp);
                        if (!dtmp.empty() && dtmp[0].net_ops < nxt.est_dist[oj]) {
                            nxt.est_dist[oj] = static_cast<uint8_t>(dtmp[0].net_ops);
                        }
                    }
                    push_state(std::move(nxt));
                }
            }
        }

        // Selective GPU Multi-Target Refresh on the #1 promising non-root state mid-cluster!
        if (gpu_refreshes_used < cfg.max_gpu_refreshes_per_cluster &&
            layer_ops >= 3 && layer_ops <= max_budget - 4 &&
            !cur_vec.empty()) {
            const BeamState best_st = cur_vec[0];
            int rem_cnt = __builtin_popcount(best_st.rem_mask);
            int eff_budget = std::min(max_budget, cur_best_ops);
            if (rem_cnt >= 2 && best_st.ops_used + rem_cnt < eff_budget &&
                best_st.ops_used + best_st.sum_est(k) <= eff_budget + 3) {
                ++gpu_refreshes_used;
                std::vector<uint64_t> ext_pool = P_base;
                ext_pool.insert(ext_pool.end(), best_st.delta_vals.begin(), best_st.delta_vals.end());
                std::vector<uint64_t> sub_targets;
                std::vector<int> sub_map;
                std::vector<int> sub_dists;
                for (int ti = 0; ti < k; ++ti) {
                    if (best_st.rem_mask & (1U << ti)) {
                        sub_targets.push_back(C_vals[static_cast<size_t>(ti)]);
                        sub_map.push_back(ti);
                        sub_dists.push_back(best_st.est_dist[ti]);
                    }
                }
                gpu.build_tables(ext_pool, value_limit);
                std::vector<std::vector<TargetChain>> sub_chains;
                int sub_cap = std::min(6, eff_budget - best_st.ops_used - (rem_cnt - 1));
                gpu.scan_targets(sub_targets, sub_cap, sub_chains);

                // Direct whole-remainder completion check from refreshed GPU scan
                {
                    bool all_found = true;
                    std::vector<StepOp> comb;
                    for (size_t si2 = 0; si2 < sub_targets.size(); ++si2) {
                        if (sub_chains[si2].empty()) { all_found = false; break; }
                        comb.insert(comb.end(), sub_chains[si2][0].steps.begin(), sub_chains[si2][0].steps.end());
                    }
                    if (all_found) {
                        BeamState fin;
                        if (append_steps_to_state(best_st, comb, P_base_set, C_vals, value_limit, eff_budget, best_st.used_hcub_bridge, fin)) {
                            if (fin.rem_mask == 0U) record_solution(fin);
                        }
                    }
                }

                // Push refreshed single-target emissions
                for (size_t si2 = 0; si2 < sub_targets.size(); ++si2) {
                    if (!sub_chains[si2].empty()) {
                        BeamState nxt;
                        if (append_steps_to_state(best_st, sub_chains[si2][0].steps,
                                                  P_base_set, C_vals, value_limit, eff_budget, false, nxt)) {
                            push_state(std::move(nxt));
                        }
                    }
                }

                // Refreshed Backward Cone Intersection on remaining targets!
                std::vector<MultiBridgeProposal> sub_bb;
                gpu.find_backward_bridges(sub_targets, sub_dists, sub_bb);
                for (size_t bi = 0; bi < std::min<size_t>(sub_bb.size(), 6U); ++bi) {
                    std::vector<StepOp> macro = sub_bb[bi].bridge_steps;
                    for (const auto& leg : sub_bb[bi].legs) {
                        macro.insert(macro.end(), leg.leg_steps.begin(), leg.leg_steps.end());
                    }
                    BeamState nxt;
                    if (append_steps_to_state(best_st, macro, P_base_set, C_vals, value_limit, eff_budget, true, nxt)) {
                        if (nxt.rem_mask == 0U) record_solution(nxt);
                        else push_state(std::move(nxt));
                    }
                }

                // Restore root tables so subsequent layer delta checks match P_base indices!
                gpu.build_tables(P_base_in, value_limit);
            }
        }
    }

    std::sort(solutions.begin(), solutions.end(), [](const ClusterSolution& a, const ClusterSolution& b) {
        if (a.net_ops != b.net_ops) return a.net_ops < b.net_ops;
        return static_cast<int>(a.used_hcub_bridge) > static_cast<int>(b.used_hcub_bridge);
    });
    if (solutions.size() > 8U) solutions.resize(8U);
    return solutions;
}

// ---------------- DAG Splicing & Register-Coupled Acceptance ----------------

reg_sched::FixedDag splice_cluster_to_fixed_dag(
    const Puzzle& p,
    const SsaDag& orig_dag,
    const DagAnatomy& an,
    uint64_t cluster_mask,
    const std::vector<StepOp>& new_steps,
    int& out_active_ops) {
    std::unordered_set<uint64_t> tset(p.targets.begin(), p.targets.end());

    // Keep all starts + all non-start nodes NOT in excl(C) (deduplicating values cleanly!)
    reg_sched::FixedDag fd;
    std::unordered_map<uint64_t, int> val_to_id;
    std::vector<int> old_to_new(orig_dag.nodes.size(), -1);

    auto add_node = [&](uint64_t v, int pa, int pb, Op op, bool is_s) -> int {
        int id = fd.num_nodes++;
        fd.values.push_back(v);
        fd.is_start.push_back(is_s);
        fd.is_target.push_back(tset.count(v) > 0);
        fd.pred_a.push_back(pa);
        fd.pred_b.push_back(pb);
        fd.op.push_back(to_sched_op(op));
        bool unit_zd = (!is_s && op == OP_DIV && pa == pb && v == 1ULL);
        fd.any_defined_unit.push_back(unit_zd);
        if (val_to_id.find(v) == val_to_id.end()) val_to_id[v] = id;
        return id;
    };

    fd.start_node_ids.resize(static_cast<size_t>(orig_dag.n_starts), -1);
    for (int u = 0; u < static_cast<int>(orig_dag.nodes.size()); ++u) {
        const auto& nd = orig_dag.nodes[static_cast<size_t>(u)];
        if (nd.is_start) {
            int nid = add_node(nd.val, -1, -1, OP_ADD, true);
            fd.start_node_ids[static_cast<size_t>(u)] = nid;
            old_to_new[static_cast<size_t>(u)] = nid;
        } else {
            uint64_t um = an.user_mask[static_cast<size_t>(u)];
            bool is_excl = (um == 0ULL) || ((um & ~cluster_mask) == 0ULL);
            if (is_excl) continue;
            int na = old_to_new[static_cast<size_t>(nd.pred_a)];
            int nb = old_to_new[static_cast<size_t>(nd.pred_b)];
            if (na < 0 || nb < 0) continue;
            int nid = add_node(nd.val, na, nb, nd.op, false);
            old_to_new[static_cast<size_t>(u)] = nid;
        }
    }

    // Append new cluster steps (resolving operands via val_to_id)
    for (const auto& st : new_steps) {
        if (val_to_id.count(st.out)) continue;
        auto ita = val_to_id.find(st.a);
        auto itb = val_to_id.find(st.b);
        if (ita == val_to_id.end() || itb == val_to_id.end()) {
            out_active_ops = 999999;
            return fd;
        }
        add_node(st.out, ita->second, itb->second, st.op, false);
    }

    // Verify all targets exist & count active non-start nodes via backward DCE
    std::vector<uint8_t> needed(static_cast<size_t>(fd.num_nodes), 0U);
    std::vector<int> stk;
    for (uint64_t tv : tset) {
        auto it = val_to_id.find(tv);
        if (it == val_to_id.end()) {
            out_active_ops = 999999;
            return fd;
        }
        if (!needed[static_cast<size_t>(it->second)]) {
            needed[static_cast<size_t>(it->second)] = 1U;
            stk.push_back(it->second);
        }
    }
    while (!stk.empty()) {
        int u = stk.back();
        stk.pop_back();
        if (fd.is_start[static_cast<size_t>(u)] || fd.any_defined_unit[static_cast<size_t>(u)]) continue;
        int a = fd.pred_a[static_cast<size_t>(u)];
        int b = fd.pred_b[static_cast<size_t>(u)];
        if (a >= 0 && !needed[static_cast<size_t>(a)]) { needed[static_cast<size_t>(a)] = 1U; stk.push_back(a); }
        if (b >= 0 && !needed[static_cast<size_t>(b)]) { needed[static_cast<size_t>(b)] = 1U; stk.push_back(b); }
    }
    int active_ops = 0;
    for (int u = 0; u < fd.num_nodes; ++u) {
        if (!fd.is_start[static_cast<size_t>(u)] && needed[static_cast<size_t>(u)]) ++active_ops;
    }
    out_active_ops = active_ops;
    return fd;
}

}  // namespace

// ---------------- Main Warm Iterative Cluster LNS Loop ----------------

SolveOutput solve_puzzle_warm(
    const Puzzle& puzzle,
    const std::vector<Instruction>& init_program,
    GpuHcubEngine& gpu,
    const SolverConfig& cfg) {
    auto t0 = Clock::now();
    std::mt19937_64 rng(cfg.seed);

    SolveOutput res;
    res.best_program = init_program;
    res.stats.id = puzzle.id;
    res.stats.num_targets = static_cast<int>(puzzle.targets.size());
    int max_b = 0;
    for (uint64_t t : puzzle.targets) max_b = std::max(max_b, bit_len64(t));
    res.stats.bits = max_b;

    VerifyDiag cur_diag = verify_program_exact(puzzle, res.best_program);
    if (!cur_diag.valid) {
        throw std::runtime_error("Initial warm program invalid for " + puzzle.id + ": " + cur_diag.error);
    }

    res.stats.head_ops = cur_diag.length;
    res.stats.head_peak = cur_diag.peak_live_regs;
    res.stats.head_peak_steps = cur_diag.peak_steps;

    const reg_sched::PuzzleSpec sched_spec = to_sched_spec(puzzle);

    // Phase 0: On high-pressure puzzles (pk >= 47), run one initial thorough compact_program
    // to see if cross-recipes can immediately soften peak_live / peak_steps at 0 extra ops!
    if (cfg.enable_reg_relief && cur_diag.peak_live_regs >= 47) {
        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Thorough;
        opts.target_registers = puzzle.registers;
        opts.allow_cross_recipes = true;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = true;
        opts.max_recomputations = 0;
        opts.time_budget_ms = 600.0;
        opts.seed = rng();
        opts.verify = true;
        auto cr = reg_sched::compact_program(sched_spec, to_sched_prog(res.best_program), opts);
        if (cr.feasible && cr.verified && cr.num_instructions <= cur_diag.length) {
            auto cand_prog = from_sched_prog(cr.program);
            VerifyDiag cd = verify_program_exact(puzzle, cand_prog);
            if (cd.valid && cd.peak_live_regs <= puzzle.registers) {
                bool better = (cd.length < cur_diag.length) ||
                              (cd.length == cur_diag.length && cd.peak_live_regs < cur_diag.peak_live_regs) ||
                              (cd.length == cur_diag.length && cd.peak_live_regs == cur_diag.peak_live_regs &&
                               cd.peak_steps < cur_diag.peak_steps);
                if (better) {
                    res.stats.init_compact_peak_drop = cur_diag.peak_live_regs - cd.peak_live_regs;
                    res.best_program = std::move(cand_prog);
                    cur_diag = std::move(cd);
                    if (cfg.verbose) {
                        std::printf("[%s] Phase0 compact: ops=%d pk=%d (psteps=%d)\n",
                                    puzzle.id.c_str(), cur_diag.length, cur_diag.peak_live_regs, cur_diag.peak_steps);
                        std::fflush(stdout);
                    }
                }
            }
        }
    }

    // Main Multi-Round Iterative Correlated Cluster LNS Loop
    std::unordered_set<uint64_t> tried_in_epoch;
    int round_idx = 0;

    while (elapsed_sec(t0) < cfg.time_budget_sec - 1.5) {
        ++round_idx;
        res.stats.rounds_completed = round_idx;

        SsaDag cur_dag = lift_program_to_ssa(puzzle, res.best_program, cur_diag);
        DagAnatomy an = analyze_dag_anatomy(puzzle, cur_dag);

        int cur_unique_ops = 0;
        {
            std::unordered_set<uint64_t> uvals;
            uvals.reserve(cur_dag.nodes.size() * 2U + 16U);
            for (const auto& nd : cur_dag.nodes) {
                if (nd.is_start) uvals.insert(nd.val);
            }
            for (const auto& nd : cur_dag.nodes) {
                if (!nd.is_start && uvals.insert(nd.val).second) ++cur_unique_ops;
            }
        }
        const int cur_recomp = std::max(0, cur_diag.length - cur_unique_ops);

        auto clusters = generate_correlated_clusters(cur_dag, an, cur_diag.peak_live_regs, rng);
        if (clusters.empty()) break;

        // Interleave cluster sizes k in {2,3,4,5,6,8} so no single size starves the others
        std::vector<TargetCluster> ordered;
        ordered.reserve(clusters.size());
        {
            std::array<std::vector<TargetCluster>, 9> by_k;
            for (auto& c : clusters) {
                if (tried_in_epoch.count(c.mask)) continue;
                by_k[static_cast<size_t>(c.k)].push_back(std::move(c));
            }
            static constexpr int kOrder[7] = {4, 3, 2, 1, 5, 6, 8};
            bool any = true;
            std::array<size_t, 9> ptr{};
            while (any) {
                any = false;
                for (int kk : kOrder) {
                    auto& v = by_k[static_cast<size_t>(kk)];
                    if (ptr[static_cast<size_t>(kk)] < v.size()) {
                        ordered.push_back(std::move(v[ptr[static_cast<size_t>(kk)]++]));
                        any = true;
                    }
                }
            }
        }

        if (ordered.empty()) {
            // Epoch exhausted: clear tabu and generate fresh randomized diverse clusters
            tried_in_epoch.clear();
            continue;
        }

        bool accepted_any = false;

        for (const auto& cl : ordered) {
            if (elapsed_sec(t0) >= cfg.time_budget_sec - 1.0) break;
            tried_in_epoch.insert(cl.mask);
            ++res.stats.clusters_tried;
            if (cl.k >= 0 && cl.k <= 8) ++res.stats.tried_by_k[static_cast<size_t>(cl.k)];

            // Build surviving base pool P_base = G \ excl(C)
            std::vector<uint64_t> P_base;
            P_base.reserve(cur_dag.nodes.size());
            for (int u = 0; u < static_cast<int>(cur_dag.nodes.size()); ++u) {
                if (cur_dag.nodes[static_cast<size_t>(u)].is_start) {
                    P_base.push_back(cur_dag.nodes[static_cast<size_t>(u)].val);
                } else {
                    uint64_t um = an.user_mask[static_cast<size_t>(u)];
                    bool is_excl = (um == 0ULL) || ((um & ~cl.mask) == 0ULL);
                    if (!is_excl) P_base.push_back(cur_dag.nodes[static_cast<size_t>(u)].val);
                }
            }

            std::vector<uint64_t> C_vals;
            C_vals.reserve(static_cast<size_t>(cl.k));
            for (int ti : cl.target_indices) {
                C_vals.push_back(an.unique_targets[static_cast<size_t>(ti)]);
            }

            // Allow delta_ops == 0 when peak_live >= 46 for register-relief decompression!
            bool allow_eq = cfg.enable_reg_relief && (cur_diag.peak_live_regs >= 46);
            int search_budget = allow_eq ? cl.freed_ops : (cl.freed_ops - 1);
            if (search_budget < cl.k) continue;

            std::unordered_set<uint64_t> P_base_set(P_base.begin(), P_base.end());
            auto warm_chains = extract_warm_cluster_chains(cur_dag, an, cl, P_base_set, puzzle.value_limit);
            auto sols = solve_cluster_hcub(P_base, C_vals, warm_chains, puzzle.value_limit, search_budget, gpu, cfg);
            if (sols.empty()) continue;

            // Evaluate candidate solutions through register-coupled scheduling!
            int relief_tested = 0;
            for (const auto& cs : sols) {
                int cand_active_ops = 0;
                reg_sched::FixedDag cand_fd = splice_cluster_to_fixed_dag(
                    puzzle, cur_dag, an, cl.mask, cs.steps, cand_active_ops);

                if (cand_active_ops > cur_unique_ops) continue;
                bool is_strict = (cand_active_ops < cur_unique_ops);
                if (!is_strict && !allow_eq) continue;
                if (!is_strict && (cl.peak_cut_freed == 0 || relief_tested >= 2)) continue;
                if (!is_strict) ++relief_tested;

                if (is_strict) ++res.stats.op_reducing_found;

                // Stage 1: Fast register-aware scheduling
                reg_sched::ScheduleOptions fopts;
                fopts.mode = reg_sched::Mode::Fast;
                fopts.target_registers = puzzle.registers;
                fopts.early_stop_at_target = is_strict && (cur_diag.peak_live_regs < 47);
                fopts.prune_dead_nodes = true;
                fopts.minimize_peak_strictly = !is_strict;
                fopts.max_recomputations = 0;
                fopts.time_budget_ms = is_strict ? 30.0 : 20.0;
                fopts.seed = rng();
                fopts.verify = true;

                auto sres = reg_sched::schedule_fixed_dag(sched_spec, cand_fd, fopts);

                // Stage 2a: Thorough fixed-DAG scheduling when strict win was blocked on pk47/pk48
                if (is_strict && !sres.feasible && cur_recomp == 0) {
                    reg_sched::ScheduleOptions tdopts;
                    tdopts.mode = reg_sched::Mode::Thorough;
                    tdopts.target_registers = puzzle.registers;
                    tdopts.early_stop_at_target = true;
                    tdopts.prune_dead_nodes = true;
                    tdopts.minimize_peak_strictly = false;
                    tdopts.max_recomputations = 0;
                    tdopts.time_budget_ms = 200.0;
                    tdopts.seed = rng();
                    tdopts.verify = true;
                    auto sres_td = reg_sched::schedule_fixed_dag(sched_spec, cand_fd, tdopts);
                    if (sres_td.feasible && sres_td.verified && sres_td.num_instructions < cur_diag.length) {
                        sres = std::move(sres_td);
                    }
                }

                // Stage 2b: Thorough cross-recipe ValueGraph scheduling (+ recomputation up to spare ops)
                if (is_strict && !sres.feasible) {
                    std::vector<uint64_t> val_set;
                    val_set.reserve(cand_fd.values.size());
                    for (uint64_t v : cand_fd.values) val_set.push_back(v);
                    std::sort(val_set.begin(), val_set.end());
                    val_set.erase(std::unique(val_set.begin(), val_set.end()), val_set.end());

                    reg_sched::ScheduleOptions topts;
                    topts.mode = reg_sched::Mode::Thorough;
                    topts.target_registers = puzzle.registers;
                    topts.early_stop_at_target = true;
                    topts.allow_cross_recipes = true;
                    topts.prune_dead_nodes = true;
                    topts.minimize_peak_strictly = false;
                    int spare = cur_diag.length - cand_active_ops - 1;
                    topts.max_recomputations = std::max(0, std::min(4, spare));
                    topts.time_budget_ms = 350.0;
                    topts.seed = rng();
                    topts.verify = true;

                    auto sres2 = reg_sched::schedule_value_set(sched_spec, val_set, topts);
                    if (sres2.feasible && sres2.verified && sres2.num_instructions < cur_diag.length) {
                        sres = std::move(sres2);
                    }
                } else if (!is_strict && cur_diag.peak_live_regs == 48 &&
                           (!sres.feasible || sres.peak_registers >= 48)) {
                    // For pk48 relief moves, try fast cross-recipe ValueGraph to see if peak drops 48 -> 47!
                    std::vector<uint64_t> val_set = cand_fd.values;
                    std::sort(val_set.begin(), val_set.end());
                    val_set.erase(std::unique(val_set.begin(), val_set.end()), val_set.end());

                    reg_sched::ScheduleOptions ropts;
                    ropts.mode = reg_sched::Mode::Fast;
                    ropts.target_registers = puzzle.registers;
                    ropts.early_stop_at_target = false;
                    ropts.allow_cross_recipes = true;
                    ropts.prune_dead_nodes = true;
                    ropts.minimize_peak_strictly = true;
                    ropts.max_recomputations = 0;
                    ropts.time_budget_ms = 40.0;
                    ropts.seed = rng();
                    ropts.verify = true;

                    auto sres2 = reg_sched::schedule_value_set(sched_spec, val_set, ropts);
                    if (sres2.feasible && sres2.verified && sres2.num_instructions <= cur_diag.length &&
                        sres2.peak_registers < sres.peak_registers) {
                        sres = std::move(sres2);
                    }
                }

                if (!sres.feasible || !sres.verified) {
                    if (is_strict) ++res.stats.reg_sched_rejected;
                    continue;
                }

                auto cand_prog = from_sched_prog(sres.program);
                VerifyDiag cd = verify_program_exact(puzzle, cand_prog);
                if (!cd.valid || cd.peak_live_regs > puzzle.registers) {
                    if (is_strict) ++res.stats.reg_sched_rejected;
                    continue;
                }

                if (cd.length < cur_diag.length) {
                    int delta = cur_diag.length - cd.length;
                    res.best_program = std::move(cand_prog);
                    cur_diag = std::move(cd);
                    ++res.stats.reg_sched_accepted;
                    if (cl.k >= 0 && cl.k <= 8) ++res.stats.accepted_by_k[static_cast<size_t>(cl.k)];
                    if (cs.used_hcub_bridge) ++res.stats.hcub_bridge_hits;
                    else ++res.stats.single_target_hits;
                    tried_in_epoch.clear();
                    accepted_any = true;
                    if (cfg.verbose) {
                        std::printf("[%s] +%5.1fs ACCEPT k=%d (-%d ops -> %d, pk=%d psteps=%d, %s)\n",
                                    puzzle.id.c_str(), elapsed_sec(t0), cl.k, delta,
                                    cur_diag.length, cur_diag.peak_live_regs, cur_diag.peak_steps,
                                    cs.used_hcub_bridge ? "hcub_bridge" : "single_chain");
                        std::fflush(stdout);
                    }
                    break;
                } else if (cd.length == cur_diag.length && allow_eq) {
                    bool relief_win = (cd.peak_live_regs < cur_diag.peak_live_regs) ||
                                      (cd.peak_live_regs == cur_diag.peak_live_regs &&
                                       cd.peak_steps < cur_diag.peak_steps);
                    if (relief_win) {
                        int old_pk = cur_diag.peak_live_regs;
                        int old_ps = cur_diag.peak_steps;
                        res.best_program = std::move(cand_prog);
                        cur_diag = std::move(cd);
                        ++res.stats.reg_relief_accepted;
                        tried_in_epoch.clear();
                        accepted_any = true;
                        if (cfg.verbose) {
                            std::printf("[%s] +%5.1fs REG-RELIEF k=%d (ops=%d, pk %d->%d, psteps %d->%d)\n",
                                        puzzle.id.c_str(), elapsed_sec(t0), cl.k, cur_diag.length,
                                        old_pk, cur_diag.peak_live_regs, old_ps, cur_diag.peak_steps);
                            std::fflush(stdout);
                        }
                        break;
                    }
                }
            }
            if (accepted_any) break;  // Rebuild DAG anatomy immediately on accepted move
        }
    }

    // Final independent verification
    VerifyDiag final_diag = verify_program_exact(puzzle, res.best_program);
    if (!final_diag.valid || final_diag.length > res.stats.head_ops) {
        // Strict non-worsening safety guardrail
        res.best_program = init_program;
        final_diag = verify_program_exact(puzzle, res.best_program);
    }

    res.stats.final_ops = final_diag.length;
    res.stats.final_peak = final_diag.peak_live_regs;
    res.stats.final_peak_steps = final_diag.peak_steps;
    res.stats.delta_ops = final_diag.length - res.stats.head_ops;
    res.stats.delta_peak = final_diag.peak_live_regs - res.stats.head_peak;
    res.stats.wall_sec = elapsed_sec(t0);
    return res;
}

}  // namespace hcub_slp
