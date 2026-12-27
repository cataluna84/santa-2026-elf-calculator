#pragma once

// Clean-room C++20 Value-DAG representation, Mode 2B DCE-First Backward Pruning,
// Multi-Target Rip Operators (hub_cluster, worst_cone_cluster, macro_suffix),
// and exact <=48-register DAG packer (via reg_sched + santa2026::verify_program).

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "reg_sched.hpp"
#include "sm_arith.hpp"
#include "verifier.hpp"

namespace sm_hub {

enum class RipKind : uint8_t {
    HubCluster = 0U,
    WorstCone = 1U,
    MacroSuffix = 2U
};

inline const char* rip_kind_name(RipKind k) noexcept {
    switch (k) {
        case RipKind::HubCluster: return "hub_cluster";
        case RipKind::WorstCone: return "worst_cone";
        case RipKind::MacroSuffix: return "macro_suffix";
    }
    return "unknown";
}

struct DagNode {
    uint64_t val = 0ULL;
    bool is_start = false;
    bool is_target = false;
    int pred_a = -1;
    int pred_b = -1;
    uint8_t op = OP_ADD;
    bool any_unit = false;
    int target_idx = -1;       // index into ValueDag::missing_targets, or -1
    uint64_t desc_mask = 0ULL; // bitmask of missing_targets depending on this node
    int out_deg = 0;
};

struct ValueDag {
    int num_starts = 0;
    int num_regs = 48;
    uint64_t limit = 0ULL;
    std::vector<int> start_node_ids;        // start reg k -> node id
    std::vector<uint64_t> missing_targets;  // unique non-start targets (size <= 64)
    std::vector<int> target_node_id;        // target_idx -> node id
    std::vector<int> target_excl_ops;       // exact exclusive ops per missing target
    std::vector<DagNode> nodes;             // topological order: 0..num_starts-1 are starts

    int num_ops() const noexcept {
        return static_cast<int>(nodes.size()) - num_starts;
    }

    int num_missing_targets() const noexcept {
        return static_cast<int>(missing_targets.size());
    }

    // Count ops freed if all targets in `rip_mask` are removed and backward DCE is run.
    int count_freed_ops(uint64_t rip_mask) const noexcept {
        const uint64_t keep_mask = ~rip_mask;
        int freed = 0;
        for (int u = num_starts; u < static_cast<int>(nodes.size()); ++u) {
            if ((nodes[static_cast<std::size_t>(u)].desc_mask & keep_mask) == 0ULL) {
                ++freed;
            }
        }
        return freed;
    }
};

struct KeptDag {
    int num_starts = 0;
    int freed_ops = 0;
    uint64_t rip_mask = 0ULL;
    std::vector<int> start_node_ids;
    std::vector<DagNode> nodes;          // compact kept nodes in topological order
    std::vector<uint64_t> kept_values;   // sorted unique values in KeptDag
    std::vector<int> value_fanout;       // fanout/utility aligned with kept_values
    std::vector<uint64_t> ripped_targets;

    int num_ops() const noexcept {
        return static_cast<int>(nodes.size()) - num_starts;
    }
};

// Parse a straight-line verified program into a clean, CSE'd, DCE'd SSA ValueDag.
inline bool build_value_dag(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& program,
    ValueDag& dag_out) {
    dag_out = ValueDag{};
    dag_out.num_regs = puzzle.registers;
    dag_out.limit = static_cast<uint64_t>(puzzle.value_limit);
    const int R = puzzle.registers;
    const uint64_t L = dag_out.limit;
    const int nS = static_cast<int>(puzzle.starting_values.size());

    // Build deduplicated start set & missing target list
    std::unordered_set<uint64_t> start_set;
    for (int i = 0; i < nS; ++i) {
        start_set.insert(static_cast<uint64_t>(puzzle.starting_values[static_cast<std::size_t>(i)]));
    }

    std::unordered_map<uint64_t, int> t_to_idx;
    std::vector<uint64_t> missing_t;
    for (int64_t tv_s : puzzle.targets) {
        const uint64_t tv = static_cast<uint64_t>(tv_s);
        if (start_set.count(tv) != 0U) continue;
        if (t_to_idx.find(tv) == t_to_idx.end()) {
            t_to_idx[tv] = static_cast<int>(missing_t.size());
            missing_t.push_back(tv);
        }
    }
    if (missing_t.size() > 64U) return false;
    dag_out.missing_targets = missing_t;

    // Replay program with exact SSA CSE
    std::vector<DagNode> raw_nodes;
    raw_nodes.reserve(static_cast<std::size_t>(nS) + program.size());
    std::unordered_map<uint64_t, int> val_to_node;
    val_to_node.reserve(static_cast<std::size_t>(nS) + program.size() * 2U + 16U);

    std::array<int, santa2026::kMaxRegisters> cur_node{};
    cur_node.fill(-1);
    std::array<uint64_t, santa2026::kMaxRegisters> cur_val{};
    cur_val.fill(0ULL);

    std::vector<int> raw_start_ids(static_cast<std::size_t>(nS), -1);
    for (int i = 0; i < nS; ++i) {
        const uint64_t v = static_cast<uint64_t>(puzzle.starting_values[static_cast<std::size_t>(i)]);
        DagNode nd{};
        nd.val = v;
        nd.is_start = true;
        const int nid = static_cast<int>(raw_nodes.size());
        raw_nodes.push_back(nd);
        raw_start_ids[static_cast<std::size_t>(i)] = nid;
        cur_node[static_cast<std::size_t>(i)] = nid;
        cur_val[static_cast<std::size_t>(i)] = v;
        if (val_to_node.find(v) == val_to_node.end()) {
            val_to_node[v] = nid;
        }
    }

    for (const auto& ins : program) {
        if (ins.i < 0 || ins.i >= R || ins.j < 0 || ins.j >= R || ins.d < 0 || ins.d >= R) {
            return false;
        }
        const int na = cur_node[static_cast<std::size_t>(ins.i)];
        const int nb = cur_node[static_cast<std::size_t>(ins.j)];
        if (na < 0 || nb < 0) return false;

        const uint8_t opc = char_to_op(ins.op);
        uint64_t out = 0ULL;
        if (!eval_op(opc, cur_val[static_cast<std::size_t>(ins.i)],
                     cur_val[static_cast<std::size_t>(ins.j)], L, out)) {
            return false;
        }

        auto it = val_to_node.find(out);
        if (it != val_to_node.end()) {
            cur_node[static_cast<std::size_t>(ins.d)] = it->second;
            cur_val[static_cast<std::size_t>(ins.d)] = out;
        } else {
            DagNode nd{};
            nd.val = out;
            nd.is_start = false;
            const bool is_unit = (out == 1ULL && opc == OP_DIV && na == nb);
            nd.pred_a = is_unit ? -1 : na;
            nd.pred_b = is_unit ? -1 : nb;
            nd.op = opc;
            nd.any_unit = is_unit;
            auto tit = t_to_idx.find(out);
            if (tit != t_to_idx.end()) {
                nd.is_target = true;
                nd.target_idx = tit->second;
            }
            const int nid = static_cast<int>(raw_nodes.size());
            raw_nodes.push_back(nd);
            val_to_node[out] = nid;
            cur_node[static_cast<std::size_t>(ins.d)] = nid;
            cur_val[static_cast<std::size_t>(ins.d)] = out;
        }
    }

    // Verify all missing targets were produced and run backward DCE
    const int n_raw = static_cast<int>(raw_nodes.size());
    std::vector<uint8_t> alive(static_cast<std::size_t>(n_raw), 0U);
    for (int i = 0; i < nS; ++i) alive[static_cast<std::size_t>(i)] = 1U;

    for (uint64_t tv : missing_t) {
        auto it = val_to_node.find(tv);
        if (it == val_to_node.end()) return false;
        std::vector<int> st;
        st.push_back(it->second);
        while (!st.empty()) {
            const int u = st.back();
            st.pop_back();
            if (u < 0 || alive[static_cast<std::size_t>(u)]) continue;
            alive[static_cast<std::size_t>(u)] = 1U;
            const DagNode& nd = raw_nodes[static_cast<std::size_t>(u)];
            if (!nd.is_start && !nd.any_unit) {
                st.push_back(nd.pred_a);
                st.push_back(nd.pred_b);
            }
        }
    }

    // Compact live nodes preserving topological order
    std::vector<int> old_to_new(static_cast<std::size_t>(n_raw), -1);
    dag_out.num_starts = nS;
    dag_out.start_node_ids.resize(static_cast<std::size_t>(nS), -1);
    dag_out.nodes.reserve(static_cast<std::size_t>(n_raw));

    for (int u = 0; u < n_raw; ++u) {
        if (!alive[static_cast<std::size_t>(u)]) continue;
        const int nid = static_cast<int>(dag_out.nodes.size());
        old_to_new[static_cast<std::size_t>(u)] = nid;
        DagNode nd = raw_nodes[static_cast<std::size_t>(u)];
        if (!nd.is_start && !nd.any_unit) {
            nd.pred_a = old_to_new[static_cast<std::size_t>(nd.pred_a)];
            nd.pred_b = old_to_new[static_cast<std::size_t>(nd.pred_b)];
        }
        nd.desc_mask = 0ULL;
        nd.out_deg = 0;
        dag_out.nodes.push_back(nd);
    }
    for (int i = 0; i < nS; ++i) {
        dag_out.start_node_ids[static_cast<std::size_t>(i)] = old_to_new[static_cast<std::size_t>(raw_start_ids[static_cast<std::size_t>(i)])];
    }

    // Compute exact desc_mask & out_deg via reverse topological pass
    const int N = static_cast<int>(dag_out.nodes.size());
    dag_out.target_node_id.assign(missing_t.size(), -1);
    for (int u = 0; u < N; ++u) {
        auto& nd = dag_out.nodes[static_cast<std::size_t>(u)];
        if (nd.target_idx >= 0) {
            dag_out.target_node_id[static_cast<std::size_t>(nd.target_idx)] = u;
            nd.desc_mask |= (uint64_t{1} << static_cast<unsigned>(nd.target_idx));
        }
    }
    for (int u = N - 1; u >= nS; --u) {
        const auto& nd = dag_out.nodes[static_cast<std::size_t>(u)];
        if (!nd.any_unit) {
            if (nd.pred_a >= 0) {
                dag_out.nodes[static_cast<std::size_t>(nd.pred_a)].desc_mask |= nd.desc_mask;
                dag_out.nodes[static_cast<std::size_t>(nd.pred_a)].out_deg += 1;
            }
            if (nd.pred_b >= 0 && nd.pred_b != nd.pred_a) {
                dag_out.nodes[static_cast<std::size_t>(nd.pred_b)].desc_mask |= nd.desc_mask;
                dag_out.nodes[static_cast<std::size_t>(nd.pred_b)].out_deg += 1;
            }
        }
    }

    // Exact exclusive ops per missing target
    dag_out.target_excl_ops.assign(missing_t.size(), 0);
    for (int u = nS; u < N; ++u) {
        const uint64_t m = dag_out.nodes[static_cast<std::size_t>(u)].desc_mask;
        if (m != 0ULL && (m & (m - 1ULL)) == 0ULL) {
            const int tidx = std::countr_zero(m);
            dag_out.target_excl_ops[static_cast<std::size_t>(tidx)] += 1;
        }
    }

    return true;
}

// Mode 2B DCE-First Rip: remove all targets in `rip_mask`, keep ONLY ops needed by remaining targets.
inline KeptDag dce_rip_targets(const ValueDag& dag, uint64_t rip_mask) {
    KeptDag out{};
    out.num_starts = dag.num_starts;
    out.rip_mask = rip_mask;

    const int N = static_cast<int>(dag.nodes.size());
    const uint64_t keep_mask = ~rip_mask;

    std::vector<int> old_to_new(static_cast<std::size_t>(N), -1);
    out.nodes.reserve(static_cast<std::size_t>(N));

    for (int u = 0; u < N; ++u) {
        const auto& nd = dag.nodes[static_cast<std::size_t>(u)];
        const bool keep = nd.is_start || ((nd.desc_mask & keep_mask) != 0ULL);
        if (!keep) continue;
        const int nid = static_cast<int>(out.nodes.size());
        old_to_new[static_cast<std::size_t>(u)] = nid;
        DagNode cp = nd;
        if (!cp.is_start && !cp.any_unit) {
            cp.pred_a = old_to_new[static_cast<std::size_t>(cp.pred_a)];
            cp.pred_b = old_to_new[static_cast<std::size_t>(cp.pred_b)];
        }
        cp.desc_mask &= keep_mask;
        out.nodes.push_back(cp);
    }

    out.start_node_ids.resize(static_cast<std::size_t>(dag.num_starts), -1);
    for (int i = 0; i < dag.num_starts; ++i) {
        out.start_node_ids[static_cast<std::size_t>(i)] =
            old_to_new[static_cast<std::size_t>(dag.start_node_ids[static_cast<std::size_t>(i)])];
    }

    out.freed_ops = dag.num_ops() - out.num_ops();

    // Collect deduplicated kept values + their fanout/importance
    std::unordered_map<uint64_t, int> vmap;
    vmap.reserve(out.nodes.size() * 2U + 16U);
    for (const auto& nd : out.nodes) {
        const int imp = nd.out_deg + (nd.is_start ? 4 : 0) + (nd.is_target ? 2 : 0);
        auto it = vmap.find(nd.val);
        if (it == vmap.end()) {
            vmap[nd.val] = imp;
        } else {
            it->second = std::max(it->second, imp);
        }
    }
    out.kept_values.reserve(vmap.size());
    for (const auto& kv : vmap) out.kept_values.push_back(kv.first);
    std::sort(out.kept_values.begin(), out.kept_values.end());
    out.value_fanout.resize(out.kept_values.size(), 0);
    for (std::size_t i = 0U; i < out.kept_values.size(); ++i) {
        out.value_fanout[i] = vmap[out.kept_values[i]];
    }

    // Collect ripped targets
    const int nt = dag.num_missing_targets();
    for (int ti = 0; ti < nt; ++ti) {
        if ((rip_mask & (uint64_t{1} << static_cast<unsigned>(ti))) != 0ULL) {
            out.ripped_targets.push_back(dag.missing_targets[static_cast<std::size_t>(ti)]);
        }
    }

    return out;
}

// Pack KeptDag + extra_steps into a strictly verified <=R register program via reg_sched.
inline bool pack_dag_with_steps(
    const santa2026::Puzzle& puzzle,
    const KeptDag& kept,
    const std::vector<OpStep>& extra_steps,
    uint64_t seed,
    std::vector<santa2026::Instruction>& prog_out,
    santa2026::VerifyResult& vr_out,
    bool allow_thorough_fallback = true) {
    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    std::unordered_set<uint64_t> tset;
    for (int64_t tv : puzzle.targets) tset.insert(static_cast<uint64_t>(tv));

    reg_sched::FixedDag fd{};
    fd.start_node_ids = kept.start_node_ids;
    std::unordered_map<uint64_t, int> val_to_node;
    val_to_node.reserve((kept.nodes.size() + extra_steps.size()) * 2U + 16U);

    for (const auto& nd : kept.nodes) {
        const int nid = fd.num_nodes++;
        fd.values.push_back(nd.val);
        fd.is_start.push_back(nd.is_start);
        fd.is_target.push_back(tset.count(nd.val) != 0U);
        fd.pred_a.push_back(nd.pred_a);
        fd.pred_b.push_back(nd.pred_b);
        fd.op.push_back(static_cast<reg_sched::Op>(nd.op));
        fd.any_defined_unit.push_back(nd.any_unit);
        if (val_to_node.find(nd.val) == val_to_node.end()) {
            val_to_node[nd.val] = nid;
        }
    }

    for (const auto& st : extra_steps) {
        if (val_to_node.find(st.out) != val_to_node.end()) continue;
        auto ita = val_to_node.find(st.a);
        auto itb = val_to_node.find(st.b);
        if (ita == val_to_node.end() || itb == val_to_node.end()) return false;
        uint64_t chk = 0ULL;
        if (!eval_op(st.op, st.a, st.b, L, chk) || chk != st.out) return false;

        const int nid = fd.num_nodes++;
        const bool is_unit = (st.out == 1ULL && st.op == OP_DIV && ita->second == itb->second);
        fd.values.push_back(st.out);
        fd.is_start.push_back(false);
        fd.is_target.push_back(tset.count(st.out) != 0U);
        fd.pred_a.push_back(is_unit ? -1 : ita->second);
        fd.pred_b.push_back(is_unit ? -1 : itb->second);
        fd.op.push_back(static_cast<reg_sched::Op>(st.op));
        fd.any_defined_unit.push_back(is_unit);
        val_to_node[st.out] = nid;
    }

    // Ensure every puzzle target exists in val_to_node before paying reg_sched cost
    for (uint64_t tv : tset) {
        if (val_to_node.find(tv) == val_to_node.end()) return false;
    }

    reg_sched::PuzzleSpec spec{};
    for (int64_t v : puzzle.starting_values) spec.starting_values.push_back(static_cast<uint64_t>(v));
    for (int64_t t : puzzle.targets) spec.targets.push_back(static_cast<uint64_t>(t));
    spec.value_limit = L;
    spec.num_registers = R;

    auto try_pack = [&](reg_sched::Mode mode, double ms, bool min_peak) -> bool {
        reg_sched::ScheduleOptions opts{};
        opts.mode = mode;
        opts.target_registers = R;
        opts.early_stop_at_target = false;
        opts.allow_cross_recipes = true;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = min_peak;
        opts.max_recomputations = 0;
        opts.time_budget_ms = ms;
        opts.seed = seed;

        auto sr = reg_sched::schedule_fixed_dag(spec, fd, opts);
        if (!sr.feasible || !sr.verified || sr.program.empty()) return false;

        std::vector<santa2026::Instruction> cand;
        cand.reserve(sr.program.size());
        for (const auto& ins : sr.program) {
            cand.push_back(santa2026::Instruction{
                reg_sched::op_to_char(ins.op),
                static_cast<int>(ins.i),
                static_cast<int>(ins.j),
                static_cast<int>(ins.d)});
        }
        santa2026::VerifyResult vr = santa2026::verify_program(puzzle, cand, true);
        if (vr.valid && vr.peak_live_regs <= R) {
            prog_out = std::move(cand);
            vr_out = vr;
            return true;
        }
        return false;
    };

    if (try_pack(reg_sched::Mode::Fast, 45.0, false)) return true;
    if (allow_thorough_fallback && try_pack(reg_sched::Mode::Thorough, 150.0, true)) return true;
    return false;
}

// ============================================================================
// Three Complementary Multi-Target Rip Operators
// ============================================================================

struct RipProposal {
    RipKind kind = RipKind::HubCluster;
    uint64_t rip_mask = 0ULL;
    int rip_count = 0;
    int freed_ops = 0;
};

// Rip 1: Hub-Cluster (3..10 targets feeding from a shared hub or sibling hub pair)
inline bool propose_hub_cluster_rip(
    const ValueDag& dag,
    std::mt19937_64& rng,
    RipProposal& out) {
    struct Cand {
        uint64_t mask = 0ULL;
        int nt = 0;
        int freed = 0;
        double score = 0.0;
    };

    const int N = static_cast<int>(dag.nodes.size());
    std::unordered_set<uint64_t> seen;
    std::vector<Cand> cands;
    cands.reserve(128U);

    // Single hubs feeding 3..10 targets
    std::vector<uint64_t> small_hubs;
    for (int u = dag.num_starts; u < N; ++u) {
        const uint64_t m = dag.nodes[static_cast<std::size_t>(u)].desc_mask;
        const int cnt = std::popcount(m);
        if (cnt >= 3 && cnt <= 10 && seen.insert(m).second) {
            const int fr = dag.count_freed_ops(m);
            if (fr >= cnt + 2) {
                const double sc = static_cast<double>(fr) / static_cast<double>(cnt) + 0.04 * static_cast<double>(cnt);
                cands.push_back(Cand{m, cnt, fr, sc});
            }
        }
        if (cnt >= 2 && cnt <= 5) {
            small_hubs.push_back(m);
        }
    }

    // Sibling hub pairs whose union has 4..10 targets (for cross-hub re-merging!)
    std::sort(small_hubs.begin(), small_hubs.end());
    small_hubs.erase(std::unique(small_hubs.begin(), small_hubs.end()), small_hubs.end());
    const int ns = static_cast<int>(small_hubs.size());
    const int max_pairs = std::min(ns, 24);
    for (int i = 0; i < max_pairs; ++i) {
        for (int j = i + 1; j < max_pairs; ++j) {
            const uint64_t u_mask = small_hubs[static_cast<std::size_t>(i)] | small_hubs[static_cast<std::size_t>(j)];
            const int cnt = std::popcount(u_mask);
            if (cnt >= 4 && cnt <= 10 && seen.insert(u_mask).second) {
                const int fr = dag.count_freed_ops(u_mask);
                if (fr >= cnt + 3) {
                    const double sc = static_cast<double>(fr) / static_cast<double>(cnt) + 0.03 * static_cast<double>(cnt);
                    cands.push_back(Cand{u_mask, cnt, fr, sc});
                }
            }
        }
    }

    if (cands.empty()) return false;

    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return a.score > b.score;
    });

    // Weighted sample from top-16 hub clusters so LNS explores all strong hubs cleanly
    const int pool_sz = std::min<int>(static_cast<int>(cands.size()), 16);
    std::vector<double> weights(static_cast<std::size_t>(pool_sz));
    for (int i = 0; i < pool_sz; ++i) {
        weights[static_cast<std::size_t>(i)] = std::exp(1.2 * (cands[static_cast<std::size_t>(i)].score - cands[0].score));
    }
    std::discrete_distribution<int> dist(weights.begin(), weights.end());
    const int pick = dist(rng);

    out.kind = RipKind::HubCluster;
    out.rip_mask = cands[static_cast<std::size_t>(pick)].mask;
    out.rip_count = cands[static_cast<std::size_t>(pick)].nt;
    out.freed_ops = cands[static_cast<std::size_t>(pick)].freed;
    return true;
}

// Rip 2: Worst-Cone Cluster (4..8 targets with highest exclusive ops + algebraic affinity)
inline bool propose_worst_cone_rip(
    const ValueDag& dag,
    std::mt19937_64& rng,
    RipProposal& out) {
    const int nt = dag.num_missing_targets();
    if (nt < 2) return false;

    const int min_k = std::min(4, nt);
    const int max_k = std::min(8, nt);
    std::uniform_int_distribution<int> k_dist(min_k, max_k);
    const int target_k = k_dist(rng);

    // Seed target weighted by (excl_ops + 0.5)^2
    std::vector<double> seed_w(static_cast<std::size_t>(nt), 0.1);
    for (int i = 0; i < nt; ++i) {
        const double ex = static_cast<double>(dag.target_excl_ops[static_cast<std::size_t>(i)]);
        seed_w[static_cast<std::size_t>(i)] = (ex + 0.5) * (ex + 0.5);
    }
    std::discrete_distribution<int> seed_dist(seed_w.begin(), seed_w.end());
    const int first = seed_dist(rng);

    uint64_t mask = (uint64_t{1} << static_cast<unsigned>(first));
    std::vector<int> chosen{first};

    const bool use_algebraic_grow = ((rng() & 1ULL) == 0ULL);
    std::uniform_real_distribution<double> jit(0.0, 1.2);

    while (static_cast<int>(chosen.size()) < target_k) {
        const int cur_freed = dag.count_freed_ops(mask);
        int best_t = -1;
        double best_sc = -1e18;

        for (int ti = 0; ti < nt; ++ti) {
            const uint64_t bit = (uint64_t{1} << static_cast<unsigned>(ti));
            if ((mask & bit) != 0ULL) continue;

            const int new_freed = dag.count_freed_ops(mask | bit);
            const int marg_freed = new_freed - cur_freed;
            double sc = 1.6 * static_cast<double>(marg_freed) +
                        0.8 * static_cast<double>(dag.target_excl_ops[static_cast<std::size_t>(ti)]);

            if (use_algebraic_grow) {
                const uint64_t tv = dag.missing_targets[static_cast<std::size_t>(ti)];
                double alg_bonus = 0.0;
                for (int ci : chosen) {
                    const uint64_t cv = dag.missing_targets[static_cast<std::size_t>(ci)];
                    const uint64_t g = u64_gcd(tv, cv);
                    if (g >= 8ULL) {
                        alg_bonus = std::max(alg_bonus, 0.55 * static_cast<double>(bit_len(g)));
                    }
                    const uint64_t hi = std::max(tv, cv);
                    const uint64_t lo = std::min(tv, cv);
                    if (lo > 0ULL) {
                        const uint64_t rem = hi % lo;
                        const uint64_t rmin = std::min(rem, lo - rem);
                        if (rmin == 0ULL || bit_len(rmin) <= 14) {
                            alg_bonus = std::max(alg_bonus, 3.0);
                        }
                        const uint64_t diff = hi - lo;
                        if (diff > 0ULL && bit_len(diff) + 12 <= bit_len(hi)) {
                            alg_bonus = std::max(alg_bonus, 2.5);
                        }
                    }
                }
                sc += alg_bonus;
            }

            sc += jit(rng);
            if (sc > best_sc) {
                best_sc = sc;
                best_t = ti;
            }
        }
        if (best_t < 0) break;
        mask |= (uint64_t{1} << static_cast<unsigned>(best_t));
        chosen.push_back(best_t);
    }

    const int freed = dag.count_freed_ops(mask);
    if (freed < static_cast<int>(chosen.size()) + 1) return false;

    out.kind = RipKind::WorstCone;
    out.rip_mask = mask;
    out.rip_count = static_cast<int>(chosen.size());
    out.freed_ops = freed;
    return true;
}

// Rip 3: Macro-Suffix (keep first 45%..75% of program, rip remaining 25%..55% tail targets + Mode 2B DCE-First)
inline bool propose_macro_suffix_rip(
    const ValueDag& dag,
    std::mt19937_64& rng,
    RipProposal& out) {
    const int n_ops = dag.num_ops();
    const int nt = dag.num_missing_targets();
    if (n_ops < 12 || nt < 4) return false;

    // Choose keep fraction in {0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75}
    static constexpr std::array<double, 7> kFracs = {0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75};
    std::uniform_int_distribution<int> f_dist(0, static_cast<int>(kFracs.size()) - 1);
    const double frac = kFracs[static_cast<std::size_t>(f_dist(rng))];

    const int cut_node = dag.num_starts + std::clamp(static_cast<int>(std::round(frac * static_cast<double>(n_ops))), 1, n_ops - 1);

    uint64_t mask = 0ULL;
    int cnt = 0;
    for (int ti = 0; ti < nt; ++ti) {
        const int tnode = dag.target_node_id[static_cast<std::size_t>(ti)];
        if (tnode >= cut_node) {
            mask |= (uint64_t{1} << static_cast<unsigned>(ti));
            ++cnt;
        }
    }

    // Ensure non-empty tail and reasonable target count (3..18 targets)
    if (cnt < 3) {
        // Fallback: take the last 6 targets by topological order
        std::vector<std::pair<int, int>> order;
        order.reserve(static_cast<std::size_t>(nt));
        for (int ti = 0; ti < nt; ++ti) {
            order.push_back({dag.target_node_id[static_cast<std::size_t>(ti)], ti});
        }
        std::sort(order.begin(), order.end());
        mask = 0ULL;
        cnt = 0;
        const int take = std::min(nt, std::max(4, nt / 3));
        for (int k = nt - take; k < nt; ++k) {
            mask |= (uint64_t{1} << static_cast<unsigned>(order[static_cast<std::size_t>(k)].second));
            ++cnt;
        }
    } else if (cnt > 16) {
        // Trim to the latest 16 targets so beam search remains blazingly fast
        std::vector<std::pair<int, int>> order;
        for (int ti = 0; ti < nt; ++ti) {
            if ((mask & (uint64_t{1} << static_cast<unsigned>(ti))) != 0ULL) {
                order.push_back({dag.target_node_id[static_cast<std::size_t>(ti)], ti});
            }
        }
        std::sort(order.begin(), order.end());
        mask = 0ULL;
        cnt = 0;
        for (int k = static_cast<int>(order.size()) - 16; k < static_cast<int>(order.size()); ++k) {
            mask |= (uint64_t{1} << static_cast<unsigned>(order[static_cast<std::size_t>(k)].second));
            ++cnt;
        }
    }

    const int freed = dag.count_freed_ops(mask);
    if (freed < cnt + 2) return false;

    out.kind = RipKind::MacroSuffix;
    out.rip_mask = mask;
    out.rip_count = cnt;
    out.freed_ops = freed;
    return true;
}

}  // namespace sm_hub
