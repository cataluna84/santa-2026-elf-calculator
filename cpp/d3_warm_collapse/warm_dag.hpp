#pragma once

#include "../scheduler/reg_sched.hpp"
#include "d3_table.hpp"
#include "exact_verify.hpp"
#include "types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace d3wc {

inline reg_sched::Op to_rs_op(Op op) noexcept {
    switch (op) {
        case Op::Add: return reg_sched::Op::Add;
        case Op::Sub: return reg_sched::Op::Sub;
        case Op::Mul: return reg_sched::Op::Mul;
        case Op::Div: return reg_sched::Op::Div;
    }
    return reg_sched::Op::Add;
}

inline Op from_rs_op(reg_sched::Op op) noexcept {
    switch (op) {
        case reg_sched::Op::Add: return Op::Add;
        case reg_sched::Op::Sub: return Op::Sub;
        case reg_sched::Op::Mul: return Op::Mul;
        case reg_sched::Op::Div: return Op::Div;
    }
    return Op::Add;
}

inline reg_sched::PuzzleSpec to_rs_spec(const Puzzle& p) {
    reg_sched::PuzzleSpec sp;
    sp.starting_values = p.starting_values;
    sp.targets = p.targets;
    sp.value_limit = p.value_limit;
    sp.num_registers = p.registers;
    return sp;
}

inline std::vector<Instruction> from_rs_prog(const std::vector<reg_sched::Instruction>& rs_prog) {
    std::vector<Instruction> out;
    out.reserve(rs_prog.size());
    for (const auto& ins : rs_prog) {
        out.push_back({from_rs_op(ins.op), static_cast<int>(ins.i), static_cast<int>(ins.j), static_cast<int>(ins.d)});
    }
    return out;
}

// SSA instruction DAG lifted from an incumbent valid program.
struct WarmDag {
    int n_starts = 0;
    int num_nodes = 0;  // n_starts + prog.size()
    uint64_t value_limit = 0;
    int registers = 48;

    std::vector<uint64_t> vals;
    std::vector<int> pred_a;          // -1 for start
    std::vector<int> pred_b;          // -1 for start
    std::vector<Op> op;
    std::vector<uint8_t> is_start;
    std::vector<uint8_t> is_target_val;
    std::vector<std::vector<int>> consumers;
    std::vector<int> depth;
    std::unordered_map<uint64_t, int> val_count;
    std::unordered_set<uint64_t> target_set;

    // For each instruction step t in [0, prog.size()), live SSA node IDs right before step t executes.
    std::vector<std::vector<int>> live_before_step;

    bool build(const Puzzle& p, const std::vector<Instruction>& prog) {
        n_starts = static_cast<int>(p.starting_values.size());
        const int n_ops = static_cast<int>(prog.size());
        num_nodes = n_starts + n_ops;
        value_limit = p.value_limit;
        registers = p.registers;

        vals.assign(static_cast<std::size_t>(num_nodes), 0ULL);
        pred_a.assign(static_cast<std::size_t>(num_nodes), -1);
        pred_b.assign(static_cast<std::size_t>(num_nodes), -1);
        op.assign(static_cast<std::size_t>(num_nodes), Op::Add);
        is_start.assign(static_cast<std::size_t>(num_nodes), 0);
        is_target_val.assign(static_cast<std::size_t>(num_nodes), 0);
        consumers.assign(static_cast<std::size_t>(num_nodes), {});
        depth.assign(static_cast<std::size_t>(num_nodes), 0);
        val_count.clear();
        val_count.reserve(static_cast<std::size_t>(num_nodes) * 2 + 16);
        target_set.clear();
        target_set.insert(p.targets.begin(), p.targets.end());

        std::array<int, kMaxRegisters> reg_node{};
        reg_node.fill(-1);

        for (int k = 0; k < n_starts; ++k) {
            vals[static_cast<std::size_t>(k)] = p.starting_values[static_cast<std::size_t>(k)];
            is_start[static_cast<std::size_t>(k)] = 1;
            if (target_set.count(vals[static_cast<std::size_t>(k)])) {
                is_target_val[static_cast<std::size_t>(k)] = 1;
            }
            val_count[vals[static_cast<std::size_t>(k)]]++;
            reg_node[static_cast<std::size_t>(k)] = k;
        }

        std::vector<std::array<int, kMaxRegisters>> reg_snapshots(static_cast<std::size_t>(n_ops));
        for (int t = 0; t < n_ops; ++t) {
            reg_snapshots[static_cast<std::size_t>(t)] = reg_node;
            const auto& ins = prog[static_cast<std::size_t>(t)];
            int na = reg_node[static_cast<std::size_t>(ins.i)];
            int nb = reg_node[static_cast<std::size_t>(ins.j)];
            if (na < 0 || nb < 0) return false;
            uint64_t out = 0;
            if (!try_apply(ins.op, vals[static_cast<std::size_t>(na)], vals[static_cast<std::size_t>(nb)], value_limit, out)) {
                return false;
            }
            const int u = n_starts + t;
            vals[static_cast<std::size_t>(u)] = out;
            pred_a[static_cast<std::size_t>(u)] = na;
            pred_b[static_cast<std::size_t>(u)] = nb;
            op[static_cast<std::size_t>(u)] = ins.op;
            depth[static_cast<std::size_t>(u)] = 1 + std::max(depth[static_cast<std::size_t>(na)], depth[static_cast<std::size_t>(nb)]);
            if (target_set.count(out)) is_target_val[static_cast<std::size_t>(u)] = 1;
            val_count[out]++;
            consumers[static_cast<std::size_t>(na)].push_back(u);
            if (nb != na) consumers[static_cast<std::size_t>(nb)].push_back(u);
            reg_node[static_cast<std::size_t>(ins.d)] = u;
        }

        // Exact backward register liveness -> live_before_step[t]
        live_before_step.assign(static_cast<std::size_t>(n_ops), {});
        uint64_t live_after = 0;
        for (int t = n_ops - 1; t >= 0; --t) {
            const auto& ins = prog[static_cast<std::size_t>(t)];
            live_after &= ~(1ULL << ins.d);
            live_after |= (1ULL << ins.i) | (1ULL << ins.j);
            auto& lv = live_before_step[static_cast<std::size_t>(t)];
            uint64_t m = live_after;
            while (m) {
                int r = std::countr_zero(m);
                m &= (m - 1);
                int nid = reg_snapshots[static_cast<std::size_t>(t)][static_cast<std::size_t>(r)];
                if (nid >= 0) lv.push_back(nid);
            }
        }
        return true;
    }
};

struct ConeInfo {
    int root = -1;
    uint64_t root_val = 0;
    bool root_is_target = false;
    int first_cone_step = 0;
    std::vector<int> cone_nodes;     // exclusive private cone C(u), includes root
    std::vector<uint8_t> in_cone;
    std::vector<uint8_t> is_desc;    // includes root
    std::vector<int> avail_nodes;    // A(u) = !in_cone && !is_desc
    std::vector<int> boundary_nodes; // nodes in A(u) directly consumed by C(u)
    std::vector<int> live_at_start;  // nodes in A(u) live right before first_cone_step

    int size() const noexcept { return static_cast<int>(cone_nodes.size()); }
};

inline ConeInfo compute_exclusive_cone(const WarmDag& dag, int u) {
    ConeInfo ci;
    ci.root = u;
    ci.root_val = dag.vals[static_cast<std::size_t>(u)];
    ci.root_is_target = (dag.is_target_val[static_cast<std::size_t>(u)] != 0);

    const int N = dag.num_nodes;
    ci.in_cone.assign(static_cast<std::size_t>(N), 0);
    ci.is_desc.assign(static_cast<std::size_t>(N), 0);

    // Track remaining count per target value so we NEVER delete the last node producing another target.
    std::unordered_map<uint64_t, int> rem_tcount;
    for (uint64_t tv : dag.target_set) {
        auto it = dag.val_count.find(tv);
        rem_tcount[tv] = (it != dag.val_count.end()) ? it->second : 0;
    }

    ci.in_cone[static_cast<std::size_t>(u)] = 1;
    ci.cone_nodes.push_back(u);
    if (ci.root_is_target) rem_tcount[ci.root_val]--;

    for (int w = u - 1; w >= dag.n_starts; --w) {
        const auto& cons = dag.consumers[static_cast<std::size_t>(w)];
        if (cons.empty()) continue;
        bool all_in = true;
        for (int c : cons) {
            if (!ci.in_cone[static_cast<std::size_t>(c)]) {
                all_in = false;
                break;
            }
        }
        if (!all_in) continue;
        if (dag.is_target_val[static_cast<std::size_t>(w)]) {
            uint64_t wv = dag.vals[static_cast<std::size_t>(w)];
            if (wv != ci.root_val && rem_tcount[wv] <= 1) continue;
            rem_tcount[wv]--;
        }
        ci.in_cone[static_cast<std::size_t>(w)] = 1;
        ci.cone_nodes.push_back(w);
    }

    // Earliest instruction step of any node in C(u).
    int min_nid = u;
    for (int x : ci.cone_nodes) {
        if (x < min_nid) min_nid = x;
    }
    ci.first_cone_step = std::max(0, min_nid - dag.n_starts);

    // Exact descendants Desc(u) (forward sweep, includes u).
    ci.is_desc[static_cast<std::size_t>(u)] = 1;
    for (int v = u + 1; v < N; ++v) {
        int a = dag.pred_a[static_cast<std::size_t>(v)];
        int b = dag.pred_b[static_cast<std::size_t>(v)];
        if ((a >= 0 && ci.is_desc[static_cast<std::size_t>(a)]) ||
            (b >= 0 && ci.is_desc[static_cast<std::size_t>(b)])) {
            ci.is_desc[static_cast<std::size_t>(v)] = 1;
        }
    }

    // Available nodes A(u) = !in_cone && !is_desc.
    ci.avail_nodes.reserve(static_cast<std::size_t>(N));
    for (int x = 0; x < N; ++x) {
        if (!ci.in_cone[static_cast<std::size_t>(x)] && !ci.is_desc[static_cast<std::size_t>(x)]) {
            ci.avail_nodes.push_back(x);
        }
    }

    // Boundary nodes: nodes in A(u) directly read by C(u).
    std::vector<uint8_t> seen(static_cast<std::size_t>(N), 0);
    for (int w : ci.cone_nodes) {
        int a = dag.pred_a[static_cast<std::size_t>(w)];
        int b = dag.pred_b[static_cast<std::size_t>(w)];
        for (int p : {a, b}) {
            if (p >= 0 && !ci.in_cone[static_cast<std::size_t>(p)] && !ci.is_desc[static_cast<std::size_t>(p)] && !seen[static_cast<std::size_t>(p)]) {
                seen[static_cast<std::size_t>(p)] = 1;
                ci.boundary_nodes.push_back(p);
            }
        }
    }

    // Live nodes at cone start in A(u).
    std::fill(seen.begin(), seen.end(), 0);
    if (ci.first_cone_step >= 0 && ci.first_cone_step < static_cast<int>(dag.live_before_step.size())) {
        for (int x : dag.live_before_step[static_cast<std::size_t>(ci.first_cone_step)]) {
            if (!ci.in_cone[static_cast<std::size_t>(x)] && !ci.is_desc[static_cast<std::size_t>(x)] && !seen[static_cast<std::size_t>(x)]) {
                seen[static_cast<std::size_t>(x)] = 1;
                ci.live_at_start.push_back(x);
            }
        }
    }
    return ci;
}

struct BankSelection {
    std::vector<uint64_t> vals;
    std::vector<int> nodes;  // WarmDag node IDs
};

// Select up to max_B (default 44) unique-value nodes from A(u).
// mode == 0: Local-Live + Boundary + Multi-Scale (register-friendly!).
// mode == 1: Global-Diverse A(u) (log-uniform across all non-descendants, preferring shared hubs).
inline BankSelection select_bank(const WarmDag& dag, const ConeInfo& cone, int max_B = 44, int mode = 0) {
    BankSelection bs;
    bs.vals.reserve(static_cast<std::size_t>(max_B));
    bs.nodes.reserve(static_cast<std::size_t>(max_B));

    std::unordered_set<uint64_t> used_vals;
    used_vals.reserve(static_cast<std::size_t>(max_B) * 2 + 8);
    const int root_bl = bit_len(cone.root_val);
    const uint64_t near_ceil = (dag.value_limit / 100ULL) * 85ULL;
    int sterile_cnt = 0;
    const int max_sterile = 5;

    auto try_add = [&](int nid, bool force) -> bool {
        if (static_cast<int>(bs.vals.size()) >= max_B) return false;
        uint64_t v = dag.vals[static_cast<std::size_t>(nid)];
        if (used_vals.count(v)) return false;
        if (!force && v > near_ceil && sterile_cnt >= max_sterile) return false;
        used_vals.insert(v);
        bs.vals.push_back(v);
        bs.nodes.push_back(nid);
        if (v > near_ceil) ++sterile_cnt;
        return true;
    };

    std::vector<uint8_t> is_live(static_cast<std::size_t>(dag.num_nodes), 0);
    for (int x : cone.live_at_start) is_live[static_cast<std::size_t>(x)] = 1;

    // Step 1: Always include direct boundary inputs of C(u) (zero extra register pressure).
    for (int x : cone.boundary_nodes) {
        try_add(x, true);
    }

    // Step 2: Include up to 3 nodes in A(u) numerically closest to root_val (enables B+-D3 / D3+-B).
    {
        std::vector<int> close = cone.avail_nodes;
        std::partial_sort(
            close.begin(),
            close.begin() + static_cast<std::ptrdiff_t>(std::min<std::size_t>(close.size(), 6)),
            close.end(),
            [&](int a, int b) {
                uint64_t da = dag.vals[static_cast<std::size_t>(a)] > cone.root_val
                    ? (dag.vals[static_cast<std::size_t>(a)] - cone.root_val)
                    : (cone.root_val - dag.vals[static_cast<std::size_t>(a)]);
                uint64_t db = dag.vals[static_cast<std::size_t>(b)] > cone.root_val
                    ? (dag.vals[static_cast<std::size_t>(b)] - cone.root_val)
                    : (cone.root_val - dag.vals[static_cast<std::size_t>(b)]);
                return da < db;
            });
        int added_close = 0;
        for (std::size_t i = 0; i < std::min<std::size_t>(close.size(), 6) && added_close < 3; ++i) {
            if (try_add(close[i], true)) ++added_close;
        }
    }

    if (mode == 0) {
        // Mode 0: Prioritize live_at_start nodes (up to ~30 total), sorted by bit-spread + utility.
        std::vector<int> live_cands = cone.live_at_start;
        std::sort(live_cands.begin(), live_cands.end(), [&](int a, int b) {
            int oa = static_cast<int>(dag.consumers[static_cast<std::size_t>(a)].size());
            int ob = static_cast<int>(dag.consumers[static_cast<std::size_t>(b)].size());
            int da = std::abs(bit_len(dag.vals[static_cast<std::size_t>(a)]) - root_bl / 2);
            int db = std::abs(bit_len(dag.vals[static_cast<std::size_t>(b)]) - root_bl / 2);
            if ((oa >= 2) != (ob >= 2)) return oa >= 2;
            if (oa != ob) return oa > ob;
            return da < db;
        });
        // Pick live nodes across distinct bit-bands first so live bank isn't lopsided.
        std::array<int, 65> bl_cnt{};
        for (int nid : bs.nodes) bl_cnt[static_cast<std::size_t>(bit_len(dag.vals[static_cast<std::size_t>(nid)]))]++;
        const int live_cap = std::min(max_B - 8, 34);
        for (int pass = 0; pass < 3 && static_cast<int>(bs.vals.size()) < live_cap; ++pass) {
            for (int x : live_cands) {
                if (static_cast<int>(bs.vals.size()) >= live_cap) break;
                int bl = bit_len(dag.vals[static_cast<std::size_t>(x)]);
                if (pass == 0 && bl_cnt[static_cast<std::size_t>(bl)] > 0) continue;
                if (pass == 1 && bl_cnt[static_cast<std::size_t>(bl)] > 1) continue;
                if (try_add(x, false)) bl_cnt[static_cast<std::size_t>(bl)]++;
            }
        }
    }

    // Fill remaining slots up to max_B with log-spaced multi-scale coverage from A(u).
    // Prefer: starting values, shared hubs (out_deg >= 2), live nodes, proximity in step order, odd values.
    const int n_bands = 16;
    const int max_bl = std::max(1, bit_len(dag.value_limit));
    std::vector<std::vector<int>> bands(static_cast<std::size_t>(n_bands));
    for (int x : cone.avail_nodes) {
        if (used_vals.count(dag.vals[static_cast<std::size_t>(x)])) continue;
        int bl = bit_len(dag.vals[static_cast<std::size_t>(x)]);
        int b = std::min(n_bands - 1, ((bl - 1) * n_bands) / max_bl);
        bands[static_cast<std::size_t>(b)].push_back(x);
    }

    auto node_score = [&](int x) -> double {
        double s = 0.0;
        if (dag.is_start[static_cast<std::size_t>(x)]) s += 4.0;
        int out_d = static_cast<int>(dag.consumers[static_cast<std::size_t>(x)].size());
        s += std::min(out_d, 8) * 2.5;
        if (mode == 0 && is_live[static_cast<std::size_t>(x)]) s += 6.0;
        if (mode == 0) {
            int step_x = std::max(0, x - dag.n_starts);
            int dist = std::abs(step_x - cone.first_cone_step);
            s += 4.0 / (1.0 + 0.05 * static_cast<double>(dist));
        }
        uint64_t v = dag.vals[static_cast<std::size_t>(x)];
        if ((v & 1ULL) != 0) s += 0.8;  // slight preference for odd/coprime diversity
        if (v <= 1024) s += 1.5;
        if (v > near_ceil) s -= 6.0;
        return s;
    };

    for (int b = 0; b < n_bands; ++b) {
        auto& vec = bands[static_cast<std::size_t>(b)];
        std::sort(vec.begin(), vec.end(), [&](int a, int c) { return node_score(a) > node_score(c); });
    }

    // Round-robin across log bands until full.
    std::array<std::size_t, 16> ptr{};
    bool progress = true;
    while (static_cast<int>(bs.vals.size()) < max_B && progress) {
        progress = false;
        for (int b = 0; b < n_bands && static_cast<int>(bs.vals.size()) < max_B; ++b) {
            auto& vec = bands[static_cast<std::size_t>(b)];
            while (ptr[static_cast<std::size_t>(b)] < vec.size()) {
                int x = vec[ptr[static_cast<std::size_t>(b)]++];
                if (try_add(x, false)) {
                    progress = true;
                    break;
                }
            }
        }
    }
    // If still under max_B (e.g., remaining avail nodes were near ceiling), allow forced fill.
    if (static_cast<int>(bs.vals.size()) < max_B) {
        for (int x : cone.avail_nodes) {
            if (static_cast<int>(bs.vals.size()) >= max_B) break;
            try_add(x, true);
        }
    }
    return bs;
}

// Select top max_B shared skeleton nodes across the whole WarmDag for the Shared-Skeleton Global Pass.
inline BankSelection select_shared_skeleton_bank(const WarmDag& dag, int max_B = 44) {
    BankSelection bs;
    bs.vals.reserve(static_cast<std::size_t>(max_B));
    bs.nodes.reserve(static_cast<std::size_t>(max_B));

    std::unordered_set<uint64_t> used_vals;
    const uint64_t near_ceil = (dag.value_limit / 100ULL) * 85ULL;
    const int n_bands = 16;
    const int max_bl = std::max(1, bit_len(dag.value_limit));

    auto try_add = [&](int nid) -> bool {
        if (static_cast<int>(bs.vals.size()) >= max_B) return false;
        uint64_t v = dag.vals[static_cast<std::size_t>(nid)];
        if (used_vals.count(v)) return false;
        used_vals.insert(v);
        bs.vals.push_back(v);
        bs.nodes.push_back(nid);
        return true;
    };

    // Always include starting values first.
    for (int k = 0; k < dag.n_starts; ++k) try_add(k);

    std::vector<std::vector<int>> bands(static_cast<std::size_t>(n_bands));
    for (int x = dag.n_starts; x < dag.num_nodes; ++x) {
        if (used_vals.count(dag.vals[static_cast<std::size_t>(x)])) continue;
        // Prefer shared skeleton nodes (out_deg >= 2) or early anchors.
        int bl = bit_len(dag.vals[static_cast<std::size_t>(x)]);
        int b = std::min(n_bands - 1, ((bl - 1) * n_bands) / max_bl);
        bands[static_cast<std::size_t>(b)].push_back(x);
    }

    auto skel_score = [&](int x) -> double {
        int out_d = static_cast<int>(dag.consumers[static_cast<std::size_t>(x)].size());
        double s = std::min(out_d, 12) * 5.0;
        if (out_d >= 2) s += 8.0;
        // Prefer earlier nodes (they are in A(u) for MORE cones!).
        s += 4.0 * (1.0 - static_cast<double>(x) / static_cast<double>(std::max(1, dag.num_nodes)));
        if (dag.vals[static_cast<std::size_t>(x)] > near_ceil) s -= 10.0;
        return s;
    };
    for (int b = 0; b < n_bands; ++b) {
        auto& vec = bands[static_cast<std::size_t>(b)];
        std::sort(vec.begin(), vec.end(), [&](int a, int c) { return skel_score(a) > skel_score(c); });
    }

    std::array<std::size_t, 16> ptr{};
    bool progress = true;
    while (static_cast<int>(bs.vals.size()) < max_B && progress) {
        progress = false;
        for (int b = 0; b < n_bands && static_cast<int>(bs.vals.size()) < max_B; ++b) {
            auto& vec = bands[static_cast<std::size_t>(b)];
            while (ptr[static_cast<std::size_t>(b)] < vec.size()) {
                int x = vec[ptr[static_cast<std::size_t>(b)]++];
                if (try_add(x)) {
                    progress = true;
                    break;
                }
            }
        }
    }
    return bs;
}

// Flat replacement sub-DAG referencing existing WarmDag node IDs (negative = existing WarmDag node ~id,
// non-negative = local node index inside ReplDag::nodes).
struct ReplOpNode {
    Op op = Op::Add;
    int a = 0;  // if < 0: existing WarmDag node id = -(a + 1); else local index in nodes[]
    int b = 0;
    uint64_t val = 0;
};

struct ReplacementDag {
    TemplateKind kind = TemplateKind::D3;
    int raw_cost = 999;          // number of ops before dedup
    int root_ref = 0;            // < 0 => existing WarmDag node -(root_ref + 1); >= 0 => nodes[root_ref]
    std::vector<ReplOpNode> nodes;

    static constexpr int existing_ref(int dag_node_id) noexcept { return -(dag_node_id + 1); }

    int add_op(Op op, int ref_a, int ref_b, uint64_t val) {
        // Dedup identical value already emitted inside this replacement!
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            if (nodes[i].val == val) return static_cast<int>(i);
        }
        int idx = static_cast<int>(nodes.size());
        nodes.push_back({op, ref_a, ref_b, val});
        return idx;
    }

    int emit_d1(const D3Table& tbl, uint32_t idx) {
        const auto& e = tbl.d1[idx];
        return add_op(e.op(), existing_ref(tbl.bank_nodes[e.lhs_b()]), existing_ref(tbl.bank_nodes[e.rhs_b()]), e.val);
    }

    int emit_d2(const D3Table& tbl, uint32_t idx) {
        const auto& e = tbl.d2[idx];
        int r1 = emit_d1(tbl, e.d1_idx());
        int rb = existing_ref(tbl.bank_nodes[e.b_idx()]);
        return e.swapped() ? add_op(e.op(), rb, r1, e.val) : add_op(e.op(), r1, rb, e.val);
    }

    int emit_d3(const D3Table& tbl, uint32_t idx) {
        const auto& e = tbl.d3[idx];
        if (!e.is_d1_d1()) {
            int r2 = emit_d2(tbl, e.d2_idx());
            int rb = existing_ref(tbl.bank_nodes[e.b_idx()]);
            return e.swapped() ? add_op(e.op(), rb, r2, e.val) : add_op(e.op(), r2, rb, e.val);
        }
        int r1a = emit_d1(tbl, e.lhs_d1());
        int r1b = emit_d1(tbl, e.rhs_d1());
        return add_op(e.op(), r1a, r1b, e.val);
    }

    int emit_expr(const D3Table& tbl, const ExprRef& ref) {
        switch (ref.level) {
            case ExprLevel::B:  return existing_ref(tbl.bank_nodes[ref.idx]);
            case ExprLevel::D1: return emit_d1(tbl, ref.idx);
            case ExprLevel::D2: return emit_d2(tbl, ref.idx);
            case ExprLevel::D3: return emit_d3(tbl, ref.idx);
            default:            return 0;
        }
    }
};

struct SpliceOutcome {
    bool improved_ops = false;
    bool improved_peak_tie = false;
    bool reg_rejected = false;
    int spliced_ops = 0;
    int final_ops = 0;
    int final_peak_live = 0;
    int sched_tier = 0;  // 1=order-preserving, 2=FixedDag Fast, 3=ValueSet Thorough
    double sched_ms = 0.0;
    std::vector<Instruction> program;
};

// Build exact spliced FixedDag, prune dead nodes, and run 3-tier register scheduler + exact verifier.
inline SpliceOutcome splice_and_schedule(
    const Puzzle& p,
    int cur_ops,
    int cur_peak_live,
    const WarmDag& dag,
    const ConeInfo& cone,
    const ReplacementDag& repl,
    uint64_t seed) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    SpliceOutcome out;

    const int N = dag.num_nodes;
    // Map surviving old DAG nodes -> new FixedDag node ids.
    std::vector<int> old_to_new(static_cast<std::size_t>(N), -1);
    reg_sched::FixedDag fd;
    std::vector<int> old_rank;  // preserves incumbent execution position for Tier-1 splice!

    // Value -> new node id lookup among surviving A(u) nodes for free intermediate dedup.
    std::unordered_map<uint64_t, int> avail_val_to_new;
    avail_val_to_new.reserve(static_cast<std::size_t>(N) * 2 + 16);

    for (int x = 0; x < N; ++x) {
        if (cone.in_cone[static_cast<std::size_t>(x)]) continue;
        int nid = fd.num_nodes++;
        old_to_new[static_cast<std::size_t>(x)] = nid;
        fd.values.push_back(dag.vals[static_cast<std::size_t>(x)]);
        fd.is_start.push_back(dag.is_start[static_cast<std::size_t>(x)] != 0);
        fd.is_target.push_back(dag.is_target_val[static_cast<std::size_t>(x)] != 0);
        if (dag.is_start[static_cast<std::size_t>(x)]) {
            fd.start_node_ids.push_back(nid);
            fd.pred_a.push_back(-1);
            fd.pred_b.push_back(-1);
            fd.op.push_back(reg_sched::Op::Add);
            old_rank.push_back(-1);
        } else {
            fd.pred_a.push_back(dag.pred_a[static_cast<std::size_t>(x)]);  // remapped below
            fd.pred_b.push_back(dag.pred_b[static_cast<std::size_t>(x)]);
            fd.op.push_back(to_rs_op(dag.op[static_cast<std::size_t>(x)]));
            old_rank.push_back(x - dag.n_starts);
        }
        fd.any_defined_unit.push_back(false);
        if (!cone.is_desc[static_cast<std::size_t>(x)]) {
            // Prefer earlier/live node for dedup.
            if (!avail_val_to_new.count(dag.vals[static_cast<std::size_t>(x)])) {
                avail_val_to_new[dag.vals[static_cast<std::size_t>(x)]] = nid;
            }
        }
    }

    // Emit replacement nodes into fd (deduplicating against surviving A(u) nodes!).
    std::vector<int> repl_to_new(repl.nodes.size(), -1);
    auto resolve_ref = [&](int ref) -> int {
        if (ref < 0) {
            int old_id = -(ref + 1);
            return (old_id >= 0 && old_id < N) ? old_to_new[static_cast<std::size_t>(old_id)] : -1;
        }
        return (ref < static_cast<int>(repl_to_new.size())) ? repl_to_new[static_cast<std::size_t>(ref)] : -1;
    };

    for (std::size_t i = 0; i < repl.nodes.size(); ++i) {
        const auto& rn = repl.nodes[i];
        auto it = avail_val_to_new.find(rn.val);
        if (it != avail_val_to_new.end()) {
            repl_to_new[i] = it->second;
            continue;
        }
        int na = resolve_ref(rn.a);
        int nb = resolve_ref(rn.b);
        if (na < 0 || nb < 0) {
            out.sched_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return out;
        }
        uint64_t chk = 0;
        if (!try_apply(rn.op, fd.values[static_cast<std::size_t>(na)], fd.values[static_cast<std::size_t>(nb)], p.value_limit, chk) ||
            chk != rn.val) {
            out.sched_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return out;
        }
        int nid = fd.num_nodes++;
        repl_to_new[i] = nid;
        fd.values.push_back(rn.val);
        fd.is_start.push_back(false);
        fd.is_target.push_back(dag.target_set.count(rn.val) != 0);
        fd.pred_a.push_back(na);
        fd.pred_b.push_back(nb);
        fd.op.push_back(to_rs_op(rn.op));
        fd.any_defined_unit.push_back(false);
        old_rank.push_back(-2);  // marker: newly spliced replacement node
        avail_val_to_new[rn.val] = nid;
    }

    int u_new = resolve_ref(repl.root_ref);
    if (u_new < 0 || fd.values[static_cast<std::size_t>(u_new)] != cone.root_val) {
        out.sched_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return out;
    }

    // Remap surviving non-start edges; redirect any edge that pointed to cone.root -> u_new.
    for (int x = 0; x < N; ++x) {
        int nid = old_to_new[static_cast<std::size_t>(x)];
        if (nid < 0 || fd.is_start[static_cast<std::size_t>(nid)]) continue;
        int oa = fd.pred_a[static_cast<std::size_t>(nid)];
        int ob = fd.pred_b[static_cast<std::size_t>(nid)];
        int na = (oa == cone.root) ? u_new : old_to_new[static_cast<std::size_t>(oa)];
        int nb = (ob == cone.root) ? u_new : old_to_new[static_cast<std::size_t>(ob)];
        if (na < 0 || nb < 0) {
            out.sched_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return out;
        }
        fd.pred_a[static_cast<std::size_t>(nid)] = na;
        fd.pred_b[static_cast<std::size_t>(nid)] = nb;
    }

    // Exact backward DCE on fd so we know exact active op count before scheduling!
    const int M = fd.num_nodes;
    std::vector<uint8_t> needed(static_cast<std::size_t>(M), 0);
    std::unordered_set<uint64_t> covered_t;
    std::vector<int> q_dce;
    for (int i = 0; i < M; ++i) {
        if (fd.is_start[static_cast<std::size_t>(i)]) {
            needed[static_cast<std::size_t>(i)] = 1;
            if (fd.is_target[static_cast<std::size_t>(i)]) covered_t.insert(fd.values[static_cast<std::size_t>(i)]);
        }
    }
    for (int i = 0; i < M; ++i) {
        if (fd.is_target[static_cast<std::size_t>(i)] && !covered_t.count(fd.values[static_cast<std::size_t>(i)])) {
            covered_t.insert(fd.values[static_cast<std::size_t>(i)]);
            if (!needed[static_cast<std::size_t>(i)]) {
                needed[static_cast<std::size_t>(i)] = 1;
                q_dce.push_back(i);
            }
        }
    }
    while (!q_dce.empty()) {
        int v = q_dce.back();
        q_dce.pop_back();
        if (fd.is_start[static_cast<std::size_t>(v)]) continue;
        for (int pr : {fd.pred_a[static_cast<std::size_t>(v)], fd.pred_b[static_cast<std::size_t>(v)]}) {
            if (pr >= 0 && !needed[static_cast<std::size_t>(pr)]) {
                needed[static_cast<std::size_t>(pr)] = 1;
                q_dce.push_back(pr);
            }
        }
    }

    // Compact fd to only active nodes!
    std::vector<int> act_map(static_cast<std::size_t>(M), -1);
    reg_sched::FixedDag cfd;
    std::vector<int> c_old_rank;
    int active_non_starts = 0;
    for (int i = 0; i < M; ++i) {
        if (!needed[static_cast<std::size_t>(i)]) continue;
        int nid = cfd.num_nodes++;
        act_map[static_cast<std::size_t>(i)] = nid;
        cfd.values.push_back(fd.values[static_cast<std::size_t>(i)]);
        cfd.is_start.push_back(fd.is_start[static_cast<std::size_t>(i)]);
        cfd.is_target.push_back(fd.is_target[static_cast<std::size_t>(i)]);
        if (fd.is_start[static_cast<std::size_t>(i)]) {
            cfd.start_node_ids.push_back(nid);
            cfd.pred_a.push_back(-1);
            cfd.pred_b.push_back(-1);
        } else {
            cfd.pred_a.push_back(fd.pred_a[static_cast<std::size_t>(i)]);
            cfd.pred_b.push_back(fd.pred_b[static_cast<std::size_t>(i)]);
            ++active_non_starts;
        }
        cfd.op.push_back(fd.op[static_cast<std::size_t>(i)]);
        cfd.any_defined_unit.push_back(false);
        c_old_rank.push_back(old_rank[static_cast<std::size_t>(i)]);
    }
    for (int i = 0; i < cfd.num_nodes; ++i) {
        if (cfd.is_start[static_cast<std::size_t>(i)]) continue;
        cfd.pred_a[static_cast<std::size_t>(i)] = act_map[static_cast<std::size_t>(cfd.pred_a[static_cast<std::size_t>(i)])];
        cfd.pred_b[static_cast<std::size_t>(i)] = act_map[static_cast<std::size_t>(cfd.pred_b[static_cast<std::size_t>(i)])];
    }

    out.spliced_ops = active_non_starts;
    if (active_non_starts > cur_ops) {
        out.sched_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return out;
    }

    const bool is_strict_op_win = (active_non_starts < cur_ops);
    const reg_sched::PuzzleSpec rs_spec = to_rs_spec(p);

    // Helper: check & accept candidate schedule via independent verify_exact.
    std::vector<Instruction> best_prog;
    int best_len = cur_ops + 1;
    int best_peak = 999;
    int best_tier = 0;

    auto consider_rs = [&](const reg_sched::ScheduleResult& sr, int tier) -> bool {
        if (!sr.feasible || !sr.valid_program) return false;
        auto prog = eliminate_dead_ops(p, from_rs_prog(sr.program));
        auto vr = verify_exact(p, prog);
        if (!vr.valid || vr.peak_live_regs > p.registers) return false;
        if (vr.length > cur_ops) return false;
        bool better_than_cur = (vr.length < cur_ops) || (vr.length == cur_ops && vr.peak_live_regs < cur_peak_live);
        if (!better_than_cur) return false;
        if (vr.length < best_len || (vr.length == best_len && vr.peak_live_regs < best_peak)) {
            best_len = vr.length;
            best_peak = vr.peak_live_regs;
            best_prog = std::move(prog);
            best_tier = tier;
            return true;
        }
        return false;
    };

    // --- Tier 1: Fast Order-Preserving Kahn Splice (3 placement policies, <0.1 ms) ---
    {
        const int CN = cfd.num_nodes;
        std::vector<std::vector<int>> adj(static_cast<std::size_t>(CN));
        std::vector<int> base_indeg(static_cast<std::size_t>(CN), 0);
        for (int i = 0; i < CN; ++i) {
            if (cfd.is_start[static_cast<std::size_t>(i)]) continue;
            int a = cfd.pred_a[static_cast<std::size_t>(i)];
            int b = cfd.pred_b[static_cast<std::size_t>(i)];
            adj[static_cast<std::size_t>(a)].push_back(i);
            base_indeg[static_cast<std::size_t>(i)]++;
            if (b != a) {
                adj[static_cast<std::size_t>(b)].push_back(i);
                base_indeg[static_cast<std::size_t>(i)]++;
            }
        }

        // Compute natural anchor step for new nodes: earliest consumer of u_new, or cone.root old step.
        int u_new_act = act_map[static_cast<std::size_t>(u_new)];
        int min_cons_rank = cone.root - dag.n_starts;
        if (u_new_act >= 0 && !adj[static_cast<std::size_t>(u_new_act)].empty()) {
            int mr = std::numeric_limits<int>::max();
            for (int c : adj[static_cast<std::size_t>(u_new_act)]) {
                if (c_old_rank[static_cast<std::size_t>(c)] >= 0) {
                    mr = std::min(mr, c_old_rank[static_cast<std::size_t>(c)]);
                }
            }
            if (mr < std::numeric_limits<int>::max()) min_cons_rank = mr;
        }
        int max_in_rank = 0;
        for (int i = 0; i < CN; ++i) {
            if (c_old_rank[static_cast<std::size_t>(i)] == -2) {
                for (int pr : {cfd.pred_a[static_cast<std::size_t>(i)], cfd.pred_b[static_cast<std::size_t>(i)]}) {
                    if (pr >= 0 && c_old_rank[static_cast<std::size_t>(pr)] >= 0) {
                        max_in_rank = std::max(max_in_rank, c_old_rank[static_cast<std::size_t>(pr)]);
                    }
                }
            }
        }

        const int policies[3] = {
            min_cons_rank * 2 - 1,             // Just-in-time right before first consumer
            max_in_rank * 2 + 1,               // Eager right after last input
            (cone.root - dag.n_starts) * 2     // At old root position
        };

        for (int pol = 0; pol < 3; ++pol) {
            std::vector<int> indeg = base_indeg;
            using PQItem = std::pair<int, int>;  // (priority, node_id)
            std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
            for (int i = 0; i < CN; ++i) {
                if (cfd.is_start[static_cast<std::size_t>(i)]) {
                    for (int c : adj[static_cast<std::size_t>(i)]) {
                        if (--indeg[static_cast<std::size_t>(c)] == 0) {
                            int pri = (c_old_rank[static_cast<std::size_t>(c)] >= 0)
                                ? (c_old_rank[static_cast<std::size_t>(c)] * 2)
                                : policies[pol];
                            pq.emplace(pri, c);
                        }
                    }
                }
            }
            std::vector<int> order;
            order.reserve(static_cast<std::size_t>(active_non_starts));
            while (!pq.empty()) {
                int v = pq.top().second;
                pq.pop();
                order.push_back(v);
                for (int c : adj[static_cast<std::size_t>(v)]) {
                    if (--indeg[static_cast<std::size_t>(c)] == 0) {
                        int pri = (c_old_rank[static_cast<std::size_t>(c)] >= 0)
                            ? (c_old_rank[static_cast<std::size_t>(c)] * 2)
                            : policies[pol];
                        pq.emplace(pri, c);
                    }
                }
            }
            if (static_cast<int>(order.size()) == active_non_starts) {
                auto sr = reg_sched::allocate_registers(rs_spec, cfd, order, p.registers, true, true);
                consider_rs(sr, 1);
                if (is_strict_op_win && !best_prog.empty()) break;
            }
        }
    }

    // --- Tier 2: reg_sched::schedule_fixed_dag (Mode::Fast) ---
    if (best_prog.empty()) {
        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Fast;
        opts.target_registers = p.registers;
        opts.early_stop_at_target = is_strict_op_win;
        opts.allow_cross_recipes = false;
        opts.prune_dead_nodes = true;
        opts.max_recomputations = 0;
        opts.time_budget_ms = is_strict_op_win ? 25.0 : 12.0;
        opts.seed = seed;
        opts.verify = true;
        auto sr = reg_sched::schedule_fixed_dag(rs_spec, cfd, opts);
        consider_rs(sr, 2);
    }

    // --- Tier 3: reg_sched::schedule_value_set (Mode::Thorough, cross-recipes, ONLY for strict op wins!) ---
    if (best_prog.empty() && is_strict_op_win) {
        std::vector<uint64_t> vset;
        vset.reserve(static_cast<std::size_t>(cfd.num_nodes));
        std::unordered_set<uint64_t> seen_v;
        for (uint64_t v : cfd.values) {
            if (seen_v.insert(v).second) vset.push_back(v);
        }
        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Thorough;
        opts.target_registers = p.registers;
        opts.early_stop_at_target = true;
        opts.allow_cross_recipes = true;
        opts.prune_dead_nodes = true;
        opts.max_recomputations = 0;
        opts.time_budget_ms = 75.0;
        opts.seed = seed ^ 0x9e3779b97f4a7c15ULL;
        opts.verify = true;
        auto sr = reg_sched::schedule_value_set(rs_spec, vset, opts);
        consider_rs(sr, 3);
    }

    out.sched_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (!best_prog.empty()) {
        out.final_ops = best_len;
        out.final_peak_live = best_peak;
        out.sched_tier = best_tier;
        out.improved_ops = (best_len < cur_ops);
        out.improved_peak_tie = (best_len == cur_ops && best_peak < cur_peak_live);
        out.program = std::move(best_prog);
    } else if (is_strict_op_win) {
        out.reg_rejected = true;
    }
    return out;
}

}  // namespace d3wc
