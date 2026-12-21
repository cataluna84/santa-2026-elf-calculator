#include "dag_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <unordered_set>

#include "reg_sched.hpp"

namespace beam_mitm {

namespace {

reg_sched::PuzzleSpec to_sched_spec(const santa2026::Puzzle& p) {
    reg_sched::PuzzleSpec spec;
    spec.starting_values.reserve(p.starting_values.size());
    for (int64_t v : p.starting_values) spec.starting_values.push_back(static_cast<uint64_t>(v));
    spec.targets.reserve(p.targets.size());
    for (int64_t v : p.targets) spec.targets.push_back(static_cast<uint64_t>(v));
    spec.value_limit = static_cast<uint64_t>(p.value_limit);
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

std::vector<santa2026::Instruction> from_sched_prog(const std::vector<reg_sched::Instruction>& p) {
    std::vector<santa2026::Instruction> out;
    out.reserve(p.size());
    for (const auto& ins : p) {
        out.push_back(santa2026::Instruction{
            reg_sched::op_to_char(ins.op),
            static_cast<int>(ins.i),
            static_cast<int>(ins.j),
            static_cast<int>(ins.d)});
    }
    return out;
}

reg_sched::FixedDag dag_to_fixed_dag(const santa2026::Puzzle& puzzle, const SsaDag& dag) {
    std::unordered_set<uint64_t> tset;
    for (int64_t t : puzzle.targets) tset.insert(static_cast<uint64_t>(t));

    const int N = static_cast<int>(dag.nodes.size());
    reg_sched::FixedDag fd;
    fd.num_nodes = N;
    fd.values.resize(static_cast<size_t>(N));
    fd.is_start.assign(static_cast<size_t>(N), false);
    fd.is_target.assign(static_cast<size_t>(N), false);
    fd.pred_a.assign(static_cast<size_t>(N), -1);
    fd.pred_b.assign(static_cast<size_t>(N), -1);
    fd.op.assign(static_cast<size_t>(N), reg_sched::Op::Add);
    fd.any_defined_unit.assign(static_cast<size_t>(N), false);

    fd.start_node_ids.resize(static_cast<size_t>(dag.n_starts));
    for (int i = 0; i < N; ++i) {
        const auto& nd = dag.nodes[i];
        fd.values[i] = nd.val;
        fd.is_start[i] = nd.is_start;
        fd.is_target[i] = (tset.find(nd.val) != tset.end());
        if (nd.is_start) {
            fd.start_node_ids[i] = i;
        } else {
            fd.pred_a[i] = nd.pred_a;
            fd.pred_b[i] = nd.pred_b;
            fd.op[i] = to_sched_op(nd.op);
            if (nd.op == OP_DIV && nd.pred_a == nd.pred_b && nd.val == 1ULL) {
                fd.any_defined_unit[i] = true;
            }
        }
    }
    return fd;
}

struct ConeAnalysis {
    std::vector<uint64_t> unique_targets;
    std::vector<int> target_node;                 // node id for each unique target
    std::vector<std::vector<int>> cones;          // non-start nodes in cone of each target
    std::vector<int> reach_count;                 // per node id
    std::vector<std::vector<int>> excl_nodes;     // non-start nodes exclusive to each target
    std::vector<int> excl_cost;
};

ConeAnalysis analyze_cones(const santa2026::Puzzle& puzzle, const SsaDag& dag) {
    ConeAnalysis ca;
    std::vector<uint64_t> ut;
    ut.reserve(puzzle.targets.size());
    for (int64_t t : puzzle.targets) ut.push_back(static_cast<uint64_t>(t));
    std::sort(ut.begin(), ut.end());
    ut.erase(std::unique(ut.begin(), ut.end()), ut.end());
    ca.unique_targets = std::move(ut);

    const int NT = static_cast<int>(ca.unique_targets.size());
    const int N = static_cast<int>(dag.nodes.size());
    ca.target_node.assign(static_cast<size_t>(NT), -1);
    for (int ti = 0; ti < NT; ++ti) {
        uint64_t tv = ca.unique_targets[ti];
        for (int u = 0; u < N; ++u) {
            if (dag.nodes[u].val == tv) {
                ca.target_node[ti] = u;
                break;
            }
        }
    }

    ca.cones.resize(static_cast<size_t>(NT));
    ca.reach_count.assign(static_cast<size_t>(N), 0);

    std::vector<uint8_t> vis(static_cast<size_t>(N), 0U);
    std::vector<int> st;
    st.reserve(static_cast<size_t>(N));

    for (int ti = 0; ti < NT; ++ti) {
        int root = ca.target_node[ti];
        if (root < 0) continue;
        std::fill(vis.begin(), vis.end(), 0U);
        st.clear();
        st.push_back(root);
        vis[root] = 1U;
        while (!st.empty()) {
            int u = st.back();
            st.pop_back();
            if (!dag.nodes[u].is_start) {
                ca.cones[ti].push_back(u);
                int a = dag.nodes[u].pred_a;
                int b = dag.nodes[u].pred_b;
                if (a >= 0 && !vis[a]) { vis[a] = 1U; st.push_back(a); }
                if (b >= 0 && !vis[b]) { vis[b] = 1U; st.push_back(b); }
            }
        }
        for (int u : ca.cones[ti]) ++ca.reach_count[u];
    }

    ca.excl_nodes.resize(static_cast<size_t>(NT));
    ca.excl_cost.assign(static_cast<size_t>(NT), 0);
    for (int ti = 0; ti < NT; ++ti) {
        for (int u : ca.cones[ti]) {
            if (ca.reach_count[u] == 1) ca.excl_nodes[ti].push_back(u);
        }
        ca.excl_cost[ti] = static_cast<int>(ca.excl_nodes[ti].size());
    }
    return ca;
}

struct DagLiveness {
    std::vector<int> birth;       // -1 for starts, step index 0..Nops-1 for non-starts
    std::vector<int> death;       // last step reading this node (or birth)
    std::vector<int> live_at;     // live regs at each op step
    std::unordered_map<uint64_t, std::pair<int, int>> val_span;  // val -> (birth, death)
    int peak = 0;
};

DagLiveness compute_dag_liveness(const SsaDag& dag) {
    DagLiveness dl;
    const int N = static_cast<int>(dag.nodes.size());
    const int S = dag.n_starts;
    const int n_ops = std::max(0, N - S);
    dl.birth.assign(static_cast<size_t>(N), -1);
    dl.death.assign(static_cast<size_t>(N), -1);
    dl.live_at.assign(static_cast<size_t>(n_ops), 0);

    for (int u = S; u < N; ++u) {
        int step = u - S;
        dl.birth[u] = step;
        dl.death[u] = step;
        int a = dag.nodes[u].pred_a;
        int b = dag.nodes[u].pred_b;
        if (a >= 0) dl.death[a] = std::max(dl.death[a], step);
        if (b >= 0) dl.death[b] = std::max(dl.death[b], step);
    }
    for (int t = 0; t < n_ops; ++t) {
        int cnt = 0;
        for (int u = 0; u < N; ++u) {
            if (dl.birth[u] <= t && dl.death[u] >= t) ++cnt;
        }
        dl.live_at[t] = cnt;
        if (cnt > dl.peak) dl.peak = cnt;
    }
    dl.val_span.reserve(static_cast<size_t>(N) * 2 + 16);
    for (int u = 0; u < N; ++u) {
        auto it = dl.val_span.find(dag.nodes[u].val);
        if (it == dl.val_span.end()) {
            dl.val_span.emplace(dag.nodes[u].val, std::make_pair(dl.birth[u], dl.death[u]));
        } else {
            // Merge to widest span if value exists multiple times
            it->second.first = std::min(it->second.first, dl.birth[u]);
            it->second.second = std::max(it->second.second, dl.death[u]);
        }
    }
    return dl;
}

// Compute register-pressure penalty for placing `ch` around step `anchor_step` in `dl`.
int chain_liveness_penalty(
    const CandidateChain& ch,
    const DagLiveness& dl,
    int anchor_step,
    int R) {
    int pen = 0;
    std::unordered_set<uint64_t> seen;
    const int n_ops = static_cast<int>(dl.live_at.size());
    for (const auto& st : ch.steps) {
        uint64_t ops[2] = {st.a, st.b};
        for (uint64_t v : ops) {
            if (!seen.insert(v).second) continue;
            auto it = dl.val_span.find(v);
            if (it == dl.val_span.end()) continue;
            int b = it->second.first;
            int d = it->second.second;
            if (b < 0) continue;  // starting value: cheap/early
            if (anchor_step >= b && anchor_step <= d) continue;  // ALREADY live at anchor!
            int lo = std::clamp(std::min(anchor_step, d), 0, std::max(0, n_ops - 1));
            int hi = std::clamp(std::max(anchor_step, b), 0, std::max(0, n_ops - 1));
            int hot_steps = 0;
            for (int t = lo; t <= hi; ++t) {
                if (dl.live_at[t] >= R - 1) ++hot_steps;
            }
            pen += hot_steps * 10 + (hi - lo);
        }
    }
    return pen;
}
// Build kept DAG + kept value set K after removing nodes in remove_mask.
void extract_kept(
    const SsaDag& dag,
    const std::vector<uint8_t>& remove_mask,
    SsaDag& kept_dag,
    std::vector<uint64_t>& out_K) {
    const int N = static_cast<int>(dag.nodes.size());
    std::vector<int> remap(static_cast<size_t>(N), -1);
    kept_dag.n_starts = dag.n_starts;
    kept_dag.nodes.clear();
    kept_dag.nodes.reserve(static_cast<size_t>(N));
    out_K.clear();
    out_K.reserve(static_cast<size_t>(N));

    for (int u = 0; u < N; ++u) {
        if (!dag.nodes[u].is_start && remove_mask[u]) continue;
        SsaNode nd = dag.nodes[u];
        if (!nd.is_start) {
            nd.pred_a = remap[nd.pred_a];
            nd.pred_b = remap[nd.pred_b];
            if (nd.pred_a < 0 || nd.pred_b < 0) continue;
        }
        int new_id = static_cast<int>(kept_dag.nodes.size());
        remap[u] = new_id;
        kept_dag.nodes.push_back(nd);
        out_K.push_back(nd.val);
    }
    std::sort(out_K.begin(), out_K.end());
    out_K.erase(std::unique(out_K.begin(), out_K.end()), out_K.end());
}

// Splice one or more forward chains onto a kept_dag, binding inputs to the clone closest to anchor_node_id
// so recomputed hubs in tight 48-reg schedules are never clobbered by early clones.
bool append_chains_to_dag(
    const santa2026::Puzzle& puzzle,
    const SsaDag& kept_dag,
    const std::vector<const CandidateChain*>& chains,
    SsaDag& out_dag,
    int anchor_node_id = -1) {
    out_dag = kept_dag;
    std::unordered_map<uint64_t, int> val_to_id;
    val_to_id.reserve(kept_dag.nodes.size() * 2 + 64);
    for (size_t i = 0; i < kept_dag.nodes.size(); ++i) {
        int id = static_cast<int>(i);
        uint64_t v = kept_dag.nodes[i].val;
        auto it = val_to_id.find(v);
        if (it == val_to_id.end()) {
            val_to_id.emplace(v, id);
        } else if (anchor_node_id < 0) {
            it->second = id;  // default: latest clone
        } else {
            int cur_d = std::abs(it->second - anchor_node_id);
            int new_d = std::abs(id - anchor_node_id);
            if (new_d < cur_d || (new_d == cur_d && id <= anchor_node_id)) {
                it->second = id;
            }
        }
    }
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    for (const CandidateChain* ch : chains) {
        if (!ch) continue;
        for (const StepOp& st : ch->steps) {
            if (val_to_id.find(st.out) != val_to_id.end()) continue;
            auto ita = val_to_id.find(st.a);
            auto itb = val_to_id.find(st.b);
            if (ita == val_to_id.end() || itb == val_to_id.end()) return false;
            uint64_t check = 0ULL;
            if (!eval_op(st.op, st.a, st.b, L, check) || check != st.out) return false;
            int nid = static_cast<int>(out_dag.nodes.size());
            out_dag.nodes.push_back(SsaNode{st.op, ita->second, itb->second, st.out, false});
            val_to_id.emplace(st.out, nid);
        }
        if (val_to_id.find(ch->target) == val_to_id.end()) return false;
    }

    out_dag = run_dce(puzzle, out_dag);
    return true;
}

// Guaranteed valid fallback chain for Cold mode if GPU beam misses a target within max_ops:
// builds target using greedy base-K / binary doubling decomposition from K (always valid!).
CandidateChain build_guaranteed_fallback_chain(
    uint64_t target,
    const std::vector<uint64_t>& sorted_K,
    uint64_t value_limit) {
    CandidateChain ch;
    ch.target = target;
    ch.source = MOD_COLD_FALLBACK;
    std::unordered_set<uint64_t> avail(sorted_K.begin(), sorted_K.end());
    auto emit = [&](Op op, uint64_t a, uint64_t b) -> uint64_t {
        uint64_t out = 0ULL;
        if (!eval_op(op, a, b, value_limit, out)) {
            throw std::runtime_error("fallback chain invalid op");
        }
        if (avail.insert(out).second) {
            ch.steps.push_back(StepOp{op, a, b, out});
        }
        return out;
    };

    if (avail.count(target)) {
        ch.net_ops = 0;
        return ch;
    }
    // Ensure 1 is available
    if (!avail.count(1ULL)) {
        uint64_t s0 = sorted_K.front();
        emit(OP_DIV, s0, s0);
    }

    // Quotient-remainder base-K recursive construction: picks the largest multiplier m in avail
    // near sqrt(z) so z = m * q + r shrinks bit-width by half each step (~10-18 ops instead of 70!).
    auto ensure_val = [&](auto& self, uint64_t z) -> uint64_t {
        if (avail.count(z)) return z;
        // 1) Check direct 1-op from avail (fast scan over sorted_K)
        for (uint64_t k : sorted_K) {
            if (z > k && avail.count(z - k)) return emit(OP_ADD, z - k, k);
            if (k > z && avail.count(k - z)) return emit(OP_SUB, k, k - z);
            if (k >= 2ULL && (z % k) == 0ULL && avail.count(z / k)) return emit(OP_MUL, z / k, k);
        }
        // 2) For small z, binary doubling
        if (z <= 128ULL) {
            if ((z & 1ULL) == 0ULL) {
                uint64_t h = self(self, z >> 1);
                return emit(OP_ADD, h, h);
            }
            uint64_t prev = self(self, z - 1ULL);
            return emit(OP_ADD, prev, 1ULL);
        }
        // 3) Pick best m in sorted_K near isqrt(z) (with 2 <= m <= z / 2) to split z = m * q + r
        uint64_t rt = isqrt64(z);
        uint64_t best_m = 0ULL;
        uint64_t best_dist = std::numeric_limits<uint64_t>::max();
        for (uint64_t k : sorted_K) {
            if (k < 2ULL || k > (z >> 1)) continue;
            uint64_t dist = (k > rt) ? (k - rt) : (rt - k);
            if (dist < best_dist) { best_dist = dist; best_m = k; }
        }
        if (best_m >= 2ULL) {
            uint64_t q = z / best_m;
            uint64_t r = z % best_m;
            uint64_t qv = self(self, q);
            uint64_t prod = emit(OP_MUL, qv, best_m);
            if (r == 0ULL) return prod;
            uint64_t rv = self(self, r);
            return emit(OP_ADD, prod, rv);
        }
        if ((z & 1ULL) == 0ULL) {
            uint64_t h = self(self, z >> 1);
            return emit(OP_ADD, h, h);
        }
        uint64_t prev = self(self, z - 1ULL);
        return emit(OP_ADD, prev, 1ULL);
    };

    ensure_val(ensure_val, target);
    ch.net_ops = static_cast<int>(ch.steps.size());
    return ch;
}

// Build a clean ~24-op geometric + small-constant seed from puzzle.starting_values
SsaDag build_clean_cold_seed(const santa2026::Puzzle& puzzle, int target_seed_ops = 24) {
    SsaDag dag;
    const int S = static_cast<int>(puzzle.starting_values.size());
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    dag.n_starts = S;
    std::unordered_map<uint64_t, int> val_to_id;

    for (int i = 0; i < S; ++i) {
        uint64_t v = static_cast<uint64_t>(puzzle.starting_values[i]);
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, v, true});
        val_to_id.emplace(v, i);
    }

    auto add_op = [&](Op op, uint64_t a, uint64_t b) -> uint64_t {
        if (static_cast<int>(dag.nodes.size()) - S >= target_seed_ops) return 0ULL;
        auto ita = val_to_id.find(a);
        auto itb = val_to_id.find(b);
        if (ita == val_to_id.end() || itb == val_to_id.end()) return 0ULL;
        uint64_t out = 0ULL;
        if (!eval_op(op, a, b, L, out)) return 0ULL;
        if (val_to_id.find(out) != val_to_id.end()) return out;
        int nid = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(SsaNode{op, ita->second, itb->second, out, false});
        val_to_id.emplace(out, nid);
        return out;
    };

    // 1) Ensure 1 is in seed
    if (!val_to_id.count(1ULL)) {
        add_op(OP_DIV, dag.nodes[0].val, dag.nodes[0].val);
    }
    // 2) Small constants: 2, 3, 4, 5, 7, 8, 9, 11, 13, 16, 17, 23, 32
    auto try_build_small = [&](uint64_t want) {
        if (val_to_id.count(want) || want > L) return;
        // Check 1-op from current seed
        std::vector<uint64_t> vals;
        vals.reserve(dag.nodes.size());
        for (const auto& nd : dag.nodes) vals.push_back(nd.val);
        for (uint64_t a : vals) {
            for (uint64_t b : vals) {
                uint64_t out = 0ULL;
                if (eval_op(OP_ADD, a, b, L, out) && out == want) { add_op(OP_ADD, a, b); return; }
                if (eval_op(OP_SUB, a, b, L, out) && out == want) { add_op(OP_SUB, a, b); return; }
                if (eval_op(OP_MUL, a, b, L, out) && out == want) { add_op(OP_MUL, a, b); return; }
                if (eval_op(OP_DIV, a, b, L, out) && out == want) { add_op(OP_DIV, a, b); return; }
            }
        }
    };
    const uint64_t smalls[] = {2, 3, 4, 5, 7, 8, 9, 11, 13, 16, 17, 25, 32, 64};
    for (uint64_t w : smalls) {
        if (static_cast<int>(dag.nodes.size()) - S >= 10) break;
        try_build_small(w);
    }

    // 3) Geometric squaring + cross-product ladder spanning log-spaced bit widths up to L
    // Gives dense D1/D2/D3 coverage across the full [1 .. L] dynamic range!
    uint64_t p2 = val_to_id.count(16ULL) ? 16ULL : (val_to_id.count(8ULL) ? 8ULL : (val_to_id.count(4ULL) ? 4ULL : 2ULL));
    if (val_to_id.count(p2)) {
        uint64_t cur = p2;
        while (static_cast<int>(dag.nodes.size()) - S < target_seed_ops - 6) {
            uint64_t nxt = add_op(OP_MUL, cur, cur);
            if (nxt == 0ULL) break;
            cur = nxt;
        }
    }
    // Fill remaining seed slots with diverse cross-bit products (3-powers, 5-powers, mid-bit values)
    const int max_bits = bit_len(L);
    std::vector<int> want_bits;
    for (int b = 7; b < max_bits - 2; b += std::max(3, max_bits / 10)) want_bits.push_back(b);
    for (int wb : want_bits) {
        if (static_cast<int>(dag.nodes.size()) - S >= target_seed_ops) break;
        // Check if we already have a value in [wb-1, wb+1] bits
        bool covered = false;
        for (const auto& nd : dag.nodes) {
            int bl = bit_len(nd.val);
            if (std::abs(bl - wb) <= 1) { covered = true; break; }
        }
        if (covered) continue;
        // Pick best product a * b closest to 2^wb
        uint64_t best_a = 0, best_b = 0;
        double best_err = 1e9;
        for (const auto& na : dag.nodes) {
            for (const auto& nb : dag.nodes) {
                uint64_t p = 0ULL;
                if (!mul_le_limit(na.val, nb.val, L, p)) continue;
                if (val_to_id.count(p)) continue;
                double err = std::abs(std::log2(static_cast<double>(p)) - static_cast<double>(wb));
                if (err < best_err) {
                    best_err = err;
                    best_a = na.val;
                    best_b = nb.val;
                }
            }
        }
        if (best_a > 0) add_op(OP_MUL, best_a, best_b);
    }

    return dag;
}

}  // namespace

// ---------------- Public API ----------------

bool lift_program_to_dag(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    SsaDag& out_dag) {
    const int S = static_cast<int>(puzzle.starting_values.size());
    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    out_dag.n_starts = S;
    out_dag.nodes.clear();
    out_dag.nodes.reserve(static_cast<size_t>(S) + prog.size());

    std::vector<int> reg_node(static_cast<size_t>(R), -1);
    for (int i = 0; i < S; ++i) {
        out_dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(puzzle.starting_values[i]), true});
        reg_node[i] = i;
    }

    for (const auto& ins : prog) {
        if (ins.i < 0 || ins.i >= R || ins.j < 0 || ins.j >= R || ins.d < 0 || ins.d >= R) return false;
        int na = reg_node[ins.i];
        int nb = reg_node[ins.j];
        if (na < 0 || nb < 0) return false;
        Op op = char_to_op(ins.op);
        uint64_t out = 0ULL;
        if (!eval_op(op, out_dag.nodes[na].val, out_dag.nodes[nb].val, L, out)) return false;
        int nid = static_cast<int>(out_dag.nodes.size());
        out_dag.nodes.push_back(SsaNode{op, na, nb, out, false});
        reg_node[ins.d] = nid;
    }
    return true;
}

SsaDag run_dce(const santa2026::Puzzle& puzzle, const SsaDag& dag) {
    const int N = static_cast<int>(dag.nodes.size());
    std::vector<uint8_t> keep(static_cast<size_t>(N), 0U);
    for (int i = 0; i < dag.n_starts && i < N; ++i) keep[i] = 1U;

    std::unordered_set<uint64_t> tset;
    for (int64_t t : puzzle.targets) tset.insert(static_cast<uint64_t>(t));

    // Pick first occurrence of each target as root
    std::unordered_set<uint64_t> rooted;
    std::vector<int> st;
    for (int u = 0; u < N; ++u) {
        uint64_t v = dag.nodes[u].val;
        if (tset.count(v) && rooted.insert(v).second) {
            if (!keep[u]) { keep[u] = 1U; st.push_back(u); }
        }
    }
    while (!st.empty()) {
        int u = st.back();
        st.pop_back();
        if (dag.nodes[u].is_start) continue;
        int a = dag.nodes[u].pred_a;
        int b = dag.nodes[u].pred_b;
        if (a >= 0 && !keep[a]) { keep[a] = 1U; st.push_back(a); }
        if (b >= 0 && !keep[b]) { keep[b] = 1U; st.push_back(b); }
    }

    SsaDag clean;
    clean.n_starts = dag.n_starts;
    std::vector<int> remap(static_cast<size_t>(N), -1);
    for (int u = 0; u < N; ++u) {
        if (!keep[u]) continue;
        SsaNode nd = dag.nodes[u];
        if (!nd.is_start) {
            nd.pred_a = remap[nd.pred_a];
            nd.pred_b = remap[nd.pred_b];
        }
        remap[u] = static_cast<int>(clean.nodes.size());
        clean.nodes.push_back(nd);
    }
    return clean;
}

bool schedule_and_verify_dag(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag,
    uint64_t seed,
    bool thorough_fallback,
    int max_recomp_fallback,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr) {
    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);
    reg_sched::FixedDag fd = dag_to_fixed_dag(puzzle, dag);

    auto try_fixed = [&](reg_sched::Mode mode, double budget_ms, bool early_stop, int max_recomp) -> bool {
        reg_sched::ScheduleOptions opts;
        opts.mode = mode;
        opts.target_registers = puzzle.registers;
        opts.early_stop_at_target = early_stop;
        opts.allow_cross_recipes = false;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = true;
        opts.max_recomputations = max_recomp;
        opts.time_budget_ms = budget_ms;
        opts.seed = seed;
        opts.verify = true;
        opts.check_competition_limits = true;

        reg_sched::ScheduleResult sr = reg_sched::schedule_fixed_dag(spec, fd, opts);
        if (!sr.feasible || !sr.verified) return false;
        auto prog = from_sched_prog(sr.program);
        auto vr = santa2026::verify_program(puzzle, prog, true);
        if (!vr.valid || vr.peak_live_regs > puzzle.registers) return false;
        out_prog = std::move(prog);
        out_vr = std::move(vr);
        return true;
    };

    auto try_valset = [&](double budget_ms, int max_recomp) -> bool {
        std::vector<uint64_t> vset;
        vset.reserve(dag.nodes.size());
        for (const auto& nd : dag.nodes) vset.push_back(nd.val);
        std::sort(vset.begin(), vset.end());
        vset.erase(std::unique(vset.begin(), vset.end()), vset.end());

        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Thorough;
        opts.target_registers = puzzle.registers;
        opts.early_stop_at_target = true;
        opts.allow_cross_recipes = true;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = true;
        opts.max_recomputations = max_recomp;
        opts.time_budget_ms = budget_ms;
        opts.seed = seed + 77ULL;
        opts.verify = true;
        opts.check_competition_limits = true;

        reg_sched::ScheduleResult sr = reg_sched::schedule_value_set(spec, vset, opts);
        if (!sr.feasible || !sr.verified) return false;
        auto prog = from_sched_prog(sr.program);
        auto vr = santa2026::verify_program(puzzle, prog, true);
        if (!vr.valid || vr.peak_live_regs > puzzle.registers) return false;
        out_prog = std::move(prog);
        out_vr = std::move(vr);
        return true;
    };

    if (try_fixed(reg_sched::Mode::Fast, 30.0, false, 0)) return true;
    if (thorough_fallback) {
        if (try_fixed(reg_sched::Mode::Thorough, 350.0, true, 0)) return true;
        if (try_valset(350.0, 0)) return true;
    }
    if (max_recomp_fallback > 0) {
        if (try_fixed(reg_sched::Mode::Thorough, 450.0, true, max_recomp_fallback)) return true;
        if (try_valset(500.0, max_recomp_fallback)) return true;
        if (try_fixed(reg_sched::Mode::Thorough, 600.0, true, max_recomp_fallback * 2)) return true;
    }
    return false;
}

// ---------------- Warm Iterative Fixed-Point + 2-Target Pair Rip-Out ----------------

SolveReport solve_warm(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& init_prog,
    GpuBeamMitmEngine& engine,
    const SolverConfig& cfg) {
    auto t_start = std::chrono::steady_clock::now();
    auto elapsed_sec = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    SolveReport rep;
    rep.puzzle_id = puzzle.id;
    rep.mode = "warm";

    auto init_vr = santa2026::verify_program(puzzle, init_prog, true);
    if (!init_vr.valid) {
        rep.error = "Invalid init_prog: " + init_vr.error;
        return rep;
    }

    rep.valid = true;
    rep.init_ops = init_vr.length;
    rep.init_peak = init_vr.peak_live_regs;
    rep.final_ops = init_vr.length;
    rep.final_peak = init_vr.peak_live_regs;
    rep.best_program = init_prog;

    SsaDag cur_dag;
    if (!lift_program_to_dag(puzzle, init_prog, cur_dag)) {
        rep.error = "Failed to lift init_prog to SSA";
        return rep;
    }
    cur_dag = run_dce(puzzle, cur_dag);

    // Check if initial DCE already shrunk anything
    if (static_cast<int>(cur_dag.nodes.size()) - cur_dag.n_starts < rep.final_ops) {
        std::vector<santa2026::Instruction> dce_prog;
        santa2026::VerifyResult dce_vr;
        if (schedule_and_verify_dag(puzzle, cur_dag, cfg.seed, true, 0, dce_prog, dce_vr) &&
            dce_vr.length < rep.final_ops) {
            rep.final_ops = dce_vr.length;
            rep.final_peak = dce_vr.peak_live_regs;
            rep.best_program = std::move(dce_prog);
        }
    }

    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    const int R = puzzle.registers;
    engine.reset_stats();

    uint64_t sched_seed = cfg.seed;

    for (int round = 0; round < cfg.max_rounds && elapsed_sec() < cfg.time_budget_sec * 0.96; ++round) {
        bool round_improved_ops = false;
        bool round_improved_peak = false;
        ++rep.rounds_completed;

        // Initial cross-recipe peak decompression on pk >= R-1 puzzles (round 0 only)
        if (round == 0 && cfg.enable_peak_decompression && rep.final_peak >= R - 1) {
            reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);
            std::vector<uint64_t> vset;
            vset.reserve(cur_dag.nodes.size());
            for (const auto& nd : cur_dag.nodes) vset.push_back(nd.val);
            std::sort(vset.begin(), vset.end());
            vset.erase(std::unique(vset.begin(), vset.end()), vset.end());
            reg_sched::ScheduleOptions copts;
            copts.mode = reg_sched::Mode::Thorough;
            copts.target_registers = R;
            copts.early_stop_at_target = false;
            copts.allow_cross_recipes = true;
            copts.prune_dead_nodes = true;
            copts.minimize_peak_strictly = true;
            copts.max_recomputations = 0;
            copts.time_budget_ms = 500.0;
            copts.seed = ++sched_seed;
            copts.verify = true;
            auto sr = reg_sched::schedule_value_set(spec, vset, copts);
            if (sr.feasible && sr.verified) {
                auto cprog = from_sched_prog(sr.program);
                auto cvr = santa2026::verify_program(puzzle, cprog, true);
                if (cvr.valid && cvr.peak_live_regs <= R &&
                    (cvr.length < rep.final_ops ||
                     (cvr.length == rep.final_ops && cvr.peak_live_regs < rep.final_peak))) {
                    if (cvr.length < rep.final_ops) {
                        int saved = rep.final_ops - cvr.length;
                        rep.attribution["reg_sched_cross_recipe"].wins += 1;
                        rep.attribution["reg_sched_cross_recipe"].ops_saved += saved;
                    } else {
                        ++rep.peak_decompress_wins;
                    }
                    rep.final_ops = cvr.length;
                    rep.final_peak = cvr.peak_live_regs;
                    rep.best_program = std::move(cprog);
                    lift_program_to_dag(puzzle, rep.best_program, cur_dag);
                    cur_dag = run_dce(puzzle, cur_dag);
                }
            }
        }

        // ---- Phase A: Single-Target Multi-Module Rip-Out (with Liveness-Penalty Ranking + K_win fallback) ----
        ConeAnalysis ca = analyze_cones(puzzle, cur_dag);
        DagLiveness cur_live = compute_dag_liveness(cur_dag);
        const int NT = static_cast<int>(ca.unique_targets.size());
        std::vector<int> order(static_cast<size_t>(NT));
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (ca.excl_cost[a] != ca.excl_cost[b]) return ca.excl_cost[a] > ca.excl_cost[b];
            return ca.unique_targets[a] > ca.unique_targets[b];
        });

        for (int ti_ord = 0; ti_ord < NT && elapsed_sec() < cfg.time_budget_sec * 0.85; ++ti_ord) {
            if (ti_ord > 0 && (round_improved_ops || round_improved_peak)) {
                ca = analyze_cones(puzzle, cur_dag);
                cur_live = compute_dag_liveness(cur_dag);
            }
            int ti = order[ti_ord];
            if (ti >= static_cast<int>(ca.excl_cost.size())) continue;
            int ex = ca.excl_cost[ti];
            if (ex <= 1) continue;
            uint64_t T = ca.unique_targets[ti];
            int anchor_step = std::max(0, ca.target_node[ti] - cur_dag.n_starts);

            // Build kept DAG without target ti's exclusive cone
            std::vector<uint8_t> rmask(cur_dag.nodes.size(), 0U);
            for (int u : ca.excl_nodes[ti]) rmask[u] = 1U;
            SsaDag kept_dag;
            std::vector<uint64_t> K_kept;
            extract_kept(cur_dag, rmask, kept_dag, K_kept);

            const bool allow_eq_peak = cfg.enable_peak_decompression && (rep.final_peak >= R - 1);
            const int max_ops = allow_eq_peak ? ex : (ex - 1);

            auto run_search_on_K = [&](const std::vector<uint64_t>& K_pool, std::vector<CandidateChain>& out_cands) {
                if (K_pool.empty()) return;
                engine.build_index(K_pool, L, false);
                if (cfg.enable_module2) {
                    BeamConfig bcfg;
                    bcfg.beam_width = (ex >= 6) ? std::min(131072, cfg.beam_width * 2) : cfg.beam_width;
                    bcfg.expand_width = (ex >= 6) ? std::min(65536, cfg.expand_width * 2) : cfg.expand_width;
                    bcfg.d1_div_subset = 8192;
                    bcfg.max_chains_out = 32;
                    bcfg.strict_cap_ops = ex - 1;
                    bcfg.enable_d1_peel = true;
                    bcfg.enable_exact_div = true;
                    bcfg.stop_on_strict_win = false;
                    engine.run_backward_beam(T, max_ops, bcfg, out_cands);
                }
                if (cfg.enable_module3 && max_ops >= 5) {
                    int best_so_far = max_ops + 1;
                    for (const auto& c : out_cands) best_so_far = std::min(best_so_far, c.net_ops);
                    if (best_so_far >= ex - 1) {
                        StreamConfig scfg;
                        scfg.max_shift_targets = (ex >= 7) ? 14 : 8;
                        scfg.range_radius = cfg.stream_range_radius;
                        scfg.max_chains_out = 24;
                        scfg.strict_cap_ops = ex - 1;
                        scfg.enable_d2_addsub = true;
                        scfg.enable_d2_shift = (max_ops >= 6);
                        scfg.enable_d2_mulk = true;
                        scfg.enable_7op_mulk = (max_ops >= 7 && ex >= 8);
                        engine.run_full_d2_stream(T, max_ops, scfg, out_cands);
                    }
                }
            };

            auto try_schedule_cands = [&](
                std::vector<CandidateChain>& cands,
                bool& accepted_strict,
                bool& have_eq_peak_win,
                std::vector<santa2026::Instruction>& best_eq_prog,
                santa2026::VerifyResult& best_eq_vr,
                SsaDag& best_eq_dag,
                int& local_strict_rejected) {
                if (cands.empty()) return;
                // Rank by (net_ops, liveness_penalty) so register-compatible chains are tried first!
                struct RankedCand { int idx; int net; int lpen; };
                std::vector<RankedCand> rvec;
                rvec.reserve(cands.size());
                for (size_t i = 0; i < cands.size(); ++i) {
                    int lpen = chain_liveness_penalty(cands[i], cur_live, anchor_step, R);
                    rvec.push_back(RankedCand{static_cast<int>(i), cands[i].net_ops, lpen});
                }
                std::sort(rvec.begin(), rvec.end(), [](const RankedCand& a, const RankedCand& b) {
                    if (a.net != b.net) return a.net < b.net;
                    return a.lpen < b.lpen;
                });

                int tried = 0;
                for (const auto& rc : rvec) {
                    const auto& ch = cands[rc.idx];
                    if (tried >= 24) break;
                    if (ch.net_ops > ex) break;
                    if (ch.net_ops == ex && !allow_eq_peak) break;
                    ++tried;

                    SsaDag cand_dag;
                    if (!append_chains_to_dag(puzzle, kept_dag, {&ch}, cand_dag, ca.target_node[ti])) continue;
                    int cand_ops = static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts;
                    if (cand_ops > rep.final_ops) continue;
                    if (cand_ops == rep.final_ops && !allow_eq_peak) continue;

                    const bool is_strict = (cand_ops < rep.final_ops);
                    if (is_strict) ++rep.strict_cands_found;
                    // Allow up to (saved - 1) recomputations on multi-op wins so a -2 op chain can still win -1!
                    int spare_recomp = is_strict ? std::min(4, std::max(0, rep.final_ops - cand_ops - 1)) : 0;

                    std::vector<santa2026::Instruction> prog;
                    santa2026::VerifyResult vr;
                    bool ok = schedule_and_verify_dag(puzzle, cand_dag, ++sched_seed, true, spare_recomp, prog, vr);
                    if (!ok) {
                        if (is_strict) {
                            ++rep.strict_sched_rejected;
                            ++local_strict_rejected;
                        }
                        continue;
                    }

                    if (vr.length < rep.final_ops) {
                        int saved = rep.final_ops - vr.length;
                        rep.final_ops = vr.length;
                        rep.final_peak = vr.peak_live_regs;
                        rep.best_program = std::move(prog);
                        lift_program_to_dag(puzzle, rep.best_program, cur_dag);
                        cur_dag = run_dce(puzzle, cur_dag);
                        auto& attr = rep.attribution[source_module_name(ch.source)];
                        attr.wins += 1;
                        attr.ops_saved += saved;
                        round_improved_ops = true;
                        accepted_strict = true;
                        return;
                    } else if (allow_eq_peak && vr.length == rep.final_ops && vr.peak_live_regs < rep.final_peak) {
                        if (!have_eq_peak_win || vr.peak_live_regs < best_eq_vr.peak_live_regs) {
                            have_eq_peak_win = true;
                            best_eq_prog = std::move(prog);
                            best_eq_vr = vr;
                            best_eq_dag = std::move(cand_dag);
                        }
                    }
                }
            };

            std::vector<CandidateChain> cands;
            run_search_on_K(K_kept, cands);

            bool accepted_strict = false;
            bool have_eq_peak_win = false;
            std::vector<santa2026::Instruction> best_eq_prog;
            santa2026::VerifyResult best_eq_vr;
            SsaDag best_eq_dag;
            int local_strict_rejected = 0;

            try_schedule_cands(cands, accepted_strict, have_eq_peak_win,
                               best_eq_prog, best_eq_vr, best_eq_dag, local_strict_rejected);

            // Zero-Peak-Extension K_safe Retry on pk >= R-2 puzzles when Full-K hits were blocked by 48-reg peak!
            if (!accepted_strict && rep.final_peak >= R - 2 && local_strict_rejected > 0 &&
                elapsed_sec() < cfg.time_budget_sec * 0.85) {
                const int n_live_ops = static_cast<int>(cur_live.live_at.size());
                std::vector<uint64_t> K_safe;
                K_safe.reserve(K_kept.size());
                for (size_t u = 0; u < kept_dag.nodes.size(); ++u) {
                    uint64_t v = kept_dag.nodes[u].val;
                    if (kept_dag.nodes[u].is_start) { K_safe.push_back(v); continue; }
                    auto it = cur_live.val_span.find(v);
                    if (it == cur_live.val_span.end()) continue;
                    int b = it->second.first;
                    int d = it->second.second;
                    // 1) Already live across anchor_step => ZERO added register pressure!
                    if (anchor_step >= b && anchor_step <= d) {
                        K_safe.push_back(v);
                        continue;
                    }
                    // 2) Within +-30 steps of anchor_step AND crosses ZERO peak steps (live_at >= R-1)
                    if (std::abs(anchor_step - d) <= 30 || std::abs(anchor_step - b) <= 30) {
                        int lo = std::clamp(std::min(anchor_step, d), 0, std::max(0, n_live_ops - 1));
                        int hi = std::clamp(std::max(anchor_step, b), 0, std::max(0, n_live_ops - 1));
                        bool crosses_hot = false;
                        for (int t = lo; t <= hi; ++t) {
                            if (cur_live.live_at[t] >= R - 1) { crosses_hot = true; break; }
                        }
                        if (!crosses_hot) K_safe.push_back(v);
                    }
                }
                std::sort(K_safe.begin(), K_safe.end());
                K_safe.erase(std::unique(K_safe.begin(), K_safe.end()), K_safe.end());
                if (K_safe.size() >= 12 && K_safe.size() < K_kept.size()) {
                    std::vector<CandidateChain> win_cands;
                    run_search_on_K(K_safe, win_cands);
                    int dummy_rej = 0;
                    try_schedule_cands(win_cands, accepted_strict, have_eq_peak_win,
                                       best_eq_prog, best_eq_vr, best_eq_dag, dummy_rej);
                }
            }

            if (!accepted_strict && have_eq_peak_win) {
                rep.final_peak = best_eq_vr.peak_live_regs;
                rep.best_program = std::move(best_eq_prog);
                lift_program_to_dag(puzzle, rep.best_program, cur_dag);
                cur_dag = run_dce(puzzle, cur_dag);
                ++rep.peak_decompress_wins;
                round_improved_peak = true;
            }
        }

        // If single-target pass already gained ops, loop immediately to harvest cascades!
        if (round_improved_ops) continue;

        // ---- Phase B: 2-Target Pair Rip-Out (when single-target reaches local fixed point) ----
        if (!cfg.enable_pair_ripout || elapsed_sec() >= cfg.time_budget_sec * 0.92) {
            if (!round_improved_peak) break;
            continue;
        }

        ca = analyze_cones(puzzle, cur_dag);
        struct PairCand {
            int ti;
            int tj;
            int shared2;
            int joint_excl;
            std::vector<int> r2_nodes;
        };
        std::vector<PairCand> pairs;
        const int NT2 = static_cast<int>(ca.unique_targets.size());
        // Map each reach==2 node to its 2 owning targets
        std::vector<std::vector<int>> node_owners(cur_dag.nodes.size());
        for (int ti = 0; ti < NT2; ++ti) {
            for (int u : ca.cones[ti]) {
                if (ca.reach_count[u] == 2) node_owners[u].push_back(ti);
            }
        }
        std::map<std::pair<int, int>, std::vector<int>> pair_nodes;
        for (size_t u = 0; u < node_owners.size(); ++u) {
            if (node_owners[u].size() == 2) {
                int a = std::min(node_owners[u][0], node_owners[u][1]);
                int b = std::max(node_owners[u][0], node_owners[u][1]);
                pair_nodes[{a, b}].push_back(static_cast<int>(u));
            }
        }
        for (auto& kv : pair_nodes) {
            int a = kv.first.first;
            int b = kv.first.second;
            int sh = static_cast<int>(kv.second.size());
            int jx = ca.excl_cost[a] + ca.excl_cost[b] + sh;
            if (jx >= 4) {
                pairs.push_back(PairCand{a, b, sh, jx, std::move(kv.second)});
            }
        }
        std::sort(pairs.begin(), pairs.end(), [](const PairCand& x, const PairCand& y) {
            if (x.shared2 != y.shared2) return x.shared2 > y.shared2;
            return x.joint_excl > y.joint_excl;
        });
        // Also append top high-excl_cost independent target pairs (shared2==0) for joint-intermediate synergy
        {
            std::vector<int> top_t(static_cast<size_t>(NT2));
            std::iota(top_t.begin(), top_t.end(), 0);
            std::sort(top_t.begin(), top_t.end(), [&](int a, int b) {
                return ca.excl_cost[a] > ca.excl_cost[b];
            });
            int lim = std::min(NT2, 8);
            for (int ii = 0; ii < lim; ++ii) {
                for (int jj = ii + 1; jj < lim; ++jj) {
                    int a = std::min(top_t[ii], top_t[jj]);
                    int b = std::max(top_t[ii], top_t[jj]);
                    if (pair_nodes.count({a, b})) continue;
                    int jx = ca.excl_cost[a] + ca.excl_cost[b];
                    if (jx >= 10) {
                        pairs.push_back(PairCand{a, b, 0, jx, {}});
                    }
                }
            }
        }

        bool pair_improved = false;
        int attempts = 0;
        for (const auto& pc : pairs) {
            if (attempts >= cfg.max_pair_attempts || elapsed_sec() >= cfg.time_budget_sec * 0.94) break;
            ++attempts;

            std::vector<uint8_t> rmask(cur_dag.nodes.size(), 0U);
            for (int u : ca.excl_nodes[pc.ti]) rmask[u] = 1U;
            for (int u : ca.excl_nodes[pc.tj]) rmask[u] = 1U;
            for (int u : pc.r2_nodes) rmask[u] = 1U;

            SsaDag kept_dag;
            std::vector<uint64_t> K_pair;
            extract_kept(cur_dag, rmask, kept_dag, K_pair);
            engine.build_index(K_pair, L, false);

            uint64_t Ta = ca.unique_targets[pc.ti];
            uint64_t Tb = ca.unique_targets[pc.tj];

            for (int ord = 0; ord < 2 && !pair_improved && elapsed_sec() < cfg.time_budget_sec * 0.94; ++ord) {
                uint64_t T1 = (ord == 0) ? Ta : Tb;
                uint64_t T2 = (ord == 0) ? Tb : Ta;
                if (ord == 1) engine.build_index(K_pair, L, false);

                int budget1 = std::min(8, pc.joint_excl - 1);
                if (budget1 < 1) continue;

                std::vector<CandidateChain> c1;
                BeamConfig bcfg;
                bcfg.beam_width = std::min(65536, cfg.beam_width);
                bcfg.expand_width = std::min(32768, cfg.expand_width);
                bcfg.max_chains_out = 6;
                engine.run_backward_beam(T1, budget1, bcfg, c1);
                if (budget1 >= 5 && c1.empty()) {
                    StreamConfig scfg;
                    scfg.max_shift_targets = 8;
                    scfg.range_radius = 48;
                    scfg.max_chains_out = 6;
                    scfg.enable_7op_mulk = false;
                    engine.run_full_d2_stream(T1, budget1, scfg, c1);
                }
                if (c1.empty()) continue;

                std::sort(c1.begin(), c1.end(), [](const CandidateChain& a, const CandidateChain& b) {
                    return a.net_ops < b.net_ops;
                });

                int try_c1 = std::min<int>(static_cast<int>(c1.size()), 4);
                for (int ci = 0; ci < try_c1 && !pair_improved; ++ci) {
                    int rem_budget = pc.joint_excl - c1[ci].net_ops - 1;
                    if (rem_budget < 0) continue;

                    std::vector<uint64_t> K_mid = K_pair;
                    for (const auto& st : c1[ci].steps) K_mid.push_back(st.out);
                    engine.build_index(K_mid, L, false);

                    std::vector<CandidateChain> c2;
                    engine.run_backward_beam(T2, std::min(8, rem_budget), bcfg, c2);
                    if (rem_budget >= 5 && c2.empty()) {
                        StreamConfig scfg;
                        scfg.max_shift_targets = 8;
                        scfg.range_radius = 48;
                        scfg.max_chains_out = 6;
                        scfg.enable_7op_mulk = false;
                        engine.run_full_d2_stream(T2, std::min(8, rem_budget), scfg, c2);
                    }
                    if (c2.empty()) continue;

                    std::sort(c2.begin(), c2.end(), [](const CandidateChain& a, const CandidateChain& b) {
                        return a.net_ops < b.net_ops;
                    });
                    for (size_t cj = 0; cj < std::min<size_t>(c2.size(), 4); ++cj) {
                        if (c1[ci].net_ops + c2[cj].net_ops >= pc.joint_excl) break;
                        SsaDag cand_dag;
                        if (!append_chains_to_dag(puzzle, kept_dag, {&c1[ci], &c2[cj]}, cand_dag)) continue;
                        if (static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts >= rep.final_ops) continue;

                        std::vector<santa2026::Instruction> prog;
                        santa2026::VerifyResult vr;
                        int cand_ops_p = static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts;
                        int spare_p = std::min(4, std::max(0, rep.final_ops - cand_ops_p - 1));
                        if (schedule_and_verify_dag(puzzle, cand_dag, ++sched_seed, true, spare_p, prog, vr) &&
                            vr.length < rep.final_ops) {
                            int saved = rep.final_ops - vr.length;
                            rep.final_ops = vr.length;
                            rep.final_peak = vr.peak_live_regs;
                            rep.best_program = std::move(prog);
                            lift_program_to_dag(puzzle, rep.best_program, cur_dag);
                            cur_dag = run_dce(puzzle, cur_dag);
                            auto& attr = rep.attribution[source_module_name(MOD_PAIR_RIPOUT)];
                            attr.wins += 1;
                            attr.ops_saved += saved;
                            pair_improved = true;
                            break;
                        }
                    }
                }
            }
            if (pair_improved) break;
        }

        if (!pair_improved && !round_improved_peak) {
            break;  // Fixed point reached!
        }
    }

    rep.engine_stats = engine.stats();
    rep.elapsed_sec = elapsed_sec();
    return rep;
}

// ---------------- Clean-Slate Growing-DAG Cold Probe ----------------

SolveReport solve_cold(
    const santa2026::Puzzle& puzzle,
    GpuBeamMitmEngine& engine,
    const SolverConfig& cfg) {
    auto t_start = std::chrono::steady_clock::now();
    auto elapsed_sec = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    SolveReport rep;
    rep.puzzle_id = puzzle.id;
    rep.mode = "cold";
    engine.reset_stats();

    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    const int R = puzzle.registers;

    // Monotone-forgetting Cold growing-DAG attempt:
    //   pool_cap > 0 => once a node leaves active_val_to_id it NEVER re-enters, so
    //                   chronological peak_live <= pool_cap + max_chain_ops <= R AND
    //                   Full D3(K_active) Blocked Bloom stays active across ALL targets!
    //   pool_cap == 0 => full unbounded K_active (higher sharing on <=50b puzzles).
    auto run_cold_attempt = [&](
        int seed_ops,
        int pool_cap,
        double attempt_deadline_sec,
        uint64_t attempt_seed,
        std::vector<santa2026::Instruction>& out_prog,
        santa2026::VerifyResult& out_vr) -> bool {
        SsaDag dag = build_clean_cold_seed(puzzle, seed_ops);
        std::unordered_map<uint64_t, int> active_val_to_id;
        std::unordered_set<uint64_t> covered_vals;
        std::vector<int> target_uses(dag.nodes.size(), 0);
        for (size_t i = 0; i < dag.nodes.size(); ++i) {
            active_val_to_id.emplace(dag.nodes[i].val, static_cast<int>(i));
            covered_vals.insert(dag.nodes[i].val);
        }

        auto evict_to_cap = [&]() {
            if (pool_cap <= 0) return;
            while (static_cast<int>(active_val_to_id.size()) > pool_cap) {
                int victim_id = -1;
                uint64_t victim_val = 0ULL;
                int64_t worst_score = std::numeric_limits<int64_t>::max();
                for (const auto& kv : active_val_to_id) {
                    int id = kv.second;
                    uint64_t v = kv.first;
                    if (dag.nodes[id].is_start) continue;
                    if (v == 1ULL) continue;  // keep unit constant for fallback & cheap +1/-1
                    // Prefer evicting oldest, least-reused non-small node
                    int64_t small_bonus = (v <= 32ULL) ? 5000LL : 0LL;
                    int64_t score = static_cast<int64_t>(target_uses[id]) * 2000LL + small_bonus + static_cast<int64_t>(id);
                    if (score < worst_score) {
                        worst_score = score;
                        victim_id = id;
                        victim_val = v;
                    }
                }
                if (victim_id < 0) break;
                active_val_to_id.erase(victim_val);
            }
        };
        evict_to_cap();

        std::vector<uint64_t> uncovered;
        {
            std::vector<uint64_t> ut;
            for (int64_t t : puzzle.targets) ut.push_back(static_cast<uint64_t>(t));
            std::sort(ut.begin(), ut.end());
            ut.erase(std::unique(ut.begin(), ut.end()), ut.end());
            for (uint64_t t : ut) {
                if (!covered_vals.count(t)) uncovered.push_back(t);
            }
        }

        while (!uncovered.empty()) {
            std::vector<uint64_t> cur_K;
            cur_K.reserve(active_val_to_id.size());
            for (const auto& kv : active_val_to_id) cur_K.push_back(kv.first);
            std::sort(cur_K.begin(), cur_K.end());

            engine.build_index(cur_K, L, true);

            CandidateChain best_chain;
            int best_cost = 999;
            int best_idx = -1;

            std::vector<uint8_t> bloom_hits;
            engine.probe_bloom_batch(uncovered, bloom_hits);

            for (size_t i = 0; i < uncovered.size(); ++i) {
                uint64_t T = uncovered[i];
                std::vector<StepOp> st;
                if (engine.resolve_d1(T, st)) {
                    best_chain = CandidateChain{T, std::move(st), 1, MOD_BEAM_K_D1, false};
                    best_cost = 1;
                    best_idx = static_cast<int>(i);
                    break;
                }
                if (bloom_hits[i]) {
                    bool ok = engine.is_d3_active() ? engine.resolve_d3(T, st) : engine.resolve_d2(T, st);
                    if (ok) {
                        CandidateChain ch{T, std::move(st), 0, engine.is_d3_active() ? MOD_BEAM_D3 : MOD_BEAM_D2, false};
                        int net = 0;
                        if (verify_chain_against_K(ch, cur_K, L, net) && net < best_cost) {
                            ch.net_ops = net;
                            best_cost = net;
                            best_chain = std::move(ch);
                            best_idx = static_cast<int>(i);
                        }
                    }
                }
            }

            if (best_idx < 0 || best_cost > 3) {
                std::vector<int> ord(uncovered.size());
                std::iota(ord.begin(), ord.end(), 0);
                std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                    return uncovered[a] < uncovered[b];
                });

                int cap = (best_idx >= 0) ? (best_cost - 1) : 8;
                for (int ui : ord) {
                    if (elapsed_sec() > attempt_deadline_sec && best_idx >= 0) break;
                    uint64_t T = uncovered[ui];
                    std::vector<CandidateChain> cands;
                    BeamConfig bcfg;
                    bcfg.beam_width = (cap >= 7) ? 32768 : 16384;
                    bcfg.expand_width = (cap >= 7) ? 16384 : 8192;
                    bcfg.d1_div_subset = 4096;
                    bcfg.max_chains_out = 6;
                    bcfg.stop_on_strict_win = true;
                    engine.run_backward_beam(T, cap, bcfg, cands);

                    if (!engine.is_d3_active() && cap >= 5 && cands.empty()) {
                        StreamConfig scfg;
                        scfg.max_shift_targets = 8;
                        scfg.range_radius = 48;
                        scfg.max_chains_out = 4;
                        scfg.enable_7op_mulk = false;
                        engine.run_full_d2_stream(T, cap, scfg, cands);
                    }

                    for (auto& ch : cands) {
                        if (ch.net_ops < best_cost) {
                            best_cost = ch.net_ops;
                            best_chain = std::move(ch);
                            best_idx = ui;
                            cap = best_cost - 1;
                        }
                    }
                    if (best_cost <= 3) break;
                }
            }

            if (best_idx < 0) {
                int sm = 0;
                for (size_t i = 1; i < uncovered.size(); ++i) {
                    if (uncovered[i] < uncovered[sm]) sm = static_cast<int>(i);
                }
                std::vector<CandidateChain> deep_cands;
                BeamConfig dcfg;
                dcfg.beam_width = 65536;
                dcfg.expand_width = 32768;
                dcfg.max_chains_out = 2;
                dcfg.stop_on_strict_win = true;
                engine.run_backward_beam(uncovered[sm], 9, dcfg, deep_cands);
                if (!deep_cands.empty()) {
                    best_idx = sm;
                    best_chain = std::move(deep_cands[0]);
                    best_cost = best_chain.net_ops;
                } else {
                    best_idx = sm;
                    best_chain = build_guaranteed_fallback_chain(uncovered[sm], cur_K, L);
                    best_cost = best_chain.net_ops;
                }
            }

            // Append winning chain using ONLY active_val_to_id (monotone-forgetting!)
            for (const auto& st : best_chain.steps) {
                if (active_val_to_id.count(st.out)) continue;
                int ia = active_val_to_id.at(st.a);
                int ib = active_val_to_id.at(st.b);
                ++target_uses[ia];
                ++target_uses[ib];
                int nid = static_cast<int>(dag.nodes.size());
                dag.nodes.push_back(SsaNode{st.op, ia, ib, st.out, false});
                target_uses.push_back(0);
                active_val_to_id.emplace(st.out, nid);
                covered_vals.insert(st.out);
            }

            evict_to_cap();

            uncovered.erase(
                std::remove_if(uncovered.begin(), uncovered.end(), [&](uint64_t t) {
                    return covered_vals.count(t) > 0;
                }),
                uncovered.end());
        }

        dag = run_dce(puzzle, dag);
        return schedule_and_verify_dag(puzzle, dag, attempt_seed, true, 16, out_prog, out_vr);
    };

    // Multi-seed Cold portfolio:
    //   1) Register-bounded monotone-forgetting D3 pool (pool_cap=38) -> guaranteed <=48 regs on ALL bit-widths!
    //   2) Full-K unbounded pool (excels on 40b/50b where treewidth naturally fits <=48 regs)
    //   3) Wider register-bounded D3 pool (pool_cap=42) if time permits
    struct AttemptSpec { int seed_ops; int pool_cap; double deadline_frac; };
    const int safe_cap1 = std::max(24, R - 10);  // 38 for R=48
    const int safe_cap2 = std::max(28, R - 6);   // 42 for R=48
    const std::vector<AttemptSpec> attempts = {
        {18, safe_cap1, 0.25},
        {24, 0,         0.42},
        {22, safe_cap2, 0.56},
    };

    bool have_cold = false;
    std::vector<santa2026::Instruction> best_cold_prog;
    santa2026::VerifyResult best_cold_vr{};

    for (size_t ai = 0; ai < attempts.size(); ++ai) {
        if (have_cold && elapsed_sec() > cfg.time_budget_sec * attempts[ai].deadline_frac * 0.85) continue;
        std::vector<santa2026::Instruction> cand_prog;
        santa2026::VerifyResult cand_vr;
        bool ok = run_cold_attempt(
            attempts[ai].seed_ops,
            attempts[ai].pool_cap,
            cfg.time_budget_sec * attempts[ai].deadline_frac,
            cfg.seed + static_cast<uint64_t>(ai) * 101ULL,
            cand_prog,
            cand_vr);
        if (ok && (!have_cold || cand_vr.length < best_cold_vr.length ||
                   (cand_vr.length == best_cold_vr.length && cand_vr.peak_live_regs < best_cold_vr.peak_live_regs))) {
            have_cold = true;
            best_cold_prog = std::move(cand_prog);
            best_cold_vr = cand_vr;
        }
    }

    if (!have_cold) {
        rep.error = "Cold DAG failed 48-register scheduling";
        rep.elapsed_sec = elapsed_sec();
        return rep;
    }

    rep.valid = true;
    rep.cold_raw_ops = best_cold_vr.length;
    rep.cold_raw_peak = best_cold_vr.peak_live_regs;
    rep.init_ops = best_cold_vr.length;
    rep.init_peak = best_cold_vr.peak_live_regs;
    rep.final_ops = best_cold_vr.length;
    rep.final_peak = best_cold_vr.peak_live_regs;
    rep.best_program = best_cold_prog;
    EngineStats grow_stats = engine.stats();

    // 4) Run Warm compression passes with remaining time budget
    double rem_sec = cfg.time_budget_sec - elapsed_sec();
    if (rem_sec > 3.0) {
        SolverConfig wcfg = cfg;
        wcfg.time_budget_sec = rem_sec;
        wcfg.max_rounds = 10;
        SolveReport wrep = solve_warm(puzzle, best_cold_prog, engine, wcfg);
        if (wrep.valid && (wrep.final_ops < rep.final_ops ||
                           (wrep.final_ops == rep.final_ops && wrep.final_peak < rep.final_peak))) {
            rep.final_ops = wrep.final_ops;
            rep.final_peak = wrep.final_peak;
            rep.best_program = std::move(wrep.best_program);
            rep.attribution = std::move(wrep.attribution);
            rep.rounds_completed = wrep.rounds_completed;
            rep.peak_decompress_wins = wrep.peak_decompress_wins;
        }
        rep.strict_cands_found = wrep.strict_cands_found;
        rep.strict_sched_rejected = wrep.strict_sched_rejected;
        // Accumulate engine stats
        rep.engine_stats.bloom_build_ms = grow_stats.bloom_build_ms + wrep.engine_stats.bloom_build_ms;
        rep.engine_stats.beam_ms = grow_stats.beam_ms + wrep.engine_stats.beam_ms;
        rep.engine_stats.stream_ms = grow_stats.stream_ms + wrep.engine_stats.stream_ms;
        rep.engine_stats.bloom_builds = grow_stats.bloom_builds + wrep.engine_stats.bloom_builds;
        rep.engine_stats.beam_calls = grow_stats.beam_calls + wrep.engine_stats.beam_calls;
        rep.engine_stats.stream_calls = grow_stats.stream_calls + wrep.engine_stats.stream_calls;
        rep.engine_stats.beam_raw_hits = grow_stats.beam_raw_hits + wrep.engine_stats.beam_raw_hits;
        rep.engine_stats.beam_verified_hits = grow_stats.beam_verified_hits + wrep.engine_stats.beam_verified_hits;
        rep.engine_stats.stream_raw_hits = grow_stats.stream_raw_hits + wrep.engine_stats.stream_raw_hits;
        rep.engine_stats.stream_verified_hits = grow_stats.stream_verified_hits + wrep.engine_stats.stream_verified_hits;
    } else {
        rep.engine_stats = grow_stats;
    }

    rep.elapsed_sec = elapsed_sec();
    return rep;
}

}  // namespace beam_mitm
