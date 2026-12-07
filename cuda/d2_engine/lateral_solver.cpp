#include "lateral_solver.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <unordered_map>
#include <unordered_set>

#include "num_theory.hpp"
#include "reg_sched.hpp"
#include "seed_constructor.hpp"

namespace d2_engine {

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_sec_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

inline double elapsed_ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::vector<uint64_t> extract_value_set(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog) {
    std::array<uint64_t, 64> regs{};
    std::unordered_set<uint64_t> vals;
    vals.reserve(prog.size() + puzzle.starting_values.size() + 16);
    for (size_t i = 0; i < puzzle.starting_values.size(); ++i) {
        uint64_t v = static_cast<uint64_t>(puzzle.starting_values[i]);
        regs[i] = v;
        vals.insert(v);
    }
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    for (const auto& ins : prog) {
        uint64_t a = regs[ins.i];
        uint64_t b = regs[ins.j];
        OpCode op = OP_ADD;
        if (ins.op == '+') op = OP_ADD;
        else if (ins.op == '-') op = OP_SUB;
        else if (ins.op == '*') op = OP_MUL;
        else op = OP_DIV;
        uint64_t res = 0;
        if (eval_op_u64(op, a, b, L, res)) {
            regs[ins.d] = res;
            vals.insert(res);
        }
    }
    std::vector<uint64_t> out(vals.begin(), vals.end());
    std::sort(out.begin(), out.end());
    return out;
}

uint64_t hash_sorted_vec(const std::vector<uint64_t>& v) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(v.size());
    for (uint64_t x : v) {
        h ^= sm64(x + 0x517cc1b727220a95ULL);
        h = (h << 13) | (h >> 51);
        h *= 0x94d049bb133111ebULL;
    }
    return h;
}

struct FastU64Set {
    std::vector<uint64_t> keys;
    size_t mask = 0;

    void init(size_t expected) {
        size_t cap = 64;
        while (cap < expected * 3) cap <<= 1;
        keys.assign(cap, 0ULL);
        mask = cap - 1;
    }

    bool insert(uint64_t k) {
        size_t idx = static_cast<size_t>(sm64(k)) & mask;
        while (keys[idx] != 0ULL) {
            if (keys[idx] == k) return false;
            idx = (idx + 1) & mask;
        }
        keys[idx] = k;
        return true;
    }

    bool contains(uint64_t k) const {
        if (k == 0ULL || keys.empty()) return false;
        size_t idx = static_cast<size_t>(sm64(k)) & mask;
        while (keys[idx] != 0ULL) {
            if (keys[idx] == k) return true;
            idx = (idx + 1) & mask;
        }
        return false;
    }
};

// Reverse-adjacency reachability graph for O(E_active) ~10us BFS queries!
struct FastReachGraph {
    int N = 0;
    const reg_sched::ValueGraph* vg = nullptr;
    struct Edge {
        int out_node;
        int other_op;
    };
    std::vector<std::vector<Edge>> uses;  // operand -> list of (out_node, other_operand)

    void init(const reg_sched::ValueGraph& g) {
        vg = &g;
        N = static_cast<int>(g.values.size());
        uses.assign(N, {});
        for (int i = 0; i < N; ++i) {
            if (g.is_start[i]) continue;
            for (const auto& rec : g.recipes[i]) {
                uses[rec.a].push_back(Edge{i, rec.b});
                if (rec.b != rec.a) {
                    uses[rec.b].push_back(Edge{i, rec.a});
                }
            }
        }
    }

    bool check_reachable(
        const std::vector<uint8_t>& excluded,
        const std::vector<int>& required_targets,
        std::vector<int>& out_pred_a,
        std::vector<int>& out_pred_b,
        std::vector<uint8_t>& out_reached) const {
        out_reached.assign(N, 0);
        out_pred_a.assign(N, -1);
        out_pred_b.assign(N, -1);

        std::vector<int> q;
        q.reserve(N);
        int n_starts = 0;
        for (int i = 0; i < N; ++i) {
            if (vg->is_start[i] && !excluded[i]) {
                out_reached[i] = 1;
                q.push_back(i);
                ++n_starts;
            }
        }
        if (vg->has_unit_zero_dep && vg->unit_node >= 0 && !excluded[vg->unit_node] && n_starts > 0) {
            if (!out_reached[vg->unit_node]) {
                out_reached[vg->unit_node] = 1;
                q.push_back(vg->unit_node);
            }
        }

        size_t head = 0;
        while (head < q.size()) {
            int u = q[head++];
            for (const auto& e : uses[u]) {
                int v = e.out_node;
                if (out_reached[v] || excluded[v]) continue;
                if (out_reached[e.other_op]) {
                    out_reached[v] = 1;
                    out_pred_a[v] = u;
                    out_pred_b[v] = e.other_op;
                    q.push_back(v);
                }
            }
        }

        for (int t : required_targets) {
            if (excluded[t] || !out_reached[t]) return false;
        }
        return true;
    }
};

// ============================================================================
// v6 Exact SSA-Preserving Splice, Liveness-Windowed K, & Belady Remat Rescue
// ============================================================================

struct ValOp {
    char op;
    uint64_t a;
    uint64_t b;
    uint64_t out;
};

// SSA instruction referencing explicit SSA node IDs:
//   id in [0, S-1]   -> starting_values[id]
//   id == S + step   -> output of seq[step]
struct SsaOp {
    char op;
    int id_a;
    int id_b;
    uint64_t val;
};

struct SsaLiveness {
    int n_starts = 0;
    int peak = 0;
    int over_sum = 0;          // sum_{t} max(0, live_at[t] - R)
    std::vector<int> birth;    // -1 for starts, step for S + step
    std::vector<int> death;    // last reading step, or -1 if never read
    std::vector<int> live_at;  // exact registers needed at step t
};

inline OpCode char_to_opcode(char c) {
    if (c == '+') return OP_ADD;
    if (c == '-') return OP_SUB;
    if (c == '*') return OP_MUL;
    return OP_DIV;
}

inline reg_sched::Op char_to_sched_op(char c) {
    if (c == '+') return reg_sched::Op::Add;
    if (c == '-') return reg_sched::Op::Sub;
    if (c == '*') return reg_sched::Op::Mul;
    return reg_sched::Op::Div;
}

// Exact O(M) SSA liveness evaluation matching linear-scan register allocation bit-for-bit!
SsaLiveness compute_ssa_liveness(
    int n_starts,
    int R,
    const std::vector<SsaOp>& seq) {
    const int M = static_cast<int>(seq.size());
    const int N = n_starts + M;
    SsaLiveness st;
    st.n_starts = n_starts;
    st.birth.assign(N, -1);
    st.death.assign(N, -1);
    st.live_at.assign(M, 0);

    for (int step = 0; step < M; ++step) {
        st.birth[n_starts + step] = step;
        int ia = seq[step].id_a;
        int ib = seq[step].id_b;
        if (ia >= 0 && ia < N) st.death[ia] = std::max(st.death[ia], step);
        if (ib >= 0 && ib < N) st.death[ib] = std::max(st.death[ib], step);
    }

    int live = 0;
    for (int k = 0; k < n_starts; ++k) {
        if (st.death[k] >= 0) ++live;
    }
    int peak = live;
    int over_sum = 0;

    for (int step = 0; step < M; ++step) {
        int ia = seq[step].id_a;
        int ib = seq[step].id_b;
        int u = n_starts + step;
        bool dead_a = (st.death[ia] == step);
        bool dead_b = (st.death[ib] == step && ib != ia);

        int step_peak = live + ((!dead_a && !dead_b) ? 1 : 0);
        st.live_at[step] = step_peak;
        if (step_peak > peak) peak = step_peak;
        if (step_peak > R) over_sum += (step_peak - R);

        if (dead_a) --live;
        if (dead_b) --live;
        if (st.death[u] > step) ++live;
    }
    st.peak = peak;
    st.over_sum = over_sum;
    return st;
}

// Dead-SSA pruning: keeps every target value (preferring latest copy so remat can delete early copy!)
// plus all transitive ancestors, remapping SSA IDs densely.
std::vector<SsaOp> prune_dead_ssa(
    const santa2026::Puzzle& puzzle,
    const std::vector<SsaOp>& seq) {
    const int S = static_cast<int>(puzzle.starting_values.size());
    const int M = static_cast<int>(seq.size());
    const int N = S + M;

    std::unordered_set<uint64_t> start_vals;
    for (int k = 0; k < S; ++k) start_vals.insert(static_cast<uint64_t>(puzzle.starting_values[k]));

    std::unordered_set<uint64_t> need_targets;
    for (int64_t tv : puzzle.targets) {
        uint64_t u = static_cast<uint64_t>(tv);
        if (!start_vals.count(u)) need_targets.insert(u);
    }

    std::vector<uint8_t> keep(N, 0);
    for (int k = 0; k < S; ++k) keep[k] = 1;

    // Pick the LAST producer of each non-start target value so sunk/remat targets let early copies die!
    std::unordered_set<uint64_t> covered;
    for (int step = M - 1; step >= 0; --step) {
        uint64_t v = seq[step].val;
        if (need_targets.count(v) && !covered.count(v)) {
            keep[S + step] = 1;
            covered.insert(v);
        }
    }
    for (int step = M - 1; step >= 0; --step) {
        if (!keep[S + step]) continue;
        int ia = seq[step].id_a;
        int ib = seq[step].id_b;
        if (ia >= 0 && ia < N) keep[ia] = 1;
        if (ib >= 0 && ib < N) keep[ib] = 1;
    }

    std::vector<int> remap(N, -1);
    for (int k = 0; k < S; ++k) remap[k] = k;
    std::vector<SsaOp> out;
    out.reserve(M);
    for (int step = 0; step < M; ++step) {
        if (!keep[S + step]) continue;
        int nid = S + static_cast<int>(out.size());
        remap[S + step] = nid;
        out.push_back(SsaOp{seq[step].op, remap[seq[step].id_a], remap[seq[step].id_b], seq[step].val});
    }
    return out;
}

// Allocate exact <= R registers to an SSA sequence and strictly verify via santa2026::verify_program!
bool alloc_ssa_linear_scan(
    const santa2026::Puzzle& puzzle,
    const std::vector<SsaOp>& seq,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak) {
    const int R = puzzle.registers;
    const int S = static_cast<int>(puzzle.starting_values.size());
    const int M = static_cast<int>(seq.size());
    if (R <= 0 || R > 64 || S > R) return false;

    auto lv = compute_ssa_liveness(S, R, seq);
    if (lv.peak > R) return false;

    const int N = S + M;
    std::vector<int> node_to_reg(N, -1);
    std::array<int, 64> reg_owner{};
    reg_owner.fill(-1);

    for (int k = 0; k < S; ++k) {
        if (lv.death[k] >= 0) {
            node_to_reg[k] = k;
            reg_owner[k] = k;
        }
    }

    out_prog.clear();
    out_prog.reserve(M);

    for (int step = 0; step < M; ++step) {
        const auto& ins = seq[step];
        int ia = ins.id_a;
        int ib = ins.id_b;
        int u = S + step;
        if (ia < 0 || ib < 0 || ia >= u || ib >= u) return false;
        int ra = node_to_reg[ia];
        int rb = node_to_reg[ib];
        if (ra < 0 || rb < 0) return false;

        bool dead_a = (lv.death[ia] == step);
        bool dead_b = (lv.death[ib] == step && ib != ia);

        int rd = -1;
        if (dead_a) {
            rd = ra;
        } else if (dead_b) {
            rd = rb;
        } else {
            for (int r = 0; r < R; ++r) {
                if (reg_owner[r] < 0) {
                    rd = r;
                    break;
                }
            }
        }
        if (rd < 0) return false;

        out_prog.push_back(santa2026::Instruction{ins.op, ra, rb, rd});

        if (dead_a) {
            node_to_reg[ia] = -1;
            if (rd != ra) reg_owner[ra] = -1;
        }
        if (dead_b) {
            node_to_reg[ib] = -1;
            if (rd != rb) reg_owner[rb] = -1;
        }

        if (lv.death[u] > step) {
            node_to_reg[u] = rd;
            reg_owner[rd] = u;
        } else {
            // Target or unread output: register immediately free for next step
            reg_owner[rd] = -1;
        }
    }

    auto vr = santa2026::verify_program(puzzle, out_prog, /*compute_diagnostics=*/true);
    if (!vr.valid || vr.peak_live_regs > R) return false;
    out_peak = vr.peak_live_regs;
    return true;
}

// Convert an SSA sequence (with its existing recomputations!) into a reg_sched::FixedDag
reg_sched::FixedDag ssa_to_fixed_dag(
    const santa2026::Puzzle& puzzle,
    const std::vector<SsaOp>& seq) {
    const int S = static_cast<int>(puzzle.starting_values.size());
    const int M = static_cast<int>(seq.size());
    const int N = S + M;

    std::unordered_set<uint64_t> tset;
    for (int64_t tv : puzzle.targets) tset.insert(static_cast<uint64_t>(tv));

    reg_sched::FixedDag fd;
    fd.num_nodes = N;
    fd.values.resize(N);
    fd.is_start.assign(N, false);
    fd.is_target.assign(N, false);
    fd.start_node_ids.resize(S);
    fd.pred_a.assign(N, -1);
    fd.pred_b.assign(N, -1);
    fd.op.assign(N, reg_sched::Op::Add);
    fd.any_defined_unit.assign(N, false);

    std::unordered_set<uint64_t> target_marked;
    for (int k = 0; k < S; ++k) {
        uint64_t sv = static_cast<uint64_t>(puzzle.starting_values[k]);
        fd.values[k] = sv;
        fd.is_start[k] = true;
        fd.start_node_ids[k] = k;
        if (tset.count(sv)) {
            fd.is_target[k] = true;
            target_marked.insert(sv);
        }
    }
    for (int step = 0; step < M; ++step) {
        int u = S + step;
        fd.values[u] = seq[step].val;
        fd.pred_a[u] = seq[step].id_a;
        fd.pred_b[u] = seq[step].id_b;
        fd.op[u] = char_to_sched_op(seq[step].op);
        if (seq[step].val == 1ULL && seq[step].op == '/' && seq[step].id_a == seq[step].id_b && S > 0) {
            fd.any_defined_unit[u] = true;
            fd.pred_a[u] = -1;
            fd.pred_b[u] = -1;
        }
    }
    // Mark latest producer of each remaining target
    for (int step = M - 1; step >= 0; --step) {
        int u = S + step;
        uint64_t v = seq[step].val;
        if (tset.count(v) && !target_marked.count(v)) {
            fd.is_target[u] = true;
            target_marked.insert(v);
        }
    }
    return fd;
}

// Replay base_prog keeping ALL instructions whose values are in `want` (PRESERVING RECOMPUTATIONS!).
// Also records `orig_target_step` = position in base_kept where `tracked_target` was produced in base_prog.
bool lift_kept_ssa_from_base(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& base_prog,
    const std::unordered_set<uint64_t>& want,
    uint64_t tracked_target,
    std::vector<SsaOp>& out_base_kept,
    std::unordered_map<uint64_t, std::vector<int>>& out_val_nodes,
    int& out_orig_target_step) {
    out_base_kept.clear();
    out_val_nodes.clear();
    out_orig_target_step = -1;
    const int S = static_cast<int>(puzzle.starting_values.size());
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    if (S <= 0 || S > 64 || base_prog.empty()) return false;

    std::array<uint64_t, 64> reg_val{};
    std::array<int, 64> reg_kept_ssa{};
    reg_kept_ssa.fill(-1);

    for (int k = 0; k < S; ++k) {
        uint64_t sv = static_cast<uint64_t>(puzzle.starting_values[k]);
        reg_val[k] = sv;
        reg_kept_ssa[k] = k;
        out_val_nodes[sv].push_back(k);
    }

    out_base_kept.reserve(base_prog.size());
    for (const auto& ins : base_prog) {
        if (ins.i < 0 || ins.i >= 64 || ins.j < 0 || ins.j >= 64 || ins.d < 0 || ins.d >= 64) return false;
        uint64_t a = reg_val[ins.i];
        uint64_t b = reg_val[ins.j];
        int sa = reg_kept_ssa[ins.i];
        int sb = reg_kept_ssa[ins.j];
        uint64_t res = 0;
        if (!eval_op_u64(char_to_opcode(ins.op), a, b, L, res)) return false;

        if (tracked_target != 0ULL && res == tracked_target && out_orig_target_step < 0) {
            out_orig_target_step = static_cast<int>(out_base_kept.size());
        }

        reg_val[ins.d] = res;
        // Keep instruction if its output value is wanted and both operand SSA nodes survived
        // (or if res==1 via x/x, allow rebinding to start reg 0 if x was dropped).
        if (want.count(res)) {
            if (sa < 0 && sb < 0 && res == 1ULL && ins.op == '/' && a == b) {
                sa = 0;
                sb = 0;
            }
            if (sa >= 0 && sb >= 0) {
                int new_ssa = S + static_cast<int>(out_base_kept.size());
                out_base_kept.push_back(SsaOp{ins.op, sa, sb, res});
                out_val_nodes[res].push_back(new_ssa);
                reg_kept_ssa[ins.d] = new_ssa;
            } else {
                reg_kept_ssa[ins.d] = -1;
            }
        } else {
            reg_kept_ssa[ins.d] = -1;
        }
    }
    return true;
}

// Build exact spliced SSA sequences for up to 6 placements (preserving base_prog recomputations!)
bool build_spliced_ssa_candidates(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& base_prog,
    const std::vector<uint64_t>& next_V_sorted,
    uint64_t replaced_target,
    std::vector<std::vector<SsaOp>>& out_candidates) {
    out_candidates.clear();
    if (base_prog.empty() || next_V_sorted.empty()) return false;
    const int S = static_cast<int>(puzzle.starting_values.size());
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    std::unordered_set<uint64_t> want(next_V_sorted.begin(), next_V_sorted.end());
    std::vector<SsaOp> base_kept;
    std::unordered_map<uint64_t, std::vector<int>> val_nodes;
    int orig_target_step = -1;
    if (!lift_kept_ssa_from_base(puzzle, base_prog, want, replaced_target,
                                 base_kept, val_nodes, orig_target_step)) {
        return false;
    }

    const int nB = static_cast<int>(base_kept.size());
    auto base_lv = compute_ssa_liveness(S, puzzle.registers, base_kept);

    // Map each available value to its earliest birth step in base_kept (-1 for starts)
    std::unordered_map<uint64_t, int> earliest_def;
    earliest_def.reserve(next_V_sorted.size() * 2 + 16);
    std::vector<uint64_t> avail_vec;
    avail_vec.reserve(next_V_sorted.size() + 16);
    for (const auto& kv : val_nodes) {
        int b_min = base_lv.birth[kv.second.front()];
        earliest_def[kv.first] = b_min;
        avail_vec.push_back(kv.first);
    }

    // Collect missing values (next_V \ vals(base_kept))
    std::vector<uint64_t> todo;
    for (uint64_t v : next_V_sorted) {
        if (!earliest_def.count(v)) todo.push_back(v);
    }
    if (todo.size() > 48) return false;

    std::vector<ValOp> new_ops;
    new_ops.reserve(todo.size());
    std::vector<int> new_earliest;
    new_earliest.reserve(todo.size());

    while (!todo.empty()) {
        bool progressed = false;
        for (size_t ti = 0; ti < todo.size();) {
            uint64_t u = todo[ti];
            bool found = false;
            ValOp best_op{'+', 0, 0, u};
            int best_span = std::numeric_limits<int>::max();
            int best_maxp = -1;

            auto consider = [&](char opc, uint64_t a, uint64_t b) {
                auto ia = earliest_def.find(a);
                auto ib = earliest_def.find(b);
                if (ia == earliest_def.end() || ib == earliest_def.end()) return;
                int pa = ia->second;
                int pb = ib->second;
                int mp = std::max(pa, pb);
                int sp = std::abs(pa - pb);
                if (!found || sp < best_span || (sp == best_span && mp > best_maxp)) {
                    found = true;
                    best_op = ValOp{opc, a, b, u};
                    best_span = sp;
                    best_maxp = mp;
                }
            };

            if (u == 1ULL && !avail_vec.empty()) {
                consider('/', avail_vec.back(), avail_vec.back());
            }
            for (uint64_t a : avail_vec) {
                if (u > a && earliest_def.count(u - a)) consider('+', a, u - a);
                if (u <= L - a && earliest_def.count(u + a)) consider('-', u + a, a);
                if (a > u && earliest_def.count(a - u)) consider('-', a, a - u);
                if (a > 0 && (u % a) == 0ULL && earliest_def.count(u / a)) consider('*', a, u / a);
                if (a > 0 && u <= L / a && earliest_def.count(u * a)) consider('/', u * a, a);
            }

            if (found) {
                new_ops.push_back(best_op);
                new_earliest.push_back(best_maxp);
                earliest_def[u] = best_maxp;
                avail_vec.push_back(u);
                todo.erase(todo.begin() + static_cast<ptrdiff_t>(ti));
                progressed = true;
            } else {
                ++ti;
            }
        }
        if (!progressed) return false;
    }

    if (new_ops.empty()) {
        out_candidates.push_back(prune_dead_ssa(puzzle, base_kept));
        return true;
    }

    // Helper: assemble an SSA sequence given insertion slot [0..nB] for each new_op[k],
    // binding every base operand to the best existing SSA copy defined before its insertion slot!
    auto build_from_slots = [&](const std::vector<int>& slots) {
        std::vector<std::vector<size_t>> buckets(nB + 1);
        for (size_t k = 0; k < new_ops.size(); ++k) {
            int sl = std::max(0, std::min(nB, slots[k]));
            buckets[sl].push_back(k);
        }

        // Map old base_kept SSA IDs -> new combined SSA IDs
        std::vector<int> base_remap(S + nB, -1);
        for (int k = 0; k < S; ++k) base_remap[k] = k;

        // Track currently defined SSA nodes per value (pair<new_ssa_id, orig_base_death>)
        std::unordered_map<uint64_t, std::vector<std::pair<int, int>>> cur_defs;
        cur_defs.reserve(next_V_sorted.size() * 2 + 16);
        for (int k = 0; k < S; ++k) {
            uint64_t sv = static_cast<uint64_t>(puzzle.starting_values[k]);
            cur_defs[sv].push_back({k, base_lv.death[k]});
        }

        auto pick_operand_ssa = [&](uint64_t v, int base_pos) -> int {
            auto it = cur_defs.find(v);
            if (it == cur_defs.end() || it->second.empty()) return -1;
            const auto& vec = it->second;
            // 1. Prefer an SSA node ALREADY LIVE across base_pos (zero live-range extension!)
            for (auto rit = vec.rbegin(); rit != vec.rend(); ++rit) {
                if (rit->second >= base_pos) return rit->first;
            }
            // 2. Otherwise pick the most recently defined SSA node (shortest live extension!)
            return vec.back().first;
        };

        std::vector<SsaOp> seq;
        seq.reserve(nB + new_ops.size());

        auto emit_bucket = [&](int bpos) -> bool {
            for (size_t k : buckets[bpos]) {
                const auto& op = new_ops[k];
                int sa = pick_operand_ssa(op.a, bpos);
                int sb = pick_operand_ssa(op.b, bpos);
                if (sa < 0 || sb < 0) return false;
                int nid = S + static_cast<int>(seq.size());
                seq.push_back(SsaOp{op.op, sa, sb, op.out});
                // New op stays live within this bucket / until consumed
                cur_defs[op.out].push_back({nid, bpos});
            }
            return true;
        };

        if (!emit_bucket(0)) return;
        for (int i = 0; i < nB; ++i) {
            int sa = base_remap[base_kept[i].id_a];
            int sb = base_remap[base_kept[i].id_b];
            if (sa < 0 || sb < 0) return;
            int nid = S + static_cast<int>(seq.size());
            base_remap[S + i] = nid;
            seq.push_back(SsaOp{base_kept[i].op, sa, sb, base_kept[i].val});
            cur_defs[base_kept[i].val].push_back({nid, base_lv.death[S + i]});
            if (!emit_bucket(i + 1)) return;
        }

        out_candidates.push_back(prune_dead_ssa(puzzle, seq));
    };

    int latest = -1;
    for (int e : new_earliest) if (e > latest) latest = e;
    const int ins_lo = std::max(0, std::min(nB, latest + 1));

    // Placement A: Eager (each op right after its max operand)
    {
        std::vector<int> slots(new_ops.size());
        for (size_t k = 0; k < new_ops.size(); ++k) slots[k] = new_earliest[k] + 1;
        build_from_slots(slots);
    }
    // Placement B: Clustered right after latest operand
    {
        std::vector<int> slots(new_ops.size(), ins_lo);
        build_from_slots(slots);
    }
    // Placement C: Appended at end of base_kept (lowest live-register region!)
    if (ins_lo < nB) {
        std::vector<int> slots(new_ops.size(), nB);
        build_from_slots(slots);
    }
    // Placement D: Local & global true min-live valleys at/after ins_lo (FIXED: dead targets NOT kept live!)
    if (nB > 0 && ins_lo < nB) {
        int best_valley = ins_lo;
        int best_live = 1000000;
        int local_valley = ins_lo;
        int local_live = 1000000;
        int local_hi = std::min(nB, ins_lo + 80);
        for (int pos = ins_lo; pos <= nB; ++pos) {
            int lv_here = (pos < nB) ? base_lv.live_at[pos] : 0;
            if (lv_here < best_live) {
                best_live = lv_here;
                best_valley = pos;
            }
            if (pos <= local_hi && lv_here < local_live) {
                local_live = lv_here;
                local_valley = pos;
            }
        }
        if (local_valley != ins_lo && local_valley != nB) {
            build_from_slots(std::vector<int>(new_ops.size(), local_valley));
        }
        if (best_valley != local_valley && best_valley != ins_lo && best_valley != nB) {
            build_from_slots(std::vector<int>(new_ops.size(), best_valley));
        }
    }
    // Placement E: Original target's own position in base_prog (ideal for K_local!)
    if (orig_target_step >= ins_lo && orig_target_step < nB && orig_target_step != ins_lo) {
        build_from_slots(std::vector<int>(new_ops.size(), orig_target_step));
    }

    return !out_candidates.empty();
}

// Direct bounded Belady rematerialization rescue on an over-budget SSA sequence (peak in [R+1, R+12]):
// Iteratively rematerializes 1-2 op long-lived pass-through values spanning the bottleneck
// (including zero-dep 1=r/r, 1-op cross-recipes from values ALREADY LIVE at the late consumer,
//  original recipes, and 2-op live-set recipes) while strictly keeping final length <= max_final_len!
bool try_belady_remat_ssa(
    const santa2026::Puzzle& puzzle,
    std::vector<SsaOp> cur_seq,
    int max_remat,
    int max_final_len,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak,
    int& out_remats_used) {
    const int R = puzzle.registers;
    const int S = static_cast<int>(puzzle.starting_values.size());
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    out_remats_used = 0;

    auto cur_lv = compute_ssa_liveness(S, R, cur_seq);
    if (cur_lv.peak <= R) {
        if (static_cast<int>(cur_seq.size()) <= max_final_len &&
            alloc_ssa_linear_scan(puzzle, cur_seq, out_prog, out_peak)) {
            return true;
        }
        return false;
    }
    if (max_remat <= 0 || cur_lv.peak > R + 12) return false;

    int start_len = static_cast<int>(cur_seq.size());
    for (int iter = 0; iter < max_remat + 2; ++iter) {
        const int M = static_cast<int>(cur_seq.size());
        const int N = S + M;
        const int ops_left = max_final_len - M;
        if (ops_left < 0) break;

        // Locate bottleneck window where live_at == cur_lv.peak (and > R)
        int b_first = -1, b_last = -1;
        for (int t = 0; t < M; ++t) {
            if (cur_lv.live_at[t] == cur_lv.peak) {
                if (b_first < 0) b_first = t;
                b_last = t;
            }
        }
        if (b_first < 0) break;

        // Build consumer lists for all SSA nodes
        std::vector<std::vector<int>> consumers(N);
        for (int t = 0; t < M; ++t) {
            consumers[cur_seq[t].id_a].push_back(t);
            if (cur_seq[t].id_b != cur_seq[t].id_a) {
                consumers[cur_seq[t].id_b].push_back(t);
            }
        }

        // Value lookup for every SSA node
        std::vector<uint64_t> node_val(N, 0ULL);
        for (int k = 0; k < S; ++k) node_val[k] = static_cast<uint64_t>(puzzle.starting_values[k]);
        for (int t = 0; t < M; ++t) node_val[S + t] = cur_seq[t].val;

        // Find pass-through nodes spanning the bottleneck
        struct PassCand {
            int u;
            int peak_cov;
            int over_cov;
            int first_late_after_last;
            int first_late_after_first;
        };
        std::vector<PassCand> cands;
        for (int u = 0; u < N; ++u) {
            int b = cur_lv.birth[u];
            int d = cur_lv.death[u];
            if (b >= b_first || d <= b_first) continue;
            int pc = 0, oc = 0;
            for (int t = std::max(0, b + 1); t <= d && t < M; ++t) {
                if (cur_lv.live_at[t] == cur_lv.peak) ++pc;
                if (cur_lv.live_at[t] > R) ++oc;
            }
            if (pc == 0) continue;
            int fl_last = -1, fl_first = -1;
            for (int c : consumers[u]) {
                if (c > b_first && fl_first < 0) fl_first = c;
                if (c > b_last && fl_last < 0) { fl_last = c; break; }
            }
            if (fl_first < 0 && fl_last < 0) continue;
            cands.push_back(PassCand{u, pc, oc, fl_last, fl_first});
        }
        std::sort(cands.begin(), cands.end(), [](const PassCand& a, const PassCand& b) {
            if (a.peak_cov != b.peak_cov) return a.peak_cov > b.peak_cov;
            return a.over_cov > b.over_cov;
        });
        if (cands.size() > 24) cands.resize(24);

        struct RematTrial {
            bool valid = false;
            int peak = 999;
            int over_sum = 999999;
            int len = 999999;
            std::vector<SsaOp> seq;
        };
        RematTrial best_trial;

        // Helper: apply 1-op or 2-op remat of node `u` at `t_late` and score exact SSA liveness!
        auto test_insert_remat = [&](int u, int t_late, const std::vector<SsaOp>& ins_ops) {
            const int K = static_cast<int>(ins_ops.size());
            if (K <= 0) return;
            // Quick pre-check: even if original u is pruned, len can drop by at most 1
            if (M + K - 1 > max_final_len) return;

            std::vector<SsaOp> trial;
            trial.reserve(M + K);
            // Remap SSA IDs: nodes before t_late keep ID; nodes at >= t_late shift by +K
            auto shift_id = [&](int id) -> int {
                if (id < S + t_late) return id;
                return id + K;
            };
            for (int t = 0; t < t_late; ++t) {
                trial.push_back(cur_seq[t]);
            }
            for (int j = 0; j < K; ++j) {
                // Operands of ins_ops[j] are either existing IDs < S + t_late or negative markers
                // (-1 - prev_j) referring to ins_ops[prev_j]!
                int ia = (ins_ops[j].id_a < 0) ? (S + t_late + (-1 - ins_ops[j].id_a)) : ins_ops[j].id_a;
                int ib = (ins_ops[j].id_b < 0) ? (S + t_late + (-1 - ins_ops[j].id_b)) : ins_ops[j].id_b;
                trial.push_back(SsaOp{ins_ops[j].op, ia, ib, ins_ops[j].val});
            }
            const int new_u_id = S + t_late + (K - 1);
            for (int t = t_late; t < M; ++t) {
                int ia = (cur_seq[t].id_a == u) ? new_u_id : shift_id(cur_seq[t].id_a);
                int ib = (cur_seq[t].id_b == u) ? new_u_id : shift_id(cur_seq[t].id_b);
                trial.push_back(SsaOp{cur_seq[t].op, ia, ib, cur_seq[t].val});
            }

            trial = prune_dead_ssa(puzzle, trial);
            int tlen = static_cast<int>(trial.size());
            if (tlen > max_final_len) return;
            auto tlv = compute_ssa_liveness(S, R, trial);

            bool strictly_better_than_cur =
                (tlv.peak < cur_lv.peak) ||
                (tlv.peak == cur_lv.peak && tlv.over_sum < cur_lv.over_sum);
            if (!strictly_better_than_cur) return;

            bool better_than_best = !best_trial.valid ||
                (tlv.peak < best_trial.peak) ||
                (tlv.peak == best_trial.peak && tlv.over_sum < best_trial.over_sum) ||
                (tlv.peak == best_trial.peak && tlv.over_sum == best_trial.over_sum && tlen < best_trial.len);
            if (better_than_best) {
                best_trial.valid = true;
                best_trial.peak = tlv.peak;
                best_trial.over_sum = tlv.over_sum;
                best_trial.len = tlen;
                best_trial.seq = std::move(trial);
            }
        };

        for (const auto& cand : cands) {
            const int u = cand.u;
            const uint64_t V = node_val[u];

            int splits[2] = {cand.first_late_after_last, cand.first_late_after_first};
            for (int si = 0; si < 2; ++si) {
                int t_late = splits[si];
                if (t_late <= 0) continue;
                if (si == 1 && t_late == splits[0]) continue;

                // Collect SSA nodes ALREADY LIVE right before t_late (excluding u itself!)
                std::vector<int> live_ids;
                live_ids.reserve(64);
                std::unordered_map<uint64_t, int> live_val_map;
                live_val_map.reserve(128);
                for (int w = 0; w < S + t_late; ++w) {
                    if (w == u) continue;
                    if (cur_lv.birth[w] < t_late && cur_lv.death[w] >= t_late) {
                        live_ids.push_back(w);
                        live_val_map[node_val[w]] = w;
                    }
                }

                // Recipe A: Zero-dependency unit 1 = r / r using ANY live register at t_late!
                if (V == 1ULL && !live_ids.empty()) {
                    test_insert_remat(u, t_late, {SsaOp{'/', live_ids[0], live_ids[0], 1ULL}});
                }

                // Recipe B: 1-op cross-recipe from two values ALREADY LIVE at t_late (0 reg extension!)
                int cross_tried = 0;
                for (int wa : live_ids) {
                    if (cross_tried >= 3) break;
                    uint64_t a = node_val[wa];
                    auto try_pair = [&](char opc, int id1, int id2) {
                        if (cross_tried >= 3) return;
                        ++cross_tried;
                        test_insert_remat(u, t_late, {SsaOp{opc, id1, id2, V}});
                    };
                    if (V > a) {
                        auto it = live_val_map.find(V - a);
                        if (it != live_val_map.end()) try_pair('+', wa, it->second);
                    }
                    if (V <= L - a) {
                        auto it = live_val_map.find(V + a);
                        if (it != live_val_map.end()) try_pair('-', it->second, wa);
                    }
                    if (a > V) {
                        auto it = live_val_map.find(a - V);
                        if (it != live_val_map.end()) try_pair('-', wa, it->second);
                    }
                    if (a > 0 && (V % a) == 0ULL) {
                        auto it = live_val_map.find(V / a);
                        if (it != live_val_map.end()) try_pair('*', wa, it->second);
                    }
                    if (a > 0 && V <= L / a) {
                        auto it = live_val_map.find(V * a);
                        if (it != live_val_map.end()) try_pair('/', it->second, wa);
                    }
                }

                // Recipe C: Original recipe of u (rebound to latest SSA copy < t_late)
                if (u >= S) {
                    const auto& orig = cur_seq[u - S];
                    auto best_copy = [&](int old_id) -> int {
                        uint64_t ov = node_val[old_id];
                        auto it = live_val_map.find(ov);
                        if (it != live_val_map.end()) return it->second;
                        int pick = old_id;
                        for (int w = S + t_late - 1; w >= 0; --w) {
                            if (w != u && node_val[w] == ov) { pick = w; break; }
                        }
                        return pick;
                    };
                    int pa = best_copy(orig.id_a);
                    int pb = best_copy(orig.id_b);
                    test_insert_remat(u, t_late, {SsaOp{orig.op, pa, pb, V}});

                    // Recipe D: 2-op remat when one operand is already live and the other is 1-op from LiveSet!
                    if (ops_left >= 2 && best_trial.peak > R) {
                        bool a_live = (live_val_map.count(node_val[orig.id_a]) > 0);
                        bool b_live = (live_val_map.count(node_val[orig.id_b]) > 0);
                        if (a_live != b_live) {
                            int missing_id = a_live ? orig.id_b : orig.id_a;
                            int live_id = a_live ? live_val_map[node_val[orig.id_a]]
                                                 : live_val_map[node_val[orig.id_b]];
                            uint64_t mv = node_val[missing_id];
                            bool found_m = false;
                            SsaOp m_op{'+', 0, 0, mv};
                            if (mv == 1ULL && !live_ids.empty()) {
                                m_op = SsaOp{'/', live_ids[0], live_ids[0], 1ULL};
                                found_m = true;
                            } else {
                                for (int wa : live_ids) {
                                    uint64_t a = node_val[wa];
                                    if (mv > a && live_val_map.count(mv - a)) {
                                        m_op = SsaOp{'+', wa, live_val_map[mv - a], mv}; found_m = true; break;
                                    }
                                    if (mv <= L - a && live_val_map.count(mv + a)) {
                                        m_op = SsaOp{'-', live_val_map[mv + a], wa, mv}; found_m = true; break;
                                    }
                                    if (a > mv && live_val_map.count(a - mv)) {
                                        m_op = SsaOp{'-', wa, live_val_map[a - mv], mv}; found_m = true; break;
                                    }
                                    if (a > 0 && (mv % a) == 0ULL && live_val_map.count(mv / a)) {
                                        m_op = SsaOp{'*', wa, live_val_map[mv / a], mv}; found_m = true; break;
                                    }
                                    if (a > 0 && mv <= L / a && live_val_map.count(mv * a)) {
                                        m_op = SsaOp{'/', live_val_map[mv * a], wa, mv}; found_m = true; break;
                                    }
                                }
                            }
                            if (found_m) {
                                SsaOp u_op = a_live ? SsaOp{orig.op, live_id, -1, V}
                                                    : SsaOp{orig.op, -1, live_id, V};
                                test_insert_remat(u, t_late, {m_op, u_op});
                            }
                        }
                    }
                }
            }
            if (best_trial.valid && best_trial.peak <= R) break;
        }

        if (!best_trial.valid) break;
        cur_seq = std::move(best_trial.seq);
        cur_lv = compute_ssa_liveness(S, R, cur_seq);

        if (cur_lv.peak <= R && static_cast<int>(cur_seq.size()) <= max_final_len) {
            if (alloc_ssa_linear_scan(puzzle, cur_seq, out_prog, out_peak)) {
                out_remats_used = std::max(1, static_cast<int>(out_prog.size()) - start_len);
                return true;
            }
        }
    }
    return false;
}

}  // anonymous namespace (temporarily close to define public v6 helpers, then reopen)

bool build_liveness_window_pools(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& base_prog,
    const std::vector<uint64_t>& K_sorted,
    uint64_t target_val,
    LivenessPools& out_pools) {
    out_pools = LivenessPools{};
    const size_t min_k_req = static_cast<size_t>(std::max(8, puzzle.registers));
    const int min_nb_req = std::max(4, puzzle.registers / 2);
    const size_t min_pool_sz = static_cast<size_t>(std::min(24, std::max(4, puzzle.registers / 2)));
    if (base_prog.empty() || K_sorted.size() < min_k_req) return false;
    const int S = static_cast<int>(puzzle.starting_values.size());

    std::unordered_set<uint64_t> want(K_sorted.begin(), K_sorted.end());
    std::vector<SsaOp> base_kept;
    std::unordered_map<uint64_t, std::vector<int>> val_nodes;
    int orig_step = -1;
    if (!lift_kept_ssa_from_base(puzzle, base_prog, want, target_val,
                                 base_kept, val_nodes, orig_step)) {
        return false;
    }
    const int nB = static_cast<int>(base_kept.size());
    if (nB < min_nb_req) return false;

    auto lv = compute_ssa_liveness(S, puzzle.registers, base_kept);
    out_pools.orig_step = orig_step;
    out_pools.peak_live_kept = lv.peak;

    // Last high-pressure step (live >= R - 2, e.g. >= 46 for R=48)
    const int hi_thresh = std::max(2, puzzle.registers - 2);
    int t_hi = -1;
    for (int t = 0; t < nB; ++t) {
        if (lv.live_at[t] >= hi_thresh) t_hi = t;
    }
    out_pools.last_bottleneck_step = t_hi;

    // Prefix-max of live_at for O(1) interval-peak queries? Even simpler: nB <= 400, direct scan is 100ns!
    auto max_live_in = [&](int lo, int hi) -> int {
        int mx = 0;
        lo = std::max(0, lo);
        hi = std::min(nB - 1, hi);
        for (int t = lo; t <= hi; ++t) {
            if (lv.live_at[t] > mx) mx = lv.live_at[t];
        }
        return mx;
    };

    // 1. K_tail: values live or defined AFTER the last high-pressure step t_hi
    if (t_hi >= 0) {
        struct RankedVal {
            int ext_peak;
            int neg_last;
            uint64_t val;
        };
        std::vector<RankedVal> ranked;
        ranked.reserve(K_sorted.size());
        for (uint64_t v : K_sorted) {
            auto it = val_nodes.find(v);
            if (it == val_nodes.end() || it->second.empty()) continue;
            int best_ext = 999;
            int max_end = -1;
            for (int nid : it->second) {
                int b = lv.birth[nid];
                int d = std::max(b, lv.death[nid]);
                if (d > max_end) max_end = d;
                if (b > t_hi || d > t_hi) {
                    best_ext = 0;
                } else {
                    int ep = max_live_in(d + 1, nB - 1);
                    if (ep < best_ext) best_ext = ep;
                }
            }
            ranked.push_back(RankedVal{best_ext, -max_end, v});
        }
        std::sort(ranked.begin(), ranked.end(), [](const RankedVal& a, const RankedVal& b) {
            if (a.ext_peak != b.ext_peak) return a.ext_peak < b.ext_peak;
            if (a.neg_last != b.neg_last) return a.neg_last < b.neg_last;
            return a.val < b.val;
        });

        const size_t min_keep = std::min<size_t>(K_sorted.size() - 1, std::max<size_t>(min_pool_sz, 56));
        const size_t max_keep = std::min<size_t>(K_sorted.size() - 1, 180);
        const int safe_cap = std::max(2, puzzle.registers - 3);
        for (const auto& rv : ranked) {
            if (out_pools.K_tail.size() >= max_keep) break;
            if (rv.ext_peak <= safe_cap || out_pools.K_tail.size() < min_keep) {
                out_pools.K_tail.push_back(rv.val);
            }
        }
        if (out_pools.K_tail.size() >= min_pool_sz && out_pools.K_tail.size() < K_sorted.size()) {
            std::sort(out_pools.K_tail.begin(), out_pools.K_tail.end());
        } else {
            out_pools.K_tail.clear();
        }
    }

    // 2. K_local: values ALREADY LIVE at orig_step (0 reg cost!) or with low-peak gap to orig_step
    const int orig_min = std::min(16, std::max(2, puzzle.registers / 2));
    if (orig_step >= orig_min && orig_step < nB - 1) {
        struct LocalRank {
            int ext_peak;
            int dist;
            uint64_t val;
        };
        std::vector<LocalRank> lrank;
        lrank.reserve(K_sorted.size());
        for (uint64_t v : K_sorted) {
            auto it = val_nodes.find(v);
            if (it == val_nodes.end() || it->second.empty()) continue;
            int best_ext = 999;
            int best_dist = 999999;
            bool eligible = false;
            for (int nid : it->second) {
                int b = lv.birth[nid];
                if (b >= orig_step) continue;  // must be defined before orig_step
                eligible = true;
                int d = std::max(b, lv.death[nid]);
                if (d >= orig_step) {
                    // Already live at orig_step -> 0 extra register pressure!
                    best_ext = 0;
                    best_dist = 0;
                    break;
                }
                int ep = max_live_in(d + 1, orig_step);
                int dist = orig_step - d;
                if (ep < best_ext || (ep == best_ext && dist < best_dist)) {
                    best_ext = ep;
                    best_dist = dist;
                }
            }
            if (eligible) lrank.push_back(LocalRank{best_ext, best_dist, v});
        }
        std::sort(lrank.begin(), lrank.end(), [](const LocalRank& a, const LocalRank& b) {
            if (a.ext_peak != b.ext_peak) return a.ext_peak < b.ext_peak;
            if (a.dist != b.dist) return a.dist < b.dist;
            return a.val < b.val;
        });

        const size_t min_keep = std::min<size_t>(K_sorted.size() - 1, std::max<size_t>(min_pool_sz, 56));
        const size_t max_keep = std::min<size_t>(K_sorted.size() - 1, 160);
        const int safe_cap = std::max(2, puzzle.registers - 3);
        for (const auto& lr : lrank) {
            if (out_pools.K_local.size() >= max_keep) break;
            if (lr.ext_peak <= safe_cap || out_pools.K_local.size() < min_keep) {
                out_pools.K_local.push_back(lr.val);
            }
        }
        if (out_pools.K_local.size() >= min_pool_sz && out_pools.K_local.size() < K_sorted.size()) {
            std::sort(out_pools.K_local.begin(), out_pools.K_local.end());
        } else {
            out_pools.K_local.clear();
        }
    }

    return !out_pools.K_tail.empty() || !out_pools.K_local.empty();
}

bool try_splice_schedule_v6(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& base_prog,
    const std::vector<uint64_t>& next_V_sorted,
    uint64_t replaced_target,
    int max_remat,
    int max_final_len,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak,
    int& out_remats_used) {
    out_remats_used = 0;
    std::vector<std::vector<SsaOp>> cands;
    if (!build_spliced_ssa_candidates(puzzle, base_prog, next_V_sorted, replaced_target, cands)) {
        return false;
    }

    const int S = static_cast<int>(puzzle.starting_values.size());
    const int R = puzzle.registers;

    bool any_ok = false;
    int best_pk = 999;
    std::vector<santa2026::Instruction> best_p;

    // Track lowest-peak infeasible candidate for Belady rematerialization rescue!
    int best_inf_idx = -1;
    int best_inf_peak = 999;
    int best_inf_over = 999999;

    for (size_t ci = 0; ci < cands.size(); ++ci) {
        const auto& seq = cands[ci];
        if (static_cast<int>(seq.size()) > max_final_len) continue;
        auto lv = compute_ssa_liveness(S, R, seq);
        if (lv.peak <= R) {
            std::vector<santa2026::Instruction> cp;
            int cpk = 999;
            if (alloc_ssa_linear_scan(puzzle, seq, cp, cpk)) {
                if (!any_ok || cp.size() < best_p.size() ||
                    (cp.size() == best_p.size() && cpk < best_pk)) {
                    any_ok = true;
                    best_pk = cpk;
                    best_p = std::move(cp);
                }
            }
        } else if (lv.peak < best_inf_peak ||
                   (lv.peak == best_inf_peak && lv.over_sum < best_inf_over)) {
            best_inf_idx = static_cast<int>(ci);
            best_inf_peak = lv.peak;
            best_inf_over = lv.over_sum;
        }
    }

    if (any_ok) {
        out_prog = std::move(best_p);
        out_peak = best_pk;
        out_remats_used = 0;
        return true;
    }

    // Bounded Belady rematerialization rescue on the best spliced SSA sequence!
    if (max_remat > 0 && best_inf_idx >= 0 && best_inf_peak <= R + 12) {
        if (try_belady_remat_ssa(puzzle, cands[best_inf_idx], max_remat, max_final_len,
                                 out_prog, out_peak, out_remats_used)) {
            return true;
        }
    }
    return false;
}

namespace {

bool try_splice_schedule(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& base_prog,
    const std::vector<uint64_t>& next_V_sorted,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak,
    uint64_t replaced_target = 0ULL,
    int max_remat = 0,
    int max_final_len = 1000000,
    int* out_remats_used = nullptr) {
    int rem = 0;
    bool ok = try_splice_schedule_v6(
        puzzle, base_prog, next_V_sorted, replaced_target,
        max_remat, max_final_len, out_prog, out_peak, rem);
    if (out_remats_used) *out_remats_used = rem;
    return ok;
}

// Schedule value_set into <= 48 registers:
//  1) Fast v6 SSA-preserving splice + bounded Belady rematerialization rescue (~0.1-2ms!)
//  2) Multi-order reg_sched::schedule_fixed_dag (Thorough + recomps) on the spliced SSA DAG
//     (preserves base_prog's existing recomputations!) when saving >= 2 and splice peak <= R + 12!
//  3) reg_sched::try_schedule_48 / Mode::Thorough + recomputation repair on value_set!
bool schedule_and_verify(
    const santa2026::Puzzle& puzzle,
    const reg_sched::PuzzleSpec& spec,
    const std::vector<uint64_t>& value_set,
    uint64_t seed,
    int max_recomp,
    bool try_thorough_if_close,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak,
    double& sched_ms_accum,
    bool verbose = false,
    const std::vector<santa2026::Instruction>* base_prog = nullptr,
    uint64_t replaced_target = 0ULL,
    int max_final_len = 1000000,
    int* out_remats_used = nullptr) {
    auto t0 = Clock::now();
    if (out_remats_used) *out_remats_used = 0;

    // 1. SSA-preserving splice + bounded Belady remat rescue
    if (base_prog && !base_prog->empty()) {
        int rem_used = 0;
        if (try_splice_schedule(puzzle, *base_prog, value_set, out_prog, out_peak,
                                replaced_target, max_recomp, max_final_len, &rem_used)) {
            if (out_remats_used) *out_remats_used = rem_used;
            sched_ms_accum += elapsed_ms_since(t0);
            return true;
        }

        // 2. If high-value strict hit (try_thorough_if_close && max_recomp > 0), try multi-order
        //    reg_sched::schedule_fixed_dag on the recomputation-preserving spliced FixedDag!
        if (try_thorough_if_close && max_recomp > 0) {
            std::vector<std::vector<SsaOp>> scands;
            if (build_spliced_ssa_candidates(puzzle, *base_prog, value_set, replaced_target, scands) &&
                !scands.empty()) {
                const int S = static_cast<int>(puzzle.starting_values.size());
                int best_i = 0, best_p = 999;
                for (size_t i = 0; i < scands.size(); ++i) {
                    auto lv = compute_ssa_liveness(S, puzzle.registers, scands[i]);
                    if (lv.peak < best_p) { best_p = lv.peak; best_i = static_cast<int>(i); }
                }
                if (best_p <= puzzle.registers + 14 &&
                    static_cast<int>(scands[best_i].size()) < max_final_len) {
                    auto fd = ssa_to_fixed_dag(puzzle, scands[best_i]);
                    int rem_headroom = std::min(max_recomp, max_final_len - static_cast<int>(scands[best_i].size()));
                    reg_sched::ScheduleOptions fopts;
                    fopts.mode = reg_sched::Mode::Thorough;
                    fopts.target_registers = puzzle.registers;
                    fopts.early_stop_at_target = true;
                    fopts.prune_dead_nodes = true;
                    fopts.minimize_peak_strictly = false;
                    fopts.max_recomputations = std::max(0, rem_headroom);
                    fopts.time_budget_ms = 65.0;
                    fopts.seed = seed ^ 0x13579bdf2468ace0ULL;
                    fopts.verify = true;
                    auto fr = reg_sched::schedule_fixed_dag(spec, fd, fopts);
                    if (fr.feasible && fr.verified &&
                        static_cast<int>(fr.program.size()) <= max_final_len) {
                        auto cand = from_sched_program(fr.program);
                        auto vr = santa2026::verify_program(puzzle, cand, true);
                        if (vr.valid && vr.peak_live_regs <= puzzle.registers) {
                            out_prog = std::move(cand);
                            out_peak = vr.peak_live_regs;
                            if (out_remats_used) *out_remats_used = std::max(fr.num_recomputations, 1);
                            sched_ms_accum += elapsed_ms_since(t0);
                            return true;
                        }
                    }
                }
            }
        }
    }

    // 3. Full ValueGraph schedule + Mode::Thorough + recomputation rescue
    auto sr = reg_sched::try_schedule_48(spec, value_set, /*max_recomputations=*/0, seed);
    const int peak_gate = (max_recomp > 0) ? (puzzle.registers + 16) : (puzzle.registers + 8);
    if (!sr.feasible && try_thorough_if_close && sr.peak_registers <= peak_gate) {
        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Thorough;
        opts.target_registers = puzzle.registers;
        opts.early_stop_at_target = true;
        opts.allow_cross_recipes = true;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = false;
        opts.max_recomputations = max_recomp;
        opts.time_budget_ms = (max_recomp > 0) ? 90.0 : 35.0;
        opts.seed = seed ^ 0xabcdef123456789ULL;
        opts.verify = true;
        sr = reg_sched::schedule_value_set(spec, value_set, opts);
    }
    double dt = elapsed_ms_since(t0);
    sched_ms_accum += dt;

    if (!sr.feasible || !sr.verified) {
        if (verbose) {
            std::cerr << "  [sched fail] |V|=" << value_set.size()
                      << " feasible=" << sr.feasible << " verified=" << sr.verified
                      << " peak=" << sr.peak_registers << " err=" << sr.error
                      << " dt=" << dt << "ms\n";
        }
        return false;
    }
    if (static_cast<int>(sr.program.size()) > max_final_len) return false;
    auto cand = from_sched_program(sr.program);
    auto vr = santa2026::verify_program(puzzle, cand, /*compute_diagnostics=*/true);
    if (!vr.valid) return false;
    out_prog = std::move(cand);
    out_peak = vr.peak_live_regs;
    if (out_remats_used) *out_remats_used = sr.num_recomputations;
    return true;
}

// Compute surviving pool K reaching all targets NOT in dropped_target_nodes.
// greedy_shrink=false is ultra-fast (~20us) for ranking all 32 targets;
// greedy_shrink=true does a 1-pass minimal-support shrink (~1-2ms) before building GPU D2(K).
bool compute_surviving_pool(
    const FastReachGraph& frg,
    const std::vector<int>& dropped_target_nodes,
    bool greedy_shrink,
    std::vector<uint64_t>& out_K_sorted,
    int& out_freed_budget) {
    const auto& vg = *frg.vg;
    const int N = frg.N;
    std::vector<uint8_t> excluded(N, 0);
    for (int d : dropped_target_nodes) {
        if (d >= 0 && d < N) excluded[d] = 1;
    }

    std::vector<int> surv_targets;
    surv_targets.reserve(vg.target_node_ids.size());
    for (int tid : vg.target_node_ids) {
        if (!excluded[tid]) surv_targets.push_back(tid);
    }

    std::vector<int> pa, pb;
    std::vector<uint8_t> reached;
    if (!frg.check_reachable(excluded, surv_targets, pa, pb, reached)) {
        return false;
    }

    // Trace backward from surviving targets using reached acyclic tree
    std::vector<uint8_t> keep(N, 0);
    std::vector<int> st;
    st.reserve(N);
    for (int i = 0; i < N; ++i) {
        if (vg.is_start[i]) keep[i] = 1;
    }
    for (int t : surv_targets) {
        if (!keep[t]) {
            keep[t] = 1;
            st.push_back(t);
        }
    }
    while (!st.empty()) {
        int u = st.back();
        st.pop_back();
        if (vg.is_start[u]) continue;
        if (vg.has_unit_zero_dep && u == vg.unit_node && pa[u] < 0) continue;
        int a = pa[u];
        int b = pb[u];
        if (a >= 0 && !keep[a]) {
            keep[a] = 1;
            st.push_back(a);
        }
        if (b >= 0 && !keep[b]) {
            keep[b] = 1;
            st.push_back(b);
        }
    }

    if (greedy_shrink) {
        std::vector<uint8_t> ex2(N, 0);
        for (int i = 0; i < N; ++i) ex2[i] = keep[i] ? 0 : 1;
        std::vector<int> pa2, pb2;
        std::vector<uint8_t> r2;
        for (int i = N - 1; i >= 0; --i) {
            if (!keep[i] || vg.is_start[i] || vg.is_target[i]) continue;
            ex2[i] = 1;
            if (frg.check_reachable(ex2, surv_targets, pa2, pb2, r2)) {
                keep[i] = 0;
            } else {
                ex2[i] = 0;
            }
        }
    }

    out_K_sorted.clear();
    out_K_sorted.reserve(N);
    for (int i = 0; i < N; ++i) {
        if (keep[i]) out_K_sorted.push_back(vg.values[i]);
    }
    std::sort(out_K_sorted.begin(), out_K_sorted.end());
    out_freed_budget = N - static_cast<int>(out_K_sorted.size());
    return true;
}

// Ultra-fast O(|K|) 1-op check: is X = k1 op k2 for any k1, k2 in K?
bool cpu_is_1op_from_K(uint64_t X, const std::vector<uint64_t>& K_sorted, uint64_t L) {
    if (X == 1ULL && !K_sorted.empty()) return true;  // reg[0] / reg[0]
    for (uint64_t k : K_sorted) {
        if (X > k && std::binary_search(K_sorted.begin(), K_sorted.end(), X - k)) return true;
        if (X <= L - k && std::binary_search(K_sorted.begin(), K_sorted.end(), X + k)) return true;
        if (k > X && std::binary_search(K_sorted.begin(), K_sorted.end(), k - X)) return true;
        if ((X % k) == 0ULL && std::binary_search(K_sorted.begin(), K_sorted.end(), X / k)) return true;
        if (X <= L / k && std::binary_search(K_sorted.begin(), K_sorted.end(), X * k)) return true;
    }
    return false;
}

// Fast 1-op and 2-op check using already-built sorted S1_sorted (binary search, zero heap alloc!)
bool cpu_find_1_2_op_sorted(
    uint64_t X,
    const std::vector<uint64_t>& K_sorted,
    const std::vector<S1Entry>& S1_sorted,
    uint64_t L,
    int max_ops,
    RebuildCandidate& out) {
    if (std::binary_search(K_sorted.begin(), K_sorted.end(), X)) {
        out = RebuildCandidate{X, 0, 0, {}};
        return true;
    }
    auto has_s1 = [&](uint64_t v) -> bool {
        auto it = std::lower_bound(
            S1_sorted.begin(), S1_sorted.end(), v,
            [](const S1Entry& e, uint64_t val) { return e.val < val; });
        return it != S1_sorted.end() && it->val == v;
    };

    if (max_ops >= 1 && (has_s1(X) || cpu_is_1op_from_K(X, K_sorted, L))) {
        out = RebuildCandidate{X, 0, 1, {X}};
        return true;
    }
    if (max_ops < 2) return false;

    if ((X & 1ULL) == 0ULL && has_s1(X >> 1)) {
        out = RebuildCandidate{X, 0, 2, {X >> 1, X}};
        return true;
    }
    {
        uint64_t r = isqrt64(X);
        if (r >= 2ULL && r * r == X && has_s1(r)) {
            out = RebuildCandidate{X, 0, 2, {r, X}};
            return true;
        }
    }
    for (uint64_t k : K_sorted) {
        uint64_t s = 0;
        if (X > k && has_s1(X - k)) s = X - k;
        else if (X <= L - k && has_s1(X + k)) s = X + k;
        else if (k > X && has_s1(k - X)) s = k - X;
        else if ((X % k) == 0ULL && has_s1(X / k)) s = X / k;
        else if (X <= L / k && has_s1(X * k)) s = X * k;
        else if (k >= X && (k % X) == 0ULL && has_s1(k / X)) s = k / X;
        if (s > 0ULL) {
            out = RebuildCandidate{X, 0, 2, {s, X}};
            return true;
        }
    }
    return false;
}

// Lightning-fast CPU quencher (~2-5 ms total!):
//  Q1: Drop any redundant non-start, non-target intermediate in V using FastReachGraph
//  Q2: Instant O(|K|) 1-op target shrink check across all targets (no S1 construction!)
int run_cpu_quencher(
    const santa2026::Puzzle& puzzle,
    const reg_sched::PuzzleSpec& spec,
    std::vector<uint64_t>& curr_V,
    std::vector<santa2026::Instruction>& curr_prog,
    int& curr_peak,
    uint64_t& rng_state,
    int max_recomp,
    double& sched_ms_accum,
    double& quench_ms_accum) {
    auto tq0 = Clock::now();
    int total_dropped = 0;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    bool progress = true;
    while (progress) {
        progress = false;
        auto vg = reg_sched::build_value_graph(spec, curr_V, /*discover_all_recipes=*/true);
        FastReachGraph frg;
        frg.init(vg);
        const int N = frg.N;
        std::vector<uint8_t> excluded(N, 0);
        std::vector<int> pa, pb;
        std::vector<uint8_t> reached;

        // Q1: Drop any redundant intermediate node
        for (int i = N - 1; i >= 0; --i) {
            if (vg.is_start[i] || vg.is_target[i]) continue;
            excluded[i] = 1;
            if (frg.check_reachable(excluded, vg.target_node_ids, pa, pb, reached)) {
                std::vector<uint64_t> next_V;
                next_V.reserve(N - 1);
                for (int j = 0; j < N; ++j) {
                    if (j != i) next_V.push_back(vg.values[j]);
                }
                std::vector<santa2026::Instruction> cand_prog;
                int cand_peak = 0;
                rng_state = sm64(rng_state);
                if (schedule_and_verify(
                        puzzle, spec, next_V, rng_state, max_recomp,
                        /*try_thorough_if_close=*/true, cand_prog, cand_peak, sched_ms_accum, false, &curr_prog)) {
                    if (cand_prog.size() < curr_prog.size()) {
                        total_dropped += static_cast<int>(curr_prog.size() - cand_prog.size());
                        curr_prog = std::move(cand_prog);
                        curr_peak = cand_peak;
                        curr_V = extract_value_set(puzzle, curr_prog);
                        progress = true;
                        break;
                    }
                }
            }
            excluded[i] = 0;
        }
        if (progress) continue;

        // Q2: Instant O(|K|) 1-op target shrink check
        for (int tid : vg.target_node_ids) {
            if (vg.is_start[tid]) continue;
            std::vector<uint64_t> K;
            int budget = 0;
            if (!compute_surviving_pool(frg, {tid}, /*greedy_shrink=*/false, K, budget)) continue;
            if (budget < 2) continue;
            uint64_t X = vg.values[tid];
            if (cpu_is_1op_from_K(X, K, L)) {
                std::vector<uint64_t> next_V = K;
                next_V.push_back(X);
                std::sort(next_V.begin(), next_V.end());
                next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());
                std::vector<santa2026::Instruction> cand_prog;
                int cand_peak = 0;
                rng_state = sm64(rng_state);
                if (schedule_and_verify(
                        puzzle, spec, next_V, rng_state, max_recomp,
                        /*try_thorough_if_close=*/true, cand_prog, cand_peak, sched_ms_accum, false, &curr_prog)) {
                    if (cand_prog.size() < curr_prog.size()) {
                        total_dropped += static_cast<int>(curr_prog.size() - cand_prog.size());
                        curr_prog = std::move(cand_prog);
                        curr_peak = cand_peak;
                        curr_V = extract_value_set(puzzle, curr_prog);
                        progress = true;
                        break;
                    }
                }
            }
        }
    }

    quench_ms_accum += elapsed_ms_since(tq0);
    return total_dropped;
}

int score_lateral_candidate(
    const RebuildCandidate& rc,
    const std::vector<uint64_t>& K_sorted,
    const std::vector<uint64_t>& other_expensive_targets,
    const std::unordered_set<uint64_t>& curr_V_set,
    uint64_t L) {
    int novelty = 0;
    std::vector<uint64_t> fresh;
    for (uint64_t v : rc.new_vals) {
        if (v == rc.target) continue;
        if (!curr_V_set.count(v)) {
            ++novelty;
            fresh.push_back(v);
        }
    }
    if (novelty == 0) return -1;

    int score = novelty * 10;
    for (uint64_t w : fresh) {
        for (uint64_t T : other_expensive_targets) {
            if (T == rc.target) continue;
            if (T > w && std::binary_search(K_sorted.begin(), K_sorted.end(), T - w)) score += 200;
            if (T <= L - w && std::binary_search(K_sorted.begin(), K_sorted.end(), T + w)) score += 200;
            if (w > T && std::binary_search(K_sorted.begin(), K_sorted.end(), w - T)) score += 200;
            if ((T % w) == 0ULL && std::binary_search(K_sorted.begin(), K_sorted.end(), T / w)) score += 200;
            if (T <= L / w && std::binary_search(K_sorted.begin(), K_sorted.end(), T * w)) score += 200;
            uint64_t diff = (T > w) ? (T - w) : (w - T);
            if (diff > 0 && diff < (T >> 8)) score += 30;
        }
    }
    return score;
}

struct DestroyChoice {
    int target_node = -1;
    uint64_t target_val = 0;
    int budget = 0;
};

}  // namespace

// ============================================================================
// Public: CPU S1(K) Generator with Adaptive High-Leverage Cap
// ============================================================================

void build_s1_cpu(
    const std::vector<uint64_t>& K_sorted,
    uint64_t value_limit,
    std::vector<S1Entry>& S1_sorted,
    int max_s1) {
    S1_sorted.clear();
    const int nK = static_cast<int>(K_sorted.size());
    if (nK == 0) return;

    const int cap = std::min(max_s1, kMaxS1);
    FastU64Set seen;
    seen.init(static_cast<size_t>(nK) * static_cast<size_t>(nK) * 2 + 64);
    for (uint64_t k : K_sorted) seen.insert(k);

    std::vector<S1Entry> prio;  // products, exact quotients, and small constants (<= 1e6)
    std::vector<S1Entry> rest;  // larger sums & differences
    prio.reserve(std::min<size_t>(cap, static_cast<size_t>(nK) * nK));
    rest.reserve(std::min<size_t>(kMaxS1, static_cast<size_t>(nK) * nK));

    auto try_add = [&](uint64_t v, uint16_t a, uint16_t b, uint8_t op, bool high_prio) {
        if (v == 0ULL || v > value_limit) return;
        if (!seen.insert(v)) return;
        S1Entry e{v, a, b, op, {0, 0, 0}};
        if (high_prio || v <= 1000000ULL) {
            prio.push_back(e);
        } else {
            rest.push_back(e);
        }
    };

    if (!seen.contains(1ULL)) {
        try_add(1ULL, 0, 0, OP_DIV, true);
    }

    for (int i = 0; i < nK; ++i) {
        const uint64_t a = K_sorted[i];
        const uint64_t a_mul_lim = value_limit / a;

        if (a <= value_limit - a) try_add(a + a, static_cast<uint16_t>(i), static_cast<uint16_t>(i), OP_ADD, true);
        if (a <= a_mul_lim) try_add(a * a, static_cast<uint16_t>(i), static_cast<uint16_t>(i), OP_MUL, true);

        for (int j = i + 1; j < nK; ++j) {
            const uint64_t b = K_sorted[j];
            if (b <= a_mul_lim) {
                try_add(a * b, static_cast<uint16_t>(i), static_cast<uint16_t>(j), OP_MUL, true);
            }
            if ((b % a) == 0ULL) {
                try_add(b / a, static_cast<uint16_t>(j), static_cast<uint16_t>(i), OP_DIV, true);
            }
            if (a <= value_limit - b) {
                try_add(a + b, static_cast<uint16_t>(i), static_cast<uint16_t>(j), OP_ADD, false);
            }
            try_add(b - a, static_cast<uint16_t>(j), static_cast<uint16_t>(i), OP_SUB, false);
        }
    }

    const size_t total = prio.size() + rest.size();
    if (static_cast<int>(total) <= cap) {
        // 100% EXACT — zero pruning!
        S1_sorted.reserve(total);
        S1_sorted.insert(S1_sorted.end(), prio.begin(), prio.end());
        S1_sorted.insert(S1_sorted.end(), rest.begin(), rest.end());
    } else {
        // Keep high-leverage entries first, then uniformly strided bit-diverse slice of the remainder
        S1_sorted.reserve(cap);
        if (static_cast<int>(prio.size()) <= cap) {
            S1_sorted.insert(S1_sorted.end(), prio.begin(), prio.end());
            int rem = cap - static_cast<int>(S1_sorted.size());
            if (rem > 0 && !rest.empty()) {
                std::sort(rest.begin(), rest.end(), [](const S1Entry& x, const S1Entry& y) {
                    return x.val < y.val;
                });
                // Strided uniform sample across the entire sorted dynamic range (0..60 bits!)
                double step = static_cast<double>(rest.size()) / static_cast<double>(rem);
                for (int idx = 0; idx < rem; ++idx) {
                    size_t pos = std::min(rest.size() - 1, static_cast<size_t>(idx * step));
                    S1_sorted.push_back(rest[pos]);
                }
            }
        } else {
            // Even prio exceeds cap: sort prio and take uniform bit-diverse sample
            std::sort(prio.begin(), prio.end(), [](const S1Entry& x, const S1Entry& y) {
                return x.val < y.val;
            });
            double step = static_cast<double>(prio.size()) / static_cast<double>(cap);
            for (int idx = 0; idx < cap; ++idx) {
                size_t pos = std::min(prio.size() - 1, static_cast<size_t>(idx * step));
                S1_sorted.push_back(prio[pos]);
            }
        }
    }

    std::sort(S1_sorted.begin(), S1_sorted.end(), [](const S1Entry& x, const S1Entry& y) {
        return x.val < y.val;
    });
}

// ============================================================================
// Public: Exact Host Witness Reconstructor & __int128 Verifier
// ============================================================================

bool reconstruct_gpu_hit(
    const VerifiedGpuHit& hit,
    uint64_t X,
    const std::vector<uint64_t>& K_sorted,
    const std::vector<S1Entry>& S1_sorted,
    uint64_t value_limit,
    RebuildCandidate& out) {
    out.target = X;
    out.form = hit.form;
    out.new_vals.clear();
    out.net_ops = 0;

    const int nK = static_cast<int>(K_sorted.size());
    const int nS1 = static_cast<int>(S1_sorted.size());

    std::unordered_set<uint64_t> avail;
    avail.reserve(K_sorted.size() + 16);
    for (uint64_t k : K_sorted) avail.insert(k);

    auto emit_step = [&](OpCode op, uint64_t a, uint64_t b, uint64_t expected) -> bool {
        if (!avail.count(a) || !avail.count(b)) return false;
        uint64_t res = 0;
        if (!eval_op_u64(op, a, b, value_limit, res)) return false;
        if (res != expected) return false;
        if (!avail.count(res)) {
            avail.insert(res);
            out.new_vals.push_back(res);
        }
        return true;
    };

    auto emit_s1 = [&](uint32_t s_idx) -> bool {
        if (s_idx >= static_cast<uint32_t>(nS1)) return false;
        const auto& e = S1_sorted[s_idx];
        if (avail.count(e.val)) return true;
        if (e.ka >= nK || e.kb >= nK) return false;
        return emit_step(static_cast<OpCode>(e.op), K_sorted[e.ka], K_sorted[e.kb], e.val);
    };

    auto emit_witness = [&](const D2Witness& w) -> bool {
        if (w.tier == 0) {
            return w.idx_a < static_cast<uint32_t>(nK) && K_sorted[w.idx_a] == w.val;
        }
        if (w.tier == 1) {
            if (w.idx_a >= static_cast<uint32_t>(nS1) || S1_sorted[w.idx_a].val != w.val) return false;
            return emit_s1(w.idx_a);
        }
        if (w.tier == 2) {
            if (!emit_s1(w.idx_a)) return false;
            uint64_t s = S1_sorted[w.idx_a].val;
            if (w.op_dir == D2_S_DBL) return emit_step(OP_ADD, s, s, w.val);
            if (w.op_dir == D2_S_SQ) return emit_step(OP_MUL, s, s, w.val);
            if (w.idx_b >= static_cast<uint16_t>(nK)) return false;
            uint64_t k = K_sorted[w.idx_b];
            switch (w.op_dir) {
                case D2_S_ADD_K: return emit_step(OP_ADD, s, k, w.val);
                case D2_S_SUB_K: return emit_step(OP_SUB, s, k, w.val);
                case D2_K_SUB_S: return emit_step(OP_SUB, k, s, w.val);
                case D2_S_MUL_K: return emit_step(OP_MUL, s, k, w.val);
                case D2_S_DIV_K: return emit_step(OP_DIV, s, k, w.val);
                case D2_K_DIV_S: return emit_step(OP_DIV, k, s, w.val);
                default: return false;
            }
        }
        return false;
    };

    auto emit_goal_to_X = [&](uint8_t gk, uint64_t Y, uint32_t ref_idx) -> bool {
        if (gk == GOAL_DIRECT) return Y == X;
        uint64_t ref = 0;
        if (gk <= GOAL_X_DIV_K) {
            if (ref_idx >= static_cast<uint32_t>(nK)) return false;
            ref = K_sorted[ref_idx];
        } else {
            if (!emit_s1(ref_idx)) return false;
            ref = S1_sorted[ref_idx].val;
        }
        switch (gk) {
            case GOAL_X_ADD_K:
            case GOAL_X_ADD_S1:
                return emit_step(OP_SUB, Y, ref, X);
            case GOAL_X_SUB_K:
            case GOAL_X_SUB_S1:
                return emit_step(OP_ADD, Y, ref, X);
            case GOAL_K_SUB_X:
            case GOAL_S1_SUB_X:
                return emit_step(OP_SUB, ref, Y, X);
            case GOAL_X_MUL_K:
            case GOAL_X_MUL_S1:
                return emit_step(OP_DIV, Y, ref, X);
            case GOAL_X_DIV_K:
            case GOAL_X_DIV_S1:
                return emit_step(OP_MUL, Y, ref, X);
            default:
                return false;
        }
    };

    auto emit_dir = [&](OpCode op, uint8_t dir, uint64_t left, uint64_t right, uint64_t expected) -> bool {
        return (dir == 0) ? emit_step(op, left, right, expected)
                          : emit_step(op, right, left, expected);
    };

    bool ok = false;
    switch (hit.form) {
        case FORM_3_D2_K:
        case FORM_4_D2_K_K: {
            if (!emit_witness(hit.w1)) return false;
            uint64_t d = hit.w1.val;
            if (hit.extra_a == 0xFFFFFFFEu) {
                if (!emit_step(OP_ADD, d, d, hit.mid_val)) return false;
            } else if (hit.extra_a == 0xFFFFFFFFu) {
                if (!emit_step(OP_MUL, d, d, hit.mid_val)) return false;
            } else {
                if (hit.extra_a >= static_cast<uint32_t>(nK)) return false;
                uint64_t k1 = K_sorted[hit.extra_a];
                if (!emit_dir(static_cast<OpCode>(hit.combine_op), hit.dir_flag, d, k1, hit.mid_val)) {
                    return false;
                }
            }
            ok = emit_goal_to_X(hit.goal_kind, hit.mid_val, hit.extra_b);
            break;
        }
        case FORM_3_S1_S1:
        case FORM_4_D2_S1: {
            if (!emit_s1(hit.extra_a)) return false;
            if (!emit_witness(hit.w1)) return false;
            uint64_t s = S1_sorted[hit.extra_a].val;
            ok = emit_dir(static_cast<OpCode>(hit.combine_op), hit.dir_flag, hit.w1.val, s, X);
            break;
        }
        case FORM_4_S1_S1_K:
        case FORM_5_D2_S1_K: {
            if (!emit_s1(hit.extra_a)) return false;
            if (!emit_witness(hit.w1)) return false;
            uint64_t s = S1_sorted[hit.extra_a].val;
            if (!emit_dir(static_cast<OpCode>(hit.combine_op), hit.dir_flag, hit.w1.val, s, hit.mid_val)) {
                return false;
            }
            ok = emit_goal_to_X(hit.goal_kind, hit.mid_val, hit.extra_b);
            break;
        }
        case FORM_5_D2_D2: {
            if (!emit_witness(hit.w1)) return false;
            if (!emit_witness(hit.w2)) return false;
            ok = emit_dir(static_cast<OpCode>(hit.combine_op), hit.dir_flag, hit.w1.val, hit.w2.val, X);
            break;
        }
        case FORM_5_D2_D2_MUL: {
            if (!emit_witness(hit.w1)) return false;
            if (!emit_witness(hit.w2)) return false;
            ok = emit_step(OP_MUL, hit.w1.val, hit.w2.val, X);
            break;
        }
        case FORM_6_S1_S1_D2: {
            if (!emit_s1(hit.extra_a)) return false;
            if (!emit_s1(hit.extra_b)) return false;
            if (!emit_witness(hit.w1)) return false;
            uint64_t A = S1_sorted[hit.extra_a].val;
            uint64_t B = S1_sorted[hit.extra_b].val;
            if (!emit_step(OP_MUL, A, B, hit.mid_val)) return false;
            ok = emit_dir(static_cast<OpCode>(hit.combine_op), hit.dir_flag, hit.mid_val, hit.w1.val, X);
            break;
        }
        case FORM_6_D2_K_D2: {
            if (hit.extra_a >= static_cast<uint32_t>(nK)) return false;
            if (!emit_witness(hit.w1)) return false;
            if (!emit_witness(hit.w2)) return false;
            uint64_t k = K_sorted[hit.extra_a];
            if (!emit_step(OP_MUL, hit.w1.val, k, hit.mid_val)) return false;
            ok = emit_dir(static_cast<OpCode>(hit.combine_op), hit.dir_flag, hit.mid_val, hit.w2.val, X);
            break;
        }
        case FORM_6_GOAL_D2_D2: {
            if (!emit_witness(hit.w1)) return false;
            if (!emit_witness(hit.w2)) return false;
            if (!emit_dir(static_cast<OpCode>(hit.combine_op), hit.dir_flag, hit.w1.val, hit.w2.val, hit.mid_val)) {
                return false;
            }
            ok = emit_goal_to_X(hit.goal_kind, hit.mid_val, hit.extra_a);
            break;
        }
        case FORM_6_GOAL_D2_MUL: {
            if (!emit_witness(hit.w1)) return false;
            if (!emit_witness(hit.w2)) return false;
            if (!emit_step(OP_MUL, hit.w1.val, hit.w2.val, hit.mid_val)) return false;
            ok = emit_goal_to_X(hit.goal_kind, hit.mid_val, hit.extra_a);
            break;
        }
        case FORM_D3_D2_S1_D2: {
            if (!emit_s1(hit.extra_a)) return false;
            if (!emit_witness(hit.w1)) return false;
            if (!emit_witness(hit.w2)) return false;
            uint64_t s1 = S1_sorted[hit.extra_a].val;
            if (!emit_step(OP_MUL, hit.w1.val, s1, hit.mid_val)) return false;
            ok = emit_dir(static_cast<OpCode>(hit.combine_op), hit.dir_flag, hit.mid_val, hit.w2.val, X);
            break;
        }
        case FORM_7_D2_QUOT_NUDGE: {
            if (hit.dir_flag == 0) {
                // X = w1 * w2 (exact, r == 0)
                if (!emit_witness(hit.w1)) return false;
                if (!emit_witness(hit.w2)) return false;
                ok = emit_step(OP_MUL, hit.w1.val, hit.w2.val, X);
            } else if (hit.dir_flag == 1) {
                // X = (w1 * w2) +- K[extra_a]
                if (hit.extra_a >= static_cast<uint32_t>(nK)) return false;
                if (!emit_witness(hit.w1)) return false;
                if (!emit_witness(hit.w2)) return false;
                if (!emit_step(OP_MUL, hit.w1.val, hit.w2.val, hit.mid_val)) return false;
                uint64_t r = K_sorted[hit.extra_a];
                ok = emit_step(static_cast<OpCode>(hit.combine_op), hit.mid_val, r, X);
            } else if (hit.dir_flag == 2) {
                // X = (w1 * w2) +- S1[extra_a]
                if (!emit_s1(hit.extra_a)) return false;
                if (!emit_witness(hit.w1)) return false;
                if (!emit_witness(hit.w2)) return false;
                if (!emit_step(OP_MUL, hit.w1.val, hit.w2.val, hit.mid_val)) return false;
                uint64_t r = S1_sorted[hit.extra_a].val;
                ok = emit_step(static_cast<OpCode>(hit.combine_op), hit.mid_val, r, X);
            } else if (hit.dir_flag == 3) {
                // X = (d1 * w1) +- w2 where d1 is packed D2 witness in (extra_a, extra_b)
                uint32_t s_idx = hit.extra_a;
                uint16_t k_idx = static_cast<uint16_t>((hit.extra_b >> 8) & 0xFFFFu);
                uint8_t op_dir = static_cast<uint8_t>(hit.extra_b & 0xFFu);
                if (!emit_s1(s_idx)) return false;
                uint64_t s = S1_sorted[s_idx].val;
                uint64_t d1 = 0;
                bool ok_d1 = false;
                if (op_dir == D2_S_DBL) {
                    ok_d1 = eval_op_u64(OP_ADD, s, s, value_limit, d1) && emit_step(OP_ADD, s, s, d1);
                } else if (op_dir == D2_S_SQ) {
                    ok_d1 = eval_op_u64(OP_MUL, s, s, value_limit, d1) && emit_step(OP_MUL, s, s, d1);
                } else if (k_idx < static_cast<uint16_t>(nK)) {
                    uint64_t kv = K_sorted[k_idx];
                    switch (op_dir) {
                        case D2_S_ADD_K: ok_d1 = eval_op_u64(OP_ADD, s, kv, value_limit, d1) && emit_step(OP_ADD, s, kv, d1); break;
                        case D2_S_SUB_K: ok_d1 = eval_op_u64(OP_SUB, s, kv, value_limit, d1) && emit_step(OP_SUB, s, kv, d1); break;
                        case D2_K_SUB_S: ok_d1 = eval_op_u64(OP_SUB, kv, s, value_limit, d1) && emit_step(OP_SUB, kv, s, d1); break;
                        case D2_S_MUL_K: ok_d1 = eval_op_u64(OP_MUL, s, kv, value_limit, d1) && emit_step(OP_MUL, s, kv, d1); break;
                        case D2_S_DIV_K: ok_d1 = eval_op_u64(OP_DIV, s, kv, value_limit, d1) && emit_step(OP_DIV, s, kv, d1); break;
                        case D2_K_DIV_S: ok_d1 = eval_op_u64(OP_DIV, kv, s, value_limit, d1) && emit_step(OP_DIV, kv, s, d1); break;
                        default: ok_d1 = false; break;
                    }
                }
                if (!ok_d1) return false;
                if (!emit_witness(hit.w1)) return false;
                if (!emit_witness(hit.w2)) return false;
                if (!emit_step(OP_MUL, d1, hit.w1.val, hit.mid_val)) return false;
                ok = emit_step(static_cast<OpCode>(hit.combine_op), hit.mid_val, hit.w2.val, X);
            } else if (hit.dir_flag == 4) {
                // X = (K[extra_a] * w1) +- w2
                if (hit.extra_a >= static_cast<uint32_t>(nK)) return false;
                if (!emit_witness(hit.w1)) return false;
                if (!emit_witness(hit.w2)) return false;
                uint64_t m = K_sorted[hit.extra_a];
                if (!emit_step(OP_MUL, m, hit.w1.val, hit.mid_val)) return false;
                ok = emit_step(static_cast<OpCode>(hit.combine_op), hit.mid_val, hit.w2.val, X);
            } else if (hit.dir_flag == 5) {
                // X = (S1[extra_a] * w1) +- w2
                if (!emit_s1(hit.extra_a)) return false;
                if (!emit_witness(hit.w1)) return false;
                if (!emit_witness(hit.w2)) return false;
                uint64_t m = S1_sorted[hit.extra_a].val;
                if (!emit_step(OP_MUL, m, hit.w1.val, hit.mid_val)) return false;
                ok = emit_step(static_cast<OpCode>(hit.combine_op), hit.mid_val, hit.w2.val, X);
            }
            break;
        }
        default:
            return false;
    }

    if (!ok || !avail.count(X)) return false;
    out.net_ops = static_cast<uint8_t>(out.new_vals.size());
    return true;
}

bool reconstruct_joint_pair_hit(
    const JointPairHit& hit,
    uint64_t X1,
    uint64_t X2,
    const std::vector<uint64_t>& K_sorted,
    const std::vector<S1Entry>& S1_sorted,
    const std::vector<uint64_t>& mode2_w_vals,
    uint64_t value_limit,
    std::vector<uint64_t>& out_new_vals) {
    out_new_vals.clear();
    const int nK = static_cast<int>(K_sorted.size());
    const int nS1 = static_cast<int>(S1_sorted.size());

    std::unordered_set<uint64_t> avail;
    avail.reserve(K_sorted.size() + 32);
    for (uint64_t k : K_sorted) avail.insert(k);

    auto emit_step = [&](OpCode op, uint64_t a, uint64_t b, uint64_t expected) -> bool {
        if (!avail.count(a) || !avail.count(b)) return false;
        uint64_t res = 0;
        if (!eval_op_u64(op, a, b, value_limit, res)) return false;
        if (res != expected) return false;
        if (!avail.count(res)) {
            avail.insert(res);
            out_new_vals.push_back(res);
        }
        return true;
    };

    auto emit_s1 = [&](uint32_t s_idx) -> bool {
        if (s_idx >= static_cast<uint32_t>(nS1)) return false;
        const auto& e = S1_sorted[s_idx];
        if (avail.count(e.val)) return true;
        if (e.ka >= nK || e.kb >= nK) return false;
        return emit_step(static_cast<OpCode>(e.op), K_sorted[e.ka], K_sorted[e.kb], e.val);
    };

    auto emit_witness = [&](const D2Witness& w) -> bool {
        if (w.tier == 254) return true;  // r == 0 (unused)
        if (w.tier == 0) {
            return w.idx_a < static_cast<uint32_t>(nK) && K_sorted[w.idx_a] == w.val;
        }
        if (w.tier == 1) {
            if (w.idx_a >= static_cast<uint32_t>(nS1) || S1_sorted[w.idx_a].val != w.val) return false;
            return emit_s1(w.idx_a);
        }
        if (w.tier == 2) {
            if (!emit_s1(w.idx_a)) return false;
            uint64_t s = S1_sorted[w.idx_a].val;
            if (w.op_dir == D2_S_DBL) return emit_step(OP_ADD, s, s, w.val);
            if (w.op_dir == D2_S_SQ) return emit_step(OP_MUL, s, s, w.val);
            if (w.idx_b >= static_cast<uint16_t>(nK)) return false;
            uint64_t k = K_sorted[w.idx_b];
            switch (w.op_dir) {
                case D2_S_ADD_K: return emit_step(OP_ADD, s, k, w.val);
                case D2_S_SUB_K: return emit_step(OP_SUB, s, k, w.val);
                case D2_K_SUB_S: return emit_step(OP_SUB, k, s, w.val);
                case D2_S_MUL_K: return emit_step(OP_MUL, s, k, w.val);
                case D2_S_DIV_K: return emit_step(OP_DIV, s, k, w.val);
                case D2_K_DIV_S: return emit_step(OP_DIV, k, s, w.val);
                default: return false;
            }
        }
        return false;
    };

    // 1. Emit hub w
    if (hit.mode == 1) {
        if (!emit_witness(hit.w_wit)) return false;
    } else if (hit.mode == 2) {
        for (uint64_t v : mode2_w_vals) {
            if (v == 0ULL || v > value_limit) return false;
            if (!avail.count(v)) {
                avail.insert(v);
                out_new_vals.push_back(v);
            }
        }
        if (!avail.count(hit.w_val)) return false;
    } else {
        return false;
    }

    auto emit_branch = [&](uint64_t X, uint8_t mtier, uint32_t midx,
                           uint64_t p_val, const D2Witness& rwit,
                           uint8_t op, uint8_t dir) -> bool {
        if (mtier == 0) {
            if (p_val != hit.w_val) return false;
        } else if (mtier == 1) {
            if (midx >= static_cast<uint32_t>(nK)) return false;
            if (!emit_step(OP_MUL, hit.w_val, K_sorted[midx], p_val)) return false;
        } else if (mtier == 2) {
            if (!emit_s1(midx)) return false;
            if (!emit_step(OP_MUL, hit.w_val, S1_sorted[midx].val, p_val)) return false;
        } else {
            return false;
        }

        if (rwit.tier == 254) {
            return p_val == X;
        }
        if (!emit_witness(rwit)) return false;
        return (dir == 0)
            ? emit_step(static_cast<OpCode>(op), p_val, rwit.val, X)
            : emit_step(static_cast<OpCode>(op), rwit.val, p_val, X);
    };

    if (!emit_branch(X1, hit.m1_tier, hit.m1_idx, hit.p1_val, hit.r1_wit, hit.op1, hit.dir1)) {
        return false;
    }
    if (!emit_branch(X2, hit.m2_tier, hit.m2_idx, hit.p2_val, hit.r2_wit, hit.op2, hit.dir2)) {
        return false;
    }
    return avail.count(X1) && avail.count(X2);
}

// ============================================================================
// Public: Main Host-GPU Coupled Lateral Rebuild & Quench Solver
// ============================================================================

PuzzleSolveReport solve_puzzle_d2_lateral(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& init_program,
    GpuD2Oracle& oracle,
    const SolverOptions& opts) {
    const auto t_start = Clock::now();
    PuzzleSolveReport rep{};
    rep.id = puzzle.id;
    rep.n_targets = static_cast<int>(puzzle.targets.size());

    uint64_t max_t = 0;
    for (int64_t tv : puzzle.targets) {
        if (static_cast<uint64_t>(tv) > max_t) max_t = static_cast<uint64_t>(tv);
    }
    int bits = 0;
    uint64_t tmp = max_t;
    while (tmp > 0ULL) { tmp >>= 1; ++bits; }
    rep.max_target_bits = bits;
    rep.ceiling_ratio = static_cast<double>(max_t) / static_cast<double>(puzzle.value_limit);

    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    const auto spec = to_sched_spec(puzzle);
    uint64_t rng = sm64(opts.seed ^ static_cast<uint64_t>(max_t));

    // 1. Validate or build initial program
    std::vector<santa2026::Instruction> best_prog = init_program;
    if (best_prog.empty() || !santa2026::verify_program(puzzle, best_prog, false).valid) {
        best_prog = build_clean_seed_program(puzzle, rng);
    }
    auto init_vr = santa2026::verify_program(puzzle, best_prog, true);
    if (!init_vr.valid) {
        rep.verified_ok = false;
        return rep;
    }
    rep.init_len = static_cast<int>(best_prog.size());
    int best_peak = init_vr.peak_live_regs;

    // 2. Initial cross-recipe compaction + CPU quench
    std::vector<uint64_t> best_V = extract_value_set(puzzle, best_prog);
    {
        auto t_sc = Clock::now();
        reg_sched::ScheduleOptions sopts;
        sopts.mode = reg_sched::Mode::Fast;
        sopts.target_registers = puzzle.registers;
        sopts.early_stop_at_target = true;
        sopts.allow_cross_recipes = true;
        sopts.prune_dead_nodes = true;
        sopts.minimize_peak_strictly = false;
        sopts.max_recomputations = 0;
        sopts.seed = rng;
        auto sr = reg_sched::compact_program(spec, to_sched_program(best_prog), sopts);
        rep.total_sched_ms += elapsed_ms_since(t_sc);
        if (sr.feasible && sr.verified) {
            auto comp = from_sched_program(sr.program);
            auto vr = santa2026::verify_program(puzzle, comp, true);
            if (vr.valid && (comp.size() < best_prog.size() ||
                             (comp.size() == best_prog.size() && vr.peak_live_regs <= best_peak))) {
                best_prog = std::move(comp);
                best_peak = vr.peak_live_regs;
                best_V = extract_value_set(puzzle, best_prog);
            }
        }
    }
    {
        int qd = run_cpu_quencher(
            puzzle, spec, best_V, best_prog, best_peak, rng, opts.max_sched_recomp,
            rep.total_sched_ms, rep.total_quench_ms);
        rep.accepted_quench_drops += qd;
    }
    rep.after_compact_len = static_cast<int>(best_prog.size());

    std::vector<uint64_t> curr_V = best_V;
    std::vector<santa2026::Instruction> curr_prog = best_prog;
    int curr_peak = best_peak;

    std::unordered_set<uint64_t> queried_kx_keys;
    std::unordered_set<uint64_t> visited_V_hashes;
    visited_V_hashes.insert(hash_sorted_vec(curr_V));

    int lateral_since_best = 0;
    std::vector<S1Entry> S1_buf;
    std::vector<VerifiedGpuHit> gpu_hits;

    auto accum_qst = [&](const GpuQueryStats& qst) {
        ++rep.gpu_target_queries;
        rep.total_query_ms += qst.total_query_ms;
        rep.total_q3_ms += qst.q3_ms;
        rep.total_q4_ms += qst.q4_ms;
        rep.total_q5_ms += qst.q5_ms;
        rep.total_q6a_ms += qst.q6a_ms;
        rep.total_q6b_ms += qst.q6b_ms;
        rep.total_q6c_ms += qst.q6c_ms;
        rep.total_q6d_ms += qst.q6d_ms;
        rep.total_qd3_ms += qst.qd3_ms;
        rep.total_qnudge_ms += qst.q_qnudge_ms;
        rep.total_witness_ms += qst.witness_ms;
        rep.total_raw_bloom_hits += qst.raw_bloom_hits;
        rep.total_verified_hits += qst.verified_hits;
    };

    auto build_s1_and_gpu_d2 = [&](const std::vector<uint64_t>& K_sorted) -> bool {
        if (K_sorted.empty() || static_cast<int>(K_sorted.size()) > kMaxK) return false;
        auto ts1 = Clock::now();
        build_s1_cpu(K_sorted, L, S1_buf, kMaxS1);
        rep.total_cpu_s1_ms += elapsed_ms_since(ts1);
        if (S1_buf.empty()) return false;

        auto bst = oracle.build_d2(K_sorted, S1_buf, L);
        ++rep.gpu_d2_builds;
        rep.total_build_ms += bst.total_build_ms;
        rep.total_d2_inserted += bst.d2_ops_inserted;
        return true;
    };

    // v6: Overlap GPU 20M D2 Bloom build with CPU shifted Pollard-Rho factorization (0 extra wall time!)
    auto build_gpu_d2_and_factor = [&](
        const std::vector<uint64_t>& K_sorted,
        const std::vector<S1Entry>& S1_ref,
        uint64_t X,
        int max_ops,
        std::vector<DivisorPairQuery>& out_div_q,
        double factor_budget_ms = 12.0) {
        out_div_q.clear();
        oracle.build_d2_launch(K_sorted, S1_ref, L);
        if (opts.enable_shifted_factor && max_ops >= 5 && oracle.config().enable_6d) {
            auto tf0 = Clock::now();
            out_div_q = nt::build_shifted_factor_queries(
                X, K_sorted, &S1_ref, L, max_ops, factor_budget_ms, 131072);
            rep.total_factor_ms += elapsed_ms_since(tf0);
            rep.total_div_pairs_probed += out_div_q.size();
        }
        auto bst = oracle.build_d2_finish();
        ++rep.gpu_d2_builds;
        rep.total_build_ms += bst.total_build_ms;
        rep.total_d2_inserted += bst.d2_ops_inserted;
    };

    // Two-stage Tier 7/8/9 Small-Remainder MITM:
    // Takes top-M smallest R = |X - P| from 6A (S1*S1) and 6B (D2*K) and solves R in 3-5 ops!
    std::vector<SmallRemCand> rem_buf;
    std::vector<VerifiedGpuHit> rem_hits;
    auto run_rem_mitm = [&](
        uint64_t X,
        int budget,
        bool strict_only,
        const std::vector<uint64_t>& K_sorted,
        std::vector<RebuildCandidate>& out_strict,
        std::vector<RebuildCandidate>& out_lateral,
        std::unordered_set<uint64_t>& seen_hashes) {
        if (!oracle.config().enable_rem_mitm || budget < 7) return;
        const int max_q = oracle.config().max_rem_queries;
        if (max_q <= 0) return;

        auto tm0 = Clock::now();
        oracle.get_small_remainders(rem_buf, max_q);
        if (rem_buf.empty()) {
            rep.total_rem_mitm_ms += elapsed_ms_since(tm0);
            return;
        }

        const int rem_max_ops = std::min(budget - 4, 4);  // 3-op P + (<=4-op R) + 1 = <=8 ops (or <=7 with reuse)
        if (rem_max_ops < 3) {
            rep.total_rem_mitm_ms += elapsed_ms_since(tm0);
            return;
        }

        auto verify_prefix = [&](const SmallRemCand& c, std::vector<uint64_t>& p_vals) -> bool {
            p_vals.clear();
            if (c.R == 0ULL || c.P == 0ULL || c.P > L || c.P == X) return false;
            uint64_t diff = (c.P > X) ? (c.P - X) : (X - c.P);
            if (diff != c.R) return false;

            if (c.kind == 0) {
                if (c.idx_a >= S1_buf.size() || c.idx_b >= S1_buf.size()) return false;
                uint64_t s1 = S1_buf[c.idx_a].val;
                uint64_t s2 = S1_buf[c.idx_b].val;
                if (static_cast<unsigned __int128>(s1) * s2 != c.P) return false;
                p_vals.push_back(s1);
                p_vals.push_back(s2);
                p_vals.push_back(c.P);
                return true;
            } else if (c.kind == 1 || c.kind == 2) {
                if (c.idx_a >= S1_buf.size()) return false;
                uint64_t s = S1_buf[c.idx_a].val;
                uint64_t d1 = c.d1_val;
                bool ok_d1 = false;
                if (c.d1_op_dir == D2_S_DBL) {
                    ok_d1 = (static_cast<unsigned __int128>(s) + s == d1);
                } else if (c.d1_op_dir == D2_S_SQ) {
                    ok_d1 = (static_cast<unsigned __int128>(s) * s == d1);
                } else if (c.d1_k_idx < K_sorted.size()) {
                    uint64_t kb = K_sorted[c.d1_k_idx];
                    switch (c.d1_op_dir) {
                        case D2_S_ADD_K: ok_d1 = (static_cast<unsigned __int128>(s) + kb == d1); break;
                        case D2_S_SUB_K: ok_d1 = (s > kb && s - kb == d1); break;
                        case D2_K_SUB_S: ok_d1 = (kb > s && kb - s == d1); break;
                        case D2_S_MUL_K: ok_d1 = (static_cast<unsigned __int128>(s) * kb == d1); break;
                        case D2_S_DIV_K: ok_d1 = (kb > 0 && (s % kb) == 0ULL && s / kb == d1); break;
                        case D2_K_DIV_S: ok_d1 = (s > 0 && (kb % s) == 0ULL && kb / s == d1); break;
                        default: ok_d1 = false; break;
                    }
                }
                if (!ok_d1 || d1 == 0ULL || d1 > L) return false;
                if (c.kind == 1) {
                    if (c.idx_b >= K_sorted.size()) return false;
                    uint64_t km = K_sorted[c.idx_b];
                    if (static_cast<unsigned __int128>(d1) * km != c.P) return false;
                    p_vals.push_back(s);
                    p_vals.push_back(d1);
                    p_vals.push_back(c.P);
                } else {
                    if (c.idx_b >= S1_buf.size()) return false;
                    uint64_t sm = S1_buf[c.idx_b].val;
                    if (static_cast<unsigned __int128>(d1) * sm != c.P) return false;
                    p_vals.push_back(s);
                    p_vals.push_back(d1);
                    p_vals.push_back(sm);
                    p_vals.push_back(c.P);
                }
                return true;
            }
            return false;
        };

        auto emit_mitm = [&](const std::vector<uint64_t>& p_vals, const std::vector<uint64_t>& r_vals) {
            std::vector<uint64_t> merged;
            merged.reserve(p_vals.size() + r_vals.size() + 1);
            for (uint64_t v : p_vals) {
                if (!std::binary_search(K_sorted.begin(), K_sorted.end(), v)) merged.push_back(v);
            }
            for (uint64_t v : r_vals) {
                if (!std::binary_search(K_sorted.begin(), K_sorted.end(), v)) merged.push_back(v);
            }
            if (!std::binary_search(K_sorted.begin(), K_sorted.end(), X)) merged.push_back(X);
            std::sort(merged.begin(), merged.end());
            merged.erase(std::unique(merged.begin(), merged.end()), merged.end());

            int net_ops = static_cast<int>(merged.size());
            if (net_ops > budget) return;
            if (strict_only && net_ops >= budget) return;

            uint64_t ch = hash_sorted_vec(merged);
            if (!seen_hashes.insert(ch).second) return;

            if (net_ops < 16) ++rep.hits_by_ops[net_ops];
            ++rep.hits_by_form[FORM_7_REM_MITM];

            RebuildCandidate rc{X, FORM_7_REM_MITM, static_cast<uint8_t>(net_ops), std::move(merged)};
            if (net_ops < budget) {
                out_strict.push_back(std::move(rc));
            } else if (!strict_only && opts.enable_lateral_walk) {
                out_lateral.push_back(std::move(rc));
            }
        };

        std::vector<uint64_t> p_vals;
        int strict_found = 0;
        for (const auto& c : rem_buf) {
            if (elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) break;
            if (!verify_prefix(c, p_vals)) continue;
            int p_extra = (c.kind == 2) ? 4 : 3;
            int local_max_r = std::min(budget - p_extra, 4);
            if (local_max_r < 2) continue;

            RebuildCandidate r12;
            if (cpu_find_1_2_op_sorted(c.R, K_sorted, S1_buf, L, local_max_r, r12)) {
                size_t before = out_strict.size();
                emit_mitm(p_vals, r12.new_vals);
                if (out_strict.size() > before) ++strict_found;
                if (strict_found >= 3) break;
                continue;
            }
            if (local_max_r < 3) continue;

            auto qst = oracle.query_target(c.R, local_max_r, false, {}, rem_hits, false);
            rep.total_raw_bloom_hits += qst.raw_bloom_hits;
            rep.total_verified_hits += qst.verified_hits;

            for (const auto& vh : rem_hits) {
                RebuildCandidate rc_r;
                if (!reconstruct_gpu_hit(vh, c.R, K_sorted, S1_buf, L, rc_r)) {
                    ++rep.reconstruct_failures;
                    continue;
                }
                size_t before = out_strict.size();
                emit_mitm(p_vals, rc_r.new_vals);
                if (out_strict.size() > before) ++strict_found;
                if (strict_found >= 4) break;
            }
            if (strict_found >= 3) break;
        }

        // If budget >= 9 (55-60 bit hard targets) and no strict win yet, try 5-op R on top 4 remainders!
        if (strict_found == 0 && budget >= 9) {
            int deep_tries = std::min<int>(4, static_cast<int>(rem_buf.size()));
            for (int di = 0; di < deep_tries; ++di) {
                if (elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) break;
                const auto& c = rem_buf[di];
                if (!verify_prefix(c, p_vals)) continue;
                int p_extra = (c.kind == 2) ? 4 : 3;
                if (budget - p_extra < 5) continue;
                auto qst = oracle.query_target(c.R, 5, false, {}, rem_hits, false);
                rep.total_raw_bloom_hits += qst.raw_bloom_hits;
                rep.total_verified_hits += qst.verified_hits;
                for (const auto& vh : rem_hits) {
                    RebuildCandidate rc_r;
                    if (!reconstruct_gpu_hit(vh, c.R, K_sorted, S1_buf, L, rc_r)) {
                        ++rep.reconstruct_failures;
                        continue;
                    }
                    size_t before = out_strict.size();
                    emit_mitm(p_vals, rc_r.new_vals);
                    if (out_strict.size() > before) ++strict_found;
                    if (strict_found >= 3) break;
                }
                if (strict_found >= 2) break;
            }
        }

        rep.total_rem_mitm_ms += elapsed_ms_since(tm0);
    };

    // v5 Ceiling-Safe Quotient-Split (X = q * m +- r, q*m <= L) & Exact-Division 6A (X = (s1*s2 +- d2)/k)
    std::vector<QuotSplitCand> quot_buf;
    std::vector<VerifiedGpuHit> quot_hits;
    auto run_quot_split_mitm = [&](
        uint64_t X,
        int budget,
        bool strict_only,
        const std::vector<uint64_t>& K_sorted,
        std::vector<RebuildCandidate>& out_strict,
        std::vector<RebuildCandidate>& out_lateral,
        std::unordered_set<uint64_t>& seen_hashes) {
        if (!oracle.config().enable_quot_split || budget < 6) return;
        const int max_q = oracle.config().max_quot_queries;
        if (max_q <= 0) return;

        auto tq0 = Clock::now();
        oracle.get_quot_splits(quot_buf, max_q);

        auto emit_qs = [&](const std::vector<uint64_t>& vals) {
            std::vector<uint64_t> merged;
            merged.reserve(vals.size() + 1);
            for (uint64_t v : vals) {
                if (!std::binary_search(K_sorted.begin(), K_sorted.end(), v)) merged.push_back(v);
            }
            if (!std::binary_search(K_sorted.begin(), K_sorted.end(), X)) merged.push_back(X);
            std::sort(merged.begin(), merged.end());
            merged.erase(std::unique(merged.begin(), merged.end()), merged.end());

            int net_ops = static_cast<int>(merged.size());
            if (net_ops > budget) return;
            if (strict_only && net_ops >= budget) return;
            uint64_t ch = hash_sorted_vec(merged);
            if (!seen_hashes.insert(ch).second) return;

            if (net_ops < 16) ++rep.hits_by_ops[net_ops];
            ++rep.hits_by_form[FORM_7_QUOT_SPLIT];

            RebuildCandidate rc{X, FORM_7_QUOT_SPLIT, static_cast<uint8_t>(net_ops), std::move(merged)};
            if (net_ops < budget) {
                out_strict.push_back(std::move(rc));
            } else if (!strict_only && opts.enable_lateral_walk) {
                out_lateral.push_back(std::move(rc));
            }
        };

        int strict_found = 0;
        std::vector<uint64_t> prefix;
        for (const auto& qc : quot_buf) {
            if (elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) break;
            if (qc.q < 2ULL || qc.P == 0ULL || qc.P > L) continue;
            prefix.clear();
            uint64_t m = 0;
            if (qc.m_tier == 0) {
                if (qc.m_idx >= K_sorted.size()) continue;
                m = K_sorted[qc.m_idx];
            } else if (qc.m_tier == 1) {
                if (qc.m_idx >= S1_buf.size()) continue;
                m = S1_buf[qc.m_idx].val;
                prefix.push_back(m);
            } else {
                continue;
            }
            if (static_cast<unsigned __int128>(qc.q) * m != qc.P) continue;
            uint64_t r = 0;
            if (qc.r_tier == 254) {
                if (qc.P != X) continue;
            } else {
                if (qc.r_tier == 0) {
                    if (qc.r_idx >= K_sorted.size()) continue;
                    r = K_sorted[qc.r_idx];
                } else if (qc.r_tier == 1) {
                    if (qc.r_idx >= S1_buf.size()) continue;
                    r = S1_buf[qc.r_idx].val;
                    prefix.push_back(r);
                } else {
                    continue;
                }
                uint64_t chk = 0;
                if (!eval_op_u64(static_cast<OpCode>(qc.combine_op), qc.P, r, L, chk) || chk != X) continue;
                prefix.push_back(qc.P);
            }

            // Extra ops beyond q: prefix.size() + 1 (final X)
            int extra = static_cast<int>(prefix.size()) + 1;
            int q_max_ops = std::min(budget - extra, 5);
            if (q_max_ops < 1) continue;

            RebuildCandidate q12;
            if (cpu_find_1_2_op_sorted(qc.q, K_sorted, S1_buf, L, q_max_ops, q12)) {
                std::vector<uint64_t> all = prefix;
                all.insert(all.end(), q12.new_vals.begin(), q12.new_vals.end());
                size_t before = out_strict.size();
                emit_qs(all);
                if (out_strict.size() > before) ++strict_found;
                if (strict_found >= 3) break;
                continue;
            }
            if (q_max_ops < 3) continue;

            // Keep subqueries ultra-fast (<=4 ops first, or 5 ops when q <= 2^40)
            int run_ops = (q_max_ops >= 5 && qc.q <= (1ULL << 42)) ? 5 : std::min(q_max_ops, 4);
            auto qst = oracle.query_target(qc.q, run_ops, false, {}, quot_hits, false);
            rep.total_raw_bloom_hits += qst.raw_bloom_hits;
            rep.total_verified_hits += qst.verified_hits;

            for (const auto& vh : quot_hits) {
                RebuildCandidate rc_q;
                if (!reconstruct_gpu_hit(vh, qc.q, K_sorted, S1_buf, L, rc_q)) {
                    ++rep.reconstruct_failures;
                    continue;
                }
                std::vector<uint64_t> all = prefix;
                all.insert(all.end(), rc_q.new_vals.begin(), rc_q.new_vals.end());
                size_t before = out_strict.size();
                emit_qs(all);
                if (out_strict.size() > before) ++strict_found;
                if (strict_found >= 4) break;
            }
            if (strict_found >= 3) break;
        }

        // Ceiling-safe Exact-Division 6A: for smallest k in K with X*k <= L, probe Y = X*k = s1*s2 +- d2
        if (strict_found == 0 && budget >= 6) {
            const uint64_t mul_lim = L / X;
            int tried_k = 0;
            for (uint64_t k : K_sorted) {
                if (k < 2ULL) continue;
                if (k > mul_lim || tried_k >= 6) break;
                if (elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) break;
                ++tried_k;
                uint64_t Y = X * k;
                auto qst = oracle.query_6a_only(Y, quot_hits);
                rep.total_raw_bloom_hits += qst.raw_bloom_hits;
                rep.total_verified_hits += qst.verified_hits;
                for (const auto& vh : quot_hits) {
                    RebuildCandidate rc_y;
                    if (!reconstruct_gpu_hit(vh, Y, K_sorted, S1_buf, L, rc_y)) {
                        ++rep.reconstruct_failures;
                        continue;
                    }
                    uint64_t chk = 0;
                    if (!eval_op_u64(OP_DIV, Y, k, L, chk) || chk != X) continue;
                    std::vector<uint64_t> all = rc_y.new_vals;
                    all.push_back(X);
                    size_t before = out_strict.size();
                    emit_qs(all);
                    if (out_strict.size() > before) ++strict_found;
                    if (strict_found >= 3) break;
                }
                if (strict_found >= 2) break;
            }
        }

        rep.total_quot_split_ms += elapsed_ms_since(tq0);
    };

    const int n_unique_starts = [&]() {
        std::vector<uint64_t> sv(puzzle.starting_values.begin(), puzzle.starting_values.end());
        std::sort(sv.begin(), sv.end());
        sv.erase(std::unique(sv.begin(), sv.end()), sv.end());
        return static_cast<int>(sv.size());
    }();

    auto try_commit_V = [&](
        const std::vector<uint64_t>& next_V,
        bool is_strict,
        bool allow_thorough,
        int hit_cost,
        uint8_t hit_form,
        uint64_t replaced_target = 0ULL,
        bool from_windowed_k = false) -> bool {
        std::vector<santa2026::Instruction> cand_prog;
        int cand_peak = 0;
        int remats_used = 0;
        rng = sm64(rng);
        // If next_V has >= 2 ops of headroom below curr_prog, allow bounded Belady rematerialization
        // rescue (up to min(4, saving-1)) ONLY when peak > 48, requiring strictly shorter final program!
        int est_zero_recomp_len = std::max(0, static_cast<int>(next_V.size()) - n_unique_starts);
        int saving_headroom = static_cast<int>(curr_prog.size()) - est_zero_recomp_len;
        int eff_recomp = opts.max_sched_recomp;
        if (opts.enable_remat_rescue && is_strict && saving_headroom >= 2) {
            eff_recomp = std::max(eff_recomp, std::min(4, saving_headroom - 1));
        }
        int max_final_len = is_strict ? (static_cast<int>(curr_prog.size()) - 1)
                                      : static_cast<int>(curr_prog.size());
        if (!schedule_and_verify(
                puzzle, spec, next_V, rng, eff_recomp,
                allow_thorough, cand_prog, cand_peak, rep.total_sched_ms, opts.verbose,
                &curr_prog, replaced_target, max_final_len, &remats_used)) {
            return false;
        }
        if (is_strict && cand_prog.size() >= curr_prog.size()) return false;
        if (!is_strict && cand_prog.size() > curr_prog.size()) return false;

        curr_prog = std::move(cand_prog);
        curr_peak = cand_peak;
        curr_V = extract_value_set(puzzle, curr_prog);
        visited_V_hashes.insert(hash_sorted_vec(curr_V));

        if (is_strict) {
            ++rep.accepted_strict_moves;
            if (remats_used > 0) ++rep.accepted_remat_rescues;
            if (from_windowed_k) ++rep.accepted_windowed_k_wins;
            if (hit_form == FORM_5_D2_D2_MUL || hit_form == FORM_6_GOAL_D2_MUL) {
                ++rep.accepted_shifted_factor_wins;
            }
            if (hit_cost >= 0 && hit_cost < 16) ++rep.wins_by_ops[hit_cost];
            if (hit_form < kMaxHitForms) ++rep.wins_by_form[hit_form];
        } else {
            ++rep.accepted_lateral_moves;
        }

        int qd = run_cpu_quencher(
            puzzle, spec, curr_V, curr_prog, curr_peak, rng, opts.max_sched_recomp,
            rep.total_sched_ms, rep.total_quench_ms);
        rep.accepted_quench_drops += qd;
        // If peak hit register ceiling (48), run a quick 20ms peak-minimization pass to unlock future splices!
        if (curr_peak >= puzzle.registers) {
            auto td0 = Clock::now();
            reg_sched::ScheduleOptions copts;
            copts.mode = reg_sched::Mode::Fast;
            copts.target_registers = puzzle.registers;
            copts.early_stop_at_target = false;
            copts.minimize_peak_strictly = true;
            copts.max_recomputations = 0;
            copts.time_budget_ms = 20.0;
            copts.seed = sm64(rng ^ 0x55aa55aaULL);
            copts.verify = true;
            auto cr = reg_sched::compact_program(spec, to_sched_program(curr_prog), copts);
            rep.total_sched_ms += elapsed_ms_since(td0);
            if (cr.feasible && cr.verified && cr.program.size() <= curr_prog.size() &&
                (cr.program.size() < curr_prog.size() || cr.peak_registers < curr_peak)) {
                auto cp = from_sched_program(cr.program);
                auto vr = santa2026::verify_program(puzzle, cp, true);
                if (vr.valid && (cp.size() < curr_prog.size() || vr.peak_live_regs < curr_peak)) {
                    curr_prog = std::move(cp);
                    curr_peak = vr.peak_live_regs;
                    curr_V = extract_value_set(puzzle, curr_prog);
                }
            }
        }
        visited_V_hashes.insert(hash_sorted_vec(curr_V));

        if (curr_prog.size() < best_prog.size() ||
            (curr_prog.size() == best_prog.size() && curr_peak < best_peak)) {
            if (curr_prog.size() < best_prog.size()) {
                lateral_since_best = 0;
            }
            best_prog = curr_prog;
            best_peak = curr_peak;
            best_V = curr_V;
        }
        return true;
    };

    // ------------------------------------------------------------------
    // Phase A (Fast Batch-4 Opening Sweep):
    // When |curr_V| is large (>= 180) and many targets have budget >= 6,
    // amortize 1 GPU D2 build across up to 4 disjoint targets at once!
    // ------------------------------------------------------------------
    if (opts.enable_batch_sweep && curr_V.size() >= 180) {
        double batch_deadline = opts.seconds_per_puzzle * 0.35;
        bool batch_progress = true;
        while (batch_progress && elapsed_sec_since(t_start) < batch_deadline) {
            batch_progress = false;
            auto vg = reg_sched::build_value_graph(spec, curr_V, /*discover_all_recipes=*/true);
            FastReachGraph frg;
            frg.init(vg);

            std::vector<DestroyChoice> cands;
            std::vector<uint64_t> tmpK;
            for (int tid : vg.target_node_ids) {
                if (vg.is_start[tid]) continue;
                int b = 0;
                if (!compute_surviving_pool(frg, {tid}, false, tmpK, b)) continue;
                if (b >= 6) cands.push_back(DestroyChoice{tid, vg.values[tid], b});
            }
            if (cands.size() < 4) break;
            std::sort(cands.begin(), cands.end(), [](const DestroyChoice& a, const DestroyChoice& b) {
                return a.budget > b.budget;
            });

            // Partition into disjoint batches of 4
            std::vector<uint8_t> used(cands.size(), 0);
            for (size_t s = 0; s < cands.size(); ++s) {
                if (used[s] || elapsed_sec_since(t_start) >= batch_deadline) continue;
                std::vector<int> batch_nodes = {cands[s].target_node};
                std::vector<uint64_t> batch_vals = {cands[s].target_val};
                std::vector<int> batch_budgets = {cands[s].budget};
                used[s] = 1;
                int sum_b = cands[s].budget;

                std::vector<uint64_t> K_batch;
                int b_batch = 0;
                compute_surviving_pool(frg, batch_nodes, false, K_batch, b_batch);

                for (size_t j = s + 1; j < cands.size() && batch_nodes.size() < 4; ++j) {
                    if (used[j]) continue;
                    std::vector<int> try_nodes = batch_nodes;
                    try_nodes.push_back(cands[j].target_node);
                    std::vector<uint64_t> try_K;
                    int try_b = 0;
                    if (!compute_surviving_pool(frg, try_nodes, false, try_K, try_b)) continue;
                    if (try_b == sum_b + cands[j].budget) {
                        batch_nodes = std::move(try_nodes);
                        batch_vals.push_back(cands[j].target_val);
                        batch_budgets.push_back(cands[j].budget);
                        K_batch = std::move(try_K);
                        b_batch = try_b;
                        sum_b = try_b;
                        used[j] = 1;
                    }
                }
                if (batch_nodes.size() < 2) continue;

                // Build D2(K_batch) ONCE and query all targets in the batch!
                if (!build_s1_and_gpu_d2(K_batch)) continue;

                struct BatchWin {
                    int node;
                    RebuildCandidate rc;
                };
                std::vector<BatchWin> batch_wins;
                int total_saved = 0;
                for (size_t bi = 0; bi < batch_nodes.size(); ++bi) {
                    if (elapsed_sec_since(t_start) >= batch_deadline) break;
                    uint64_t X = batch_vals[bi];
                    int b = batch_budgets[bi];
                    int max_ops = std::min(b - 1, 8);  // direct GPU forms <=8 ops (enables 8-op d1*d2+-d3!)
                    if (max_ops < 3) continue;

                    RebuildCandidate c12;
                    if (cpu_find_1_2_op_sorted(X, K_batch, S1_buf, L, max_ops, c12)) {
                        total_saved += (b - c12.net_ops);
                        batch_wins.push_back(BatchWin{batch_nodes[bi], std::move(c12)});
                        continue;
                    }

                    bool want_rems = ((oracle.config().enable_rem_mitm || oracle.config().enable_quot_split) && b >= 7);
                    std::vector<DivisorPairQuery> div_q;
                    if (opts.enable_shifted_factor && max_ops >= 5 && oracle.config().enable_6d) {
                        auto tf0 = Clock::now();
                        div_q = nt::build_shifted_factor_queries(X, K_batch, &S1_buf, L, max_ops, 4.0, 65536);
                        rep.total_factor_ms += elapsed_ms_since(tf0);
                        rep.total_div_pairs_probed += div_q.size();
                    }
                    auto qst = oracle.query_target(X, max_ops, false, div_q, gpu_hits, want_rems);
                    accum_qst(qst);

                    std::vector<RebuildCandidate> cands_bi;
                    std::unordered_set<uint64_t> batch_seen;
                    for (const auto& vh : gpu_hits) {
                        RebuildCandidate rc;
                        if (!reconstruct_gpu_hit(vh, X, K_batch, S1_buf, L, rc)) {
                            ++rep.reconstruct_failures;
                            continue;
                        }
                        if (rc.net_ops < 16) ++rep.hits_by_ops[rc.net_ops];
                        if (rc.form < kMaxHitForms) ++rep.hits_by_form[rc.form];
                        if (rc.net_ops < b && batch_seen.insert(hash_sorted_vec(rc.new_vals)).second) {
                            cands_bi.push_back(std::move(rc));
                        }
                    }
                    if (cands_bi.empty() && want_rems) {
                        std::vector<RebuildCandidate> m_lat;
                        run_rem_mitm(X, b, /*strict_only=*/true, K_batch, cands_bi, m_lat, batch_seen);
                        if (cands_bi.empty()) {
                            run_quot_split_mitm(X, b, /*strict_only=*/true, K_batch, cands_bi, m_lat, batch_seen);
                        }
                    }
                    if (!cands_bi.empty()) {
                        std::sort(cands_bi.begin(), cands_bi.end(), [](const RebuildCandidate& a, const RebuildCandidate& b2) {
                            return a.net_ops < b2.net_ops;
                        });
                        // Pick the lowest-peak spliceable candidate for this target (0.1ms each!)
                        int best_idx = 0;
                        std::vector<uint64_t> K_one;
                        int b_one = 0;
                        if (cands_bi.size() > 1 && compute_surviving_pool(frg, {batch_nodes[bi]}, false, K_one, b_one)) {
                            int best_len = 999999, best_pk = 999;
                            int lim = std::min<int>(24, static_cast<int>(cands_bi.size()));
                            for (int ci = 0; ci < lim; ++ci) {
                                std::vector<uint64_t> nv = K_one;
                                nv.insert(nv.end(), cands_bi[ci].new_vals.begin(), cands_bi[ci].new_vals.end());
                                std::sort(nv.begin(), nv.end());
                                nv.erase(std::unique(nv.begin(), nv.end()), nv.end());
                                std::vector<santa2026::Instruction> sp;
                                int pk = 999;
                                if (try_splice_schedule(puzzle, curr_prog, nv, sp, pk)) {
                                    int sl = static_cast<int>(sp.size());
                                    if (sl < best_len || (sl == best_len && pk < best_pk)) {
                                        best_len = sl;
                                        best_pk = pk;
                                        best_idx = ci;
                                    }
                                }
                            }
                        }
                        total_saved += (b - cands_bi[best_idx].net_ops);
                        batch_wins.push_back(BatchWin{batch_nodes[bi], std::move(cands_bi[best_idx])});
                    }
                }

                if (!batch_wins.empty() && total_saved > 0) {
                    std::vector<int> won_nodes;
                    std::vector<uint64_t> splice_vals;
                    for (const auto& bw : batch_wins) {
                        won_nodes.push_back(bw.node);
                        splice_vals.insert(splice_vals.end(), bw.rc.new_vals.begin(), bw.rc.new_vals.end());
                    }
                    std::vector<uint64_t> K_won;
                    int b_won = 0;
                    bool committed = false;
                    if (compute_surviving_pool(frg, won_nodes, true, K_won, b_won)) {
                        std::vector<uint64_t> next_V = K_won;
                        next_V.insert(next_V.end(), splice_vals.begin(), splice_vals.end());
                        std::sort(next_V.begin(), next_V.end());
                        next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());
                        if (try_commit_V(next_V, /*is_strict=*/true, /*allow_thorough=*/false,
                                         std::min(9, static_cast<int>(batch_wins.back().rc.net_ops)),
                                         batch_wins.back().rc.form)) {
                            committed = true;
                        }
                    }
                    // If joint multi-target splice/schedule exceeded 48 regs, commit best single win!
                    if (!committed) {
                        for (const auto& bw : batch_wins) {
                            std::vector<uint64_t> K_one;
                            int b_one = 0;
                            if (!compute_surviving_pool(frg, {bw.node}, true, K_one, b_one)) continue;
                            std::vector<uint64_t> next_V = K_one;
                            next_V.insert(next_V.end(), bw.rc.new_vals.begin(), bw.rc.new_vals.end());
                            std::sort(next_V.begin(), next_V.end());
                            next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());
                            if (try_commit_V(next_V, /*is_strict=*/true, /*allow_thorough=*/false,
                                             std::min(9, static_cast<int>(bw.rc.net_ops)), bw.rc.form)) {
                                committed = true;
                                break;
                            }
                        }
                    }
                    if (committed) {
                        batch_progress = true;
                        break;  // recompute ValueGraph after shrinking!
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Phase B: Full-K Single-Target Destroy + 2-Target Cone + Lateral Walk
    // ------------------------------------------------------------------
    while (elapsed_sec_since(t_start) < opts.seconds_per_puzzle) {
        auto vg = reg_sched::build_value_graph(spec, curr_V, /*discover_all_recipes=*/true);
        FastReachGraph frg;
        frg.init(vg);

        // Fast enumeration of all single-target destroy choices (~0.05 ms total!)
        std::vector<DestroyChoice> singles;
        singles.reserve(vg.target_node_ids.size());
        std::vector<uint64_t> expensive_targets;
        std::vector<uint64_t> tmpK;
        for (int tid : vg.target_node_ids) {
            if (vg.is_start[tid]) continue;
            int b = 0;
            if (!compute_surviving_pool(frg, {tid}, /*greedy_shrink=*/false, tmpK, b)) continue;
            if (b <= 1) continue;
            if (b >= 3) expensive_targets.push_back(vg.values[tid]);
            singles.push_back(DestroyChoice{tid, vg.values[tid], b});
        }
        if (singles.empty()) break;

        std::sort(singles.begin(), singles.end(), [&](const DestroyChoice& a, const DestroyChoice& b) {
            if (a.budget != b.budget) return a.budget > b.budget;
            return sm64(a.target_val ^ rng) < sm64(b.target_val ^ rng);
        });

        bool made_strict_progress = false;
        struct PendingLateral {
            int score = -1;
            std::vector<uint64_t> next_V;
            int cost = 0;
            uint8_t form = 0;
        };
        PendingLateral best_lateral;
        std::unordered_set<uint64_t> curr_V_set(curr_V.begin(), curr_V.end());
        std::vector<int> reg_blocked_targets;

        // 2. Sweep unqueried single targets with budget >= 3
        for (const auto& dc : singles) {
            if (elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) break;
            if (dc.budget < 3) continue;

            // Compute exact greedy-shrunk surviving pool K ONLY for the target we're about to query!
            std::vector<uint64_t> K_sorted;
            int budget = 0;
            if (!compute_surviving_pool(frg, {dc.target_node}, /*greedy_shrink=*/true, K_sorted, budget)) {
                continue;
            }
            if (budget < 3 || static_cast<int>(K_sorted.size()) > kMaxK) continue;

            const uint64_t X = dc.target_val;
            const int max_ops = std::min(budget, 8);
            const uint64_t qkey = sm64(hash_sorted_vec(K_sorted) ^ sm64(X) ^ static_cast<uint64_t>(max_ops));
            if (queried_kx_keys.count(qkey)) continue;
            queried_kx_keys.insert(qkey);

            // Build FULL S1(K) on CPU first and check instant 1-op / 2-op before touching GPU!
            auto ts1 = Clock::now();
            build_s1_cpu(K_sorted, L, S1_buf, kMaxS1);
            rep.total_cpu_s1_ms += elapsed_ms_since(ts1);
            if (S1_buf.empty()) continue;

            RebuildCandidate c12;
            if (cpu_find_1_2_op_sorted(X, K_sorted, S1_buf, L, budget - 1, c12)) {
                std::vector<uint64_t> next_V = K_sorted;
                next_V.insert(next_V.end(), c12.new_vals.begin(), c12.new_vals.end());
                std::sort(next_V.begin(), next_V.end());
                next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());
                if (try_commit_V(next_V, /*is_strict=*/true, /*allow_thorough=*/true, c12.net_ops, 0)) {
                    made_strict_progress = true;
                    break;
                }
            }

            // Build D2(K) Bloom filter on GPU overlapped with CPU shifted Pollard-Rho!
            std::vector<DivisorPairQuery> div_queries;
            build_gpu_d2_and_factor(K_sorted, S1_buf, X, max_ops, div_queries, 45.0);

            bool want_rems = ((oracle.config().enable_rem_mitm || oracle.config().enable_quot_split) && budget >= 6);
            auto qst = oracle.query_target(
                X, max_ops, /*want_deep_even_if_hit=*/false, div_queries, gpu_hits, want_rems);
            accum_qst(qst);

            std::vector<RebuildCandidate> strict_cands;
            std::vector<RebuildCandidate> lateral_cands;
            std::unordered_set<uint64_t> seen_cand_hashes;

            for (const auto& vh : gpu_hits) {
                RebuildCandidate rc;
                if (!reconstruct_gpu_hit(vh, X, K_sorted, S1_buf, L, rc)) {
                    ++rep.reconstruct_failures;
                    continue;
                }
                if (rc.net_ops < 16) ++rep.hits_by_ops[rc.net_ops];
                if (rc.form < kMaxHitForms) ++rep.hits_by_form[rc.form];

                uint64_t ch = hash_sorted_vec(rc.new_vals);
                if (!seen_cand_hashes.insert(ch).second) continue;

                if (rc.net_ops < budget) {
                    strict_cands.push_back(std::move(rc));
                } else if (opts.enable_lateral_walk && rc.net_ops == budget) {
                    lateral_cands.push_back(std::move(rc));
                }
            }

            // Tier 7/8/9 Two-Stage Small-Remainder MITM + Ceiling-Safe Quotient-Split & Exact-Div 6A
            if (want_rems && strict_cands.empty()) {
                run_rem_mitm(X, budget, /*strict_only=*/false, K_sorted,
                             strict_cands, lateral_cands, seen_cand_hashes);
                if (strict_cands.empty()) {
                    run_quot_split_mitm(X, budget, /*strict_only=*/false, K_sorted,
                                        strict_cands, lateral_cands, seen_cand_hashes);
                }
            }
            if (opts.verbose) {
                std::cerr << "  [PhaseB] X=" << X << " budget=" << budget
                          << " |K|=" << K_sorted.size() << " |S1|=" << S1_buf.size()
                          << " div_q=" << div_queries.size()
                          << " gpu_hits=" << gpu_hits.size()
                          << " strict_cands=" << strict_cands.size()
                          << " lat_cands=" << lateral_cands.size() << "\n";
            }

            std::sort(strict_cands.begin(), strict_cands.end(),
                      [](const RebuildCandidate& a, const RebuildCandidate& b) {
                          return a.net_ops < b.net_ops;
                      });

            // Helper: try fast SSA-preserving splice + bounded Belady remat rescue across top candidates!
            auto try_fast_splice_batch = [&](
                const std::vector<RebuildCandidate>& cands,
                const std::vector<uint64_t>& full_K,
                bool from_windowed_k) -> bool {
                auto tsp0 = Clock::now();
                bool have_sp = false;
                std::vector<santa2026::Instruction> best_sp_prog;
                int best_sp_peak = 999;
                int best_sp_cost = 99;
                int best_sp_remat = 0;
                uint8_t best_sp_form = 0;
                int sp_lim = std::min<int>(64, static_cast<int>(cands.size()));
                int max_len = static_cast<int>(curr_prog.size()) - 1;
                // Pass 1: 0-remat exact SSA splice (0.1ms/cand)
                for (int ci = 0; ci < sp_lim; ++ci) {
                    const auto& rc = cands[ci];
                    std::vector<uint64_t> next_V = full_K;
                    next_V.insert(next_V.end(), rc.new_vals.begin(), rc.new_vals.end());
                    std::sort(next_V.begin(), next_V.end());
                    next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());
                    std::vector<santa2026::Instruction> sp_prog;
                    int sp_peak = 999;
                    int sp_rem = 0;
                    if (try_splice_schedule(puzzle, curr_prog, next_V, sp_prog, sp_peak,
                                            X, /*max_remat=*/0, max_len, &sp_rem) &&
                        sp_prog.size() < curr_prog.size()) {
                        if (!have_sp || sp_prog.size() < best_sp_prog.size() ||
                            (sp_prog.size() == best_sp_prog.size() && sp_peak < best_sp_peak)) {
                            have_sp = true;
                            best_sp_prog = std::move(sp_prog);
                            best_sp_peak = sp_peak;
                            best_sp_cost = rc.net_ops;
                            best_sp_form = rc.form;
                            best_sp_remat = sp_rem;
                        }
                    }
                }
                // Pass 2 (v6): Bounded Belady remat rescue on top high-saving candidates (saving >= 2)!
                if (!have_sp && opts.enable_remat_rescue) {
                    int rem_lim = std::min<int>(16, static_cast<int>(cands.size()));
                    for (int ci = 0; ci < rem_lim; ++ci) {
                        const auto& rc = cands[ci];
                        int saving = budget - static_cast<int>(rc.net_ops);
                        if (saving < 2) continue;
                        std::vector<uint64_t> next_V = full_K;
                        next_V.insert(next_V.end(), rc.new_vals.begin(), rc.new_vals.end());
                        std::sort(next_V.begin(), next_V.end());
                        next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());
                        std::vector<santa2026::Instruction> sp_prog;
                        int sp_peak = 999;
                        int sp_rem = 0;
                        int m_rem = std::min(4, saving - 1);
                        if (try_splice_schedule(puzzle, curr_prog, next_V, sp_prog, sp_peak,
                                                X, m_rem, max_len, &sp_rem) &&
                            sp_prog.size() < curr_prog.size()) {
                            if (!have_sp || sp_prog.size() < best_sp_prog.size() ||
                                (sp_prog.size() == best_sp_prog.size() && sp_peak < best_sp_peak)) {
                                have_sp = true;
                                best_sp_prog = std::move(sp_prog);
                                best_sp_peak = sp_peak;
                                best_sp_cost = rc.net_ops;
                                best_sp_form = rc.form;
                                best_sp_remat = std::max(1, sp_rem);
                            }
                        }
                    }
                }
                rep.total_sched_ms += elapsed_ms_since(tsp0);
                if (!have_sp) return false;

                curr_prog = std::move(best_sp_prog);
                curr_peak = best_sp_peak;
                curr_V = extract_value_set(puzzle, curr_prog);
                visited_V_hashes.insert(hash_sorted_vec(curr_V));
                ++rep.accepted_strict_moves;
                if (best_sp_remat > 0) ++rep.accepted_remat_rescues;
                if (from_windowed_k) ++rep.accepted_windowed_k_wins;
                if (best_sp_form == FORM_5_D2_D2_MUL || best_sp_form == FORM_6_GOAL_D2_MUL) {
                    ++rep.accepted_shifted_factor_wins;
                }
                if (best_sp_cost >= 0 && best_sp_cost < 16) ++rep.wins_by_ops[best_sp_cost];
                if (best_sp_form < kMaxHitForms) ++rep.wins_by_form[best_sp_form];
                int qd = run_cpu_quencher(
                    puzzle, spec, curr_V, curr_prog, curr_peak, rng, opts.max_sched_recomp,
                    rep.total_sched_ms, rep.total_quench_ms);
                rep.accepted_quench_drops += qd;
                visited_V_hashes.insert(hash_sorted_vec(curr_V));
                if (curr_prog.size() < best_prog.size() ||
                    (curr_prog.size() == best_prog.size() && curr_peak < best_peak)) {
                    if (curr_prog.size() < best_prog.size()) lateral_since_best = 0;
                    best_prog = curr_prog;
                    best_peak = curr_peak;
                    best_V = curr_V;
                }
                return true;
            };

            if (try_fast_splice_batch(strict_cands, K_sorted, /*from_windowed_k=*/false)) {
                made_strict_progress = true;
            }
            if (!made_strict_progress) {
                int tries = 0;
                for (const auto& rc : strict_cands) {
                    if (elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) break;
                    std::vector<uint64_t> next_V = K_sorted;
                    next_V.insert(next_V.end(), rc.new_vals.begin(), rc.new_vals.end());
                    std::sort(next_V.begin(), next_V.end());
                    next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());
                    bool allow_thorough = (tries < 2);
                    ++tries;
                    if (try_commit_V(next_V, /*is_strict=*/true, allow_thorough, rc.net_ops, rc.form, X, false)) {
                        made_strict_progress = true;
                        break;
                    }
                    if (tries >= 3) break;
                }
            }

            // v6 Inline Liveness-Windowed K Rescue (alternates with full-DAG K on peak>=47 targets!):
            // If full-K produced strict hits that ALL exceeded 48 regs (or on peak==48 targets with high budget),
            // immediately query K_tail and K_local(orig_step) whose values are ALREADY live / low-peak-extension!
            auto try_windowed_pool = [&](const std::vector<uint64_t>& K_win, uint64_t salt) -> bool {
                if (K_win.size() < 24 || elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) return false;
                uint64_t wkey = sm64(hash_sorted_vec(K_win) ^ sm64(X) ^ salt);
                if (!queried_kx_keys.insert(wkey).second) return false;

                std::vector<S1Entry> S1_win;
                auto ts1w = Clock::now();
                build_s1_cpu(K_win, L, S1_win, kMaxS1);
                rep.total_cpu_s1_ms += elapsed_ms_since(ts1w);
                if (S1_win.empty()) return false;

                RebuildCandidate w12;
                if (cpu_find_1_2_op_sorted(X, K_win, S1_win, L, budget - 1, w12)) {
                    std::vector<uint64_t> next_V = K_sorted;
                    next_V.insert(next_V.end(), w12.new_vals.begin(), w12.new_vals.end());
                    std::sort(next_V.begin(), next_V.end());
                    next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());
                    if (try_commit_V(next_V, /*is_strict=*/true, /*allow_thorough=*/true,
                                     w12.net_ops, 0, X, /*from_windowed_k=*/true)) {
                        return true;
                    }
                }

                std::vector<DivisorPairQuery> div_w;
                build_gpu_d2_and_factor(K_win, S1_win, X, max_ops, div_w, 18.0);
                bool want_rems_w = ((oracle.config().enable_rem_mitm || oracle.config().enable_quot_split) && budget >= 6);
                std::vector<VerifiedGpuHit> win_hits;
                auto qst_w = oracle.query_target(X, max_ops, false, div_w, win_hits, want_rems_w);
                accum_qst(qst_w);
                if (oracle.config().enable_d2_quot_nudge && budget >= 7 &&
                    elapsed_sec_since(t_start) < opts.seconds_per_puzzle) {
                    std::vector<VerifiedGpuHit> w_qn;
                    auto qst_qn = oracle.query_d2_quot_nudge(X, max_ops, /*allow_s1_rem=*/(budget >= 8), w_qn);
                    rep.total_qnudge_ms += qst_qn.total_query_ms;
                    rep.total_query_ms += qst_qn.total_query_ms;
                    rep.total_raw_bloom_hits += qst_qn.raw_bloom_hits;
                    rep.total_verified_hits += qst_qn.verified_hits;
                    for (auto& h : w_qn) win_hits.push_back(h);
                }

                std::vector<RebuildCandidate> win_strict;
                std::vector<RebuildCandidate> win_lat;
                std::unordered_set<uint64_t> seen_win;
                for (const auto& vh : win_hits) {
                    RebuildCandidate rc;
                    if (!reconstruct_gpu_hit(vh, X, K_win, S1_win, L, rc)) {
                        ++rep.reconstruct_failures;
                        continue;
                    }
                    if (rc.net_ops < 16) ++rep.hits_by_ops[rc.net_ops];
                    if (rc.form < kMaxHitForms) ++rep.hits_by_form[rc.form];
                    if (rc.net_ops < budget && seen_win.insert(hash_sorted_vec(rc.new_vals)).second) {
                        win_strict.push_back(std::move(rc));
                    }
                }
                if (want_rems_w && win_strict.empty() &&
                    elapsed_sec_since(t_start) < opts.seconds_per_puzzle) {
                    S1_buf.swap(S1_win);
                    run_rem_mitm(X, budget, /*strict_only=*/true, K_win, win_strict, win_lat, seen_win);
                    if (win_strict.empty() && elapsed_sec_since(t_start) < opts.seconds_per_puzzle) {
                        run_quot_split_mitm(X, budget, /*strict_only=*/true, K_win, win_strict, win_lat, seen_win);
                    }
                    S1_buf.swap(S1_win);
                }
                if (win_strict.empty()) return false;

                std::sort(win_strict.begin(), win_strict.end(),
                          [](const RebuildCandidate& a, const RebuildCandidate& b) {
                              return a.net_ops < b.net_ops;
                          });
                if (try_fast_splice_batch(win_strict, K_sorted, /*from_windowed_k=*/true)) {
                    return true;
                }
                int wtries = 0;
                for (const auto& rc : win_strict) {
                    if (wtries >= 2 || elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) break;
                    std::vector<uint64_t> next_V = K_sorted;
                    next_V.insert(next_V.end(), rc.new_vals.begin(), rc.new_vals.end());
                    std::sort(next_V.begin(), next_V.end());
                    next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());
                    if (try_commit_V(next_V, /*is_strict=*/true, /*allow_thorough=*/(wtries == 0),
                                     rc.net_ops, rc.form, X, /*from_windowed_k=*/true)) {
                        return true;
                    }
                    ++wtries;
                }
                return false;
            };

            if (!made_strict_progress && opts.enable_windowed_k && curr_peak >= puzzle.registers - 1 &&
                K_sorted.size() >= 64) {
                if (!strict_cands.empty()) {
                    // Full-K found strict wins but ALL failed 48-reg scheduling -> immediately try K_tail & K_local!
                    LivenessPools lpools;
                    if (build_liveness_window_pools(puzzle, curr_prog, K_sorted, X, lpools)) {
                        if (opts.verbose) {
                            std::cerr << "  [WindowK] X=" << X << " orig=" << lpools.orig_step
                                      << " bot=" << lpools.last_bottleneck_step
                                      << " |K_tail|=" << lpools.K_tail.size()
                                      << " |K_local|=" << lpools.K_local.size() << "\n";
                        }
                        if (!lpools.K_tail.empty() && try_windowed_pool(lpools.K_tail, 0xA5A5A5A5ULL)) {
                            made_strict_progress = true;
                        } else if (!lpools.K_local.empty() && try_windowed_pool(lpools.K_local, 0x5A5A5A5AULL)) {
                            made_strict_progress = true;
                        }
                    }
                    if (!made_strict_progress) {
                        reg_blocked_targets.push_back(dc.target_node);
                    }
                } else {
                    reg_blocked_targets.push_back(dc.target_node);
                }
            }
            if (made_strict_progress) break;

            if (opts.enable_lateral_walk && !lateral_cands.empty()) {
                for (const auto& rc : lateral_cands) {
                    std::vector<uint64_t> next_V = K_sorted;
                    next_V.insert(next_V.end(), rc.new_vals.begin(), rc.new_vals.end());
                    std::sort(next_V.begin(), next_V.end());
                    next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());
                    if (visited_V_hashes.count(hash_sorted_vec(next_V))) continue;

                    int sc = score_lateral_candidate(rc, K_sorted, expensive_targets, curr_V_set, L);
                    if (sc >= 200) {
                        if (try_commit_V(next_V, /*is_strict=*/false, /*allow_thorough=*/false, rc.net_ops, rc.form, X, false)) {
                            made_strict_progress = true;
                            break;
                        }
                    } else if (sc > best_lateral.score) {
                        best_lateral.score = sc;
                        best_lateral.next_V = std::move(next_V);
                        best_lateral.cost = rc.net_ops;
                        best_lateral.form = rc.form;
                    }
                }
                if (made_strict_progress) break;
            }
        }

        // 2B. Post-sweep Liveness-Windowed K Pass (K_tail + K_local) on any remaining peak>=47 targets
        if (!made_strict_progress && opts.enable_windowed_k && !reg_blocked_targets.empty() &&
            curr_peak >= puzzle.registers - 1 && elapsed_sec_since(t_start) < opts.seconds_per_puzzle) {
            int win_tried = 0;
            for (int tnode : reg_blocked_targets) {
                if (win_tried >= 8 || elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) break;
                std::vector<uint64_t> K_sorted;
                int budget = 0;
                if (!compute_surviving_pool(frg, {tnode}, /*greedy_shrink=*/true, K_sorted, budget)) continue;
                if (budget < 4 || K_sorted.size() < 64) continue;
                const uint64_t X = vg.values[tnode];
                const int max_ops = std::min(budget, 8);
                LivenessPools lpools;
                if (!build_liveness_window_pools(puzzle, curr_prog, K_sorted, X, lpools)) continue;

                const std::vector<uint64_t>* pools[2] = {&lpools.K_tail, &lpools.K_local};
                const uint64_t salts[2] = {0xA5A5A5A5ULL, 0x5A5A5A5AULL};
                for (int pi = 0; pi < 2 && !made_strict_progress; ++pi) {
                    const auto& K_win = *pools[pi];
                    if (K_win.size() < 24 || elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) continue;
                    uint64_t skey = sm64(hash_sorted_vec(K_win) ^ sm64(X) ^ salts[pi]);
                    if (!queried_kx_keys.insert(skey).second) continue;
                    ++win_tried;

                    std::vector<S1Entry> S1_win;
                    auto ts1s = Clock::now();
                    build_s1_cpu(K_win, L, S1_win, kMaxS1);
                    rep.total_cpu_s1_ms += elapsed_ms_since(ts1s);
                    if (S1_win.empty()) continue;

                    std::vector<DivisorPairQuery> div_q_s;
                    build_gpu_d2_and_factor(K_win, S1_win, X, max_ops, div_q_s, 18.0);
                    bool want_rems_s = ((oracle.config().enable_rem_mitm || oracle.config().enable_quot_split) && budget >= 6);
                    std::vector<VerifiedGpuHit> safe_hits;
                    auto qst_s = oracle.query_target(X, max_ops, false, div_q_s, safe_hits, want_rems_s);
                    accum_qst(qst_s);
                    if (oracle.config().enable_d2_quot_nudge && budget >= 7 &&
                        elapsed_sec_since(t_start) < opts.seconds_per_puzzle) {
                        std::vector<VerifiedGpuHit> s_qn;
                        auto qst_qn = oracle.query_d2_quot_nudge(X, max_ops, /*allow_s1_rem=*/(budget >= 8), s_qn);
                        rep.total_qnudge_ms += qst_qn.total_query_ms;
                        rep.total_query_ms += qst_qn.total_query_ms;
                        rep.total_raw_bloom_hits += qst_qn.raw_bloom_hits;
                        rep.total_verified_hits += qst_qn.verified_hits;
                        for (auto& h : s_qn) safe_hits.push_back(h);
                    }

                    std::vector<RebuildCandidate> safe_strict;
                    std::vector<RebuildCandidate> safe_lat;
                    std::unordered_set<uint64_t> seen_safe;
                    for (const auto& vh : safe_hits) {
                        RebuildCandidate rc;
                        if (!reconstruct_gpu_hit(vh, X, K_win, S1_win, L, rc)) {
                            ++rep.reconstruct_failures;
                            continue;
                        }
                        if (rc.net_ops < 16) ++rep.hits_by_ops[rc.net_ops];
                        if (rc.form < kMaxHitForms) ++rep.hits_by_form[rc.form];
                        if (rc.net_ops < budget && seen_safe.insert(hash_sorted_vec(rc.new_vals)).second) {
                            safe_strict.push_back(std::move(rc));
                        }
                    }
                    if (want_rems_s && safe_strict.empty() &&
                        elapsed_sec_since(t_start) < opts.seconds_per_puzzle) {
                        S1_buf.swap(S1_win);
                        run_rem_mitm(X, budget, /*strict_only=*/true, K_win, safe_strict, safe_lat, seen_safe);
                        if (safe_strict.empty() && elapsed_sec_since(t_start) < opts.seconds_per_puzzle) {
                            run_quot_split_mitm(X, budget, /*strict_only=*/true, K_win, safe_strict, safe_lat, seen_safe);
                        }
                        S1_buf.swap(S1_win);
                    }
                    if (!safe_strict.empty()) {
                        std::sort(safe_strict.begin(), safe_strict.end(),
                                  [](const RebuildCandidate& a, const RebuildCandidate& b) {
                                      return a.net_ops < b.net_ops;
                                  });
                        int stries = 0;
                        for (const auto& rc : safe_strict) {
                            if (stries >= 4 || elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) break;
                            std::vector<uint64_t> next_V = K_sorted;
                            next_V.insert(next_V.end(), rc.new_vals.begin(), rc.new_vals.end());
                            std::sort(next_V.begin(), next_V.end());
                            next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());
                            if (try_commit_V(next_V, /*is_strict=*/true, /*allow_thorough=*/(stries == 0),
                                             rc.net_ops, rc.form, X, /*from_windowed_k=*/true)) {
                                made_strict_progress = true;
                                break;
                            }
                            ++stries;
                        }
                    }
                }
                if (made_strict_progress) break;
            }
        }

        if (made_strict_progress) continue;
        if (elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) break;

        // Helper: Run GPU 2-Target Joint Hub Oracle (Dirichlet + Shared-D2, Mode 1 & Mode 2)
        // on an ALREADY-BUILT D2(K_pair) Bloom filter!
        std::vector<JointPairHit> joint_hits;
        std::vector<VerifiedGpuHit> w_sub_hits;
        auto try_joint_pair_on_built_d2 = [&](
            uint64_t X1,
            uint64_t X2,
            const std::vector<uint64_t>& K_pair,
            int b_pair,
            bool scan_d2_hubs,
            bool is_cone) -> bool {
            if (!oracle.config().enable_joint_hub || b_pair < 5) return false;
            auto tj0 = Clock::now();
            auto jst = oracle.query_joint_pair_hubs(X1, X2, scan_d2_hubs, joint_hits);
            rep.total_raw_bloom_hits += jst.raw_bloom_hits;
            rep.total_verified_hits += jst.verified_hits;

            std::vector<std::vector<uint64_t>> strict_nvs;
            std::unordered_set<uint64_t> seen_j;

            auto wit_ops = [](const D2Witness& w) -> int {
                if (w.tier == 254 || w.tier == 0) return 0;
                if (w.tier == 1) return 1;
                if (w.tier == 2) return 2;
                return 9;
            };

            std::vector<size_t> mode2_idx;
            for (size_t hi = 0; hi < joint_hits.size(); ++hi) {
                const auto& jh = joint_hits[hi];
                if (jh.mode == 1) {
                    std::vector<uint64_t> nv;
                    if (!reconstruct_joint_pair_hit(jh, X1, X2, K_pair, S1_buf, {}, L, nv)) {
                        ++rep.reconstruct_failures;
                        continue;
                    }
                    std::sort(nv.begin(), nv.end());
                    nv.erase(std::unique(nv.begin(), nv.end()), nv.end());
                    int cost = static_cast<int>(nv.size());
                    if (cost < 16) ++rep.hits_by_ops[cost];
                    ++rep.hits_by_form[FORM_JOINT_HUB];
                    if (cost < b_pair && seen_j.insert(hash_sorted_vec(nv)).second) {
                        strict_nvs.push_back(std::move(nv));
                    }
                } else if (jh.mode == 2) {
                    mode2_idx.push_back(hi);
                }
            }

            // Mode 2: r1, r2 verified in K/S1/D2; solve smaller shared hub w in 1..5 ops!
            if (strict_nvs.empty() && !mode2_idx.empty()) {
                auto m2_score = [&](size_t idx) -> double {
                    const auto& h = joint_hits[idx];
                    double bw = (h.w_val > 1ULL) ? std::log2(static_cast<double>(h.w_val)) : 0.0;
                    int br = (h.m1_tier == 2 ? 1 : 0) + (h.m1_tier >= 1 ? 1 : 0) +
                             (h.m2_tier == 2 ? 1 : 0) + (h.m2_tier >= 1 ? 1 : 0) +
                             wit_ops(h.r1_wit) + wit_ops(h.r2_wit) +
                             (h.r1_wit.tier != 254 ? 1 : 0) + (h.r2_wit.tier != 254 ? 1 : 0);
                    return bw + 4.0 * static_cast<double>(br);
                };
                std::sort(mode2_idx.begin(), mode2_idx.end(), [&](size_t a, size_t b) {
                    return m2_score(a) < m2_score(b);
                });

                std::unordered_set<uint64_t> tried_w;
                int m2_tried = 0;
                for (size_t idx : mode2_idx) {
                    if (m2_tried >= 8 || elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) break;
                    const auto& jh = joint_hits[idx];
                    if (!tried_w.insert(jh.w_val).second) continue;

                    int br_est = (jh.m1_tier == 2 ? 1 : 0) + (jh.m1_tier >= 1 ? 1 : 0) +
                                 (jh.m2_tier == 2 ? 1 : 0) + (jh.m2_tier >= 1 ? 1 : 0) +
                                 wit_ops(jh.r1_wit) + wit_ops(jh.r2_wit) +
                                 (jh.r1_wit.tier != 254 ? 1 : 0) + (jh.r2_wit.tier != 254 ? 1 : 0);
                    int w_budget = std::min(b_pair - br_est + 1, 5);
                    if (w_budget < 1) continue;
                    ++m2_tried;

                    auto try_w_vals = [&](const std::vector<uint64_t>& wv) {
                        std::vector<uint64_t> nv;
                        if (!reconstruct_joint_pair_hit(jh, X1, X2, K_pair, S1_buf, wv, L, nv)) {
                            ++rep.reconstruct_failures;
                            return;
                        }
                        std::sort(nv.begin(), nv.end());
                        nv.erase(std::unique(nv.begin(), nv.end()), nv.end());
                        int cost = static_cast<int>(nv.size());
                        if (cost < 16) ++rep.hits_by_ops[cost];
                        ++rep.hits_by_form[FORM_JOINT_HUB];
                        if (cost < b_pair && seen_j.insert(hash_sorted_vec(nv)).second) {
                            strict_nvs.push_back(std::move(nv));
                        }
                    };

                    RebuildCandidate w12;
                    if (cpu_find_1_2_op_sorted(jh.w_val, K_pair, S1_buf, L, w_budget, w12)) {
                        try_w_vals(w12.new_vals);
                        if (!strict_nvs.empty()) break;
                        continue;
                    }
                    if (w_budget < 3) continue;

                    int run_w = (w_budget >= 5 && jh.w_val <= (1ULL << 42)) ? 5 : std::min(w_budget, 4);
                    auto wq = oracle.query_target(jh.w_val, run_w, false, {}, w_sub_hits, false);
                    rep.total_raw_bloom_hits += wq.raw_bloom_hits;
                    rep.total_verified_hits += wq.verified_hits;
                    for (const auto& wh : w_sub_hits) {
                        RebuildCandidate rc_w;
                        if (!reconstruct_gpu_hit(wh, jh.w_val, K_pair, S1_buf, L, rc_w)) {
                            ++rep.reconstruct_failures;
                            continue;
                        }
                        try_w_vals(rc_w.new_vals);
                        if (strict_nvs.size() >= 6) break;
                    }
                    if (!strict_nvs.empty()) break;
                }
            }

            rep.total_joint_ms += elapsed_ms_since(tj0);
            if (strict_nvs.empty()) return false;

            std::sort(strict_nvs.begin(), strict_nvs.end(), [](const auto& a, const auto& b) {
                return a.size() < b.size();
            });
            int lim = std::min<int>(8, static_cast<int>(strict_nvs.size()));
            for (int ci = 0; ci < lim; ++ci) {
                if (elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) break;
                std::vector<uint64_t> next_V = K_pair;
                next_V.insert(next_V.end(), strict_nvs[ci].begin(), strict_nvs[ci].end());
                std::sort(next_V.begin(), next_V.end());
                next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());
                int cost = std::min<int>(15, static_cast<int>(strict_nvs[ci].size()));
                bool thorough = (curr_peak >= 48) ? (ci == 0) : (ci < 2);
                if (try_commit_V(next_V, /*is_strict=*/true, thorough, cost, FORM_JOINT_HUB)) {
                    ++rep.accepted_joint_moves;
                    if (is_cone) ++rep.accepted_cone_moves;
                    return true;
                }
            }
            return false;
        };

        // 3A. Shared-Helper Cone Destroy (strip shared intermediate + its 2- or 3-target consumers
        //     and jointly rebuild via GPU D2 Joint Hubs + bidirectional sequential rebuild!)
        if ((opts.enable_cone_destroy || opts.enable_shared_helper_cone) && singles.size() >= 2) {
            bool cone_win = false;

            // Map each single target node to its single-target budget for fast lookup
            std::unordered_map<int, int> single_b_map;
            single_b_map.reserve(singles.size() * 2 + 8);
            for (const auto& dc : singles) single_b_map[dc.target_node] = dc.budget;

            struct ConeTask {
                std::vector<int> tnodes;
                int bonus = 0;
                int b_cone = 0;
            };
            std::vector<ConeTask> cone_tasks;
            std::unordered_set<uint64_t> seen_cones;

            // Fast O(N * E_active) shared-helper discovery: drop each intermediate h and see which targets break!
            if (opts.enable_shared_helper_cone) {
                const int N = frg.N;
                std::vector<uint8_t> ex(N, 0);
                std::vector<int> pa, pb;
                std::vector<uint8_t> rch;
                for (int h = 0; h < N; ++h) {
                    if (vg.is_start[h] || vg.is_target[h]) continue;
                    ex[h] = 1;
                    frg.check_reachable(ex, {}, pa, pb, rch);
                    ex[h] = 0;
                    std::vector<int> broken;
                    for (int tid : vg.target_node_ids) {
                        if (!vg.is_start[tid] && !rch[tid]) broken.push_back(tid);
                    }
                    if (broken.size() == 2 || broken.size() == 3) {
                        std::sort(broken.begin(), broken.end());
                        uint64_t bk = 0x517cc1b727220a95ULL;
                        for (int t : broken) bk = sm64(bk ^ static_cast<uint64_t>(t + 1));
                        if (!seen_cones.insert(bk).second) continue;

                        std::vector<uint64_t> tmp_Kc;
                        int b_c = 0;
                        if (!compute_surviving_pool(frg, broken, false, tmp_Kc, b_c)) continue;
                        int sum_ind = 0;
                        for (int t : broken) {
                            auto it = single_b_map.find(t);
                            sum_ind += (it != single_b_map.end()) ? it->second : 1;
                        }
                        if (b_c > sum_ind && static_cast<int>(tmp_Kc.size()) <= kMaxK) {
                            cone_tasks.push_back(ConeTask{std::move(broken), b_c - sum_ind, b_c});
                        }
                    }
                }
            }

            // Also include any 2-target pair with shared intermediates (b_pair > b1 + b2)
            for (size_t i = 0; i < singles.size() && cone_tasks.size() < 48; ++i) {
                for (size_t j = i + 1; j < singles.size() && cone_tasks.size() < 48; ++j) {
                    int t1 = singles[i].target_node;
                    int t2 = singles[j].target_node;
                    std::vector<int> pair = {std::min(t1, t2), std::max(t1, t2)};
                    uint64_t bk = sm64(sm64(0x517cc1b727220a95ULL ^ static_cast<uint64_t>(pair[0] + 1)) ^ static_cast<uint64_t>(pair[1] + 1));
                    if (seen_cones.count(bk)) continue;
                    std::vector<uint64_t> tmp_Kc;
                    int b_c = 0;
                    if (!compute_surviving_pool(frg, pair, false, tmp_Kc, b_c)) continue;
                    int sum_ind = singles[i].budget + singles[j].budget;
                    if (b_c > sum_ind && static_cast<int>(tmp_Kc.size()) <= kMaxK) {
                        seen_cones.insert(bk);
                        cone_tasks.push_back(ConeTask{std::move(pair), b_c - sum_ind, b_c});
                    }
                }
            }

            std::sort(cone_tasks.begin(), cone_tasks.end(), [](const ConeTask& a, const ConeTask& b) {
                if (a.tnodes.size() != b.tnodes.size()) return a.tnodes.size() < b.tnodes.size();  // 2-target cones first
                if (a.bonus != b.bonus) return a.bonus > b.bonus;
                return a.b_cone > b.b_cone;
            });

            int cones_tried = 0;
            for (const auto& ct : cone_tasks) {
                if (cones_tried >= 6 || elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) break;
                std::vector<uint64_t> K_cone;
                int b_cone = 0;
                if (!compute_surviving_pool(frg, ct.tnodes, /*greedy_shrink=*/true, K_cone, b_cone)) continue;
                if (static_cast<int>(K_cone.size()) > kMaxK) continue;

                uint64_t ckey = hash_sorted_vec(K_cone);
                for (int tn : ct.tnodes) ckey = sm64(ckey ^ sm64(vg.values[tn]));
                if (!queried_kx_keys.insert(ckey).second) continue;
                ++cones_tried;

                if (!build_s1_and_gpu_d2(K_cone)) continue;

                if (ct.tnodes.size() == 2) {
                    uint64_t X1 = vg.values[ct.tnodes[0]];
                    uint64_t X2 = vg.values[ct.tnodes[1]];

                    // 1) Joint 2-target GPU hub rebuild FIRST!
                    if (try_joint_pair_on_built_d2(X1, X2, K_cone, b_cone, /*scan_d2_hubs=*/true, /*is_cone=*/true)) {
                        cone_win = true;
                        break;
                    }

                    // 2) Bidirectional sequential cone rebuild (X1->X2 and X2->X1)
                    auto try_seq_dir = [&](uint64_t A, uint64_t B, bool already_built) -> bool {
                        if (!already_built && !build_s1_and_gpu_d2(K_cone)) return false;
                        int max_op1 = std::min(b_cone - 1, 7);
                        std::vector<RebuildCandidate> c1_list;
                        RebuildCandidate c1_12;
                        if (cpu_find_1_2_op_sorted(A, K_cone, S1_buf, L, max_op1, c1_12)) {
                            c1_list.push_back(std::move(c1_12));
                        }
                        if (max_op1 >= 3) {
                            auto div1 = (max_op1 >= 5 && oracle.config().enable_6d)
                                            ? nt::build_divisor_queries(A, K_cone, L, max_op1)
                                            : std::vector<DivisorPairQuery>{};
                            auto qst1 = oracle.query_target(A, max_op1, false, div1, gpu_hits, false);
                            accum_qst(qst1);
                            std::unordered_set<uint64_t> sc1;
                            for (const auto& vh : gpu_hits) {
                                RebuildCandidate rc;
                                if (!reconstruct_gpu_hit(vh, A, K_cone, S1_buf, L, rc)) {
                                    ++rep.reconstruct_failures;
                                    continue;
                                }
                                if (rc.net_ops < b_cone && sc1.insert(hash_sorted_vec(rc.new_vals)).second) {
                                    c1_list.push_back(std::move(rc));
                                }
                            }
                        }
                        if (c1_list.empty()) return false;
                        std::sort(c1_list.begin(), c1_list.end(), [](const RebuildCandidate& x, const RebuildCandidate& y) {
                            return x.net_ops < y.net_ops;
                        });
                        int try_k = std::min<int>(2, static_cast<int>(c1_list.size()));
                        for (int ci = 0; ci < try_k; ++ci) {
                            if (elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) break;
                            const auto& c1 = c1_list[ci];
                            int rem_b = b_cone - c1.net_ops;
                            if (rem_b < 1) continue;
                            std::vector<uint64_t> K2 = K_cone;
                            K2.insert(K2.end(), c1.new_vals.begin(), c1.new_vals.end());
                            std::sort(K2.begin(), K2.end());
                            K2.erase(std::unique(K2.begin(), K2.end()), K2.end());
                            if (!build_s1_and_gpu_d2(K2)) continue;

                            RebuildCandidate c2_12;
                            if (cpu_find_1_2_op_sorted(B, K2, S1_buf, L, rem_b - 1, c2_12)) {
                                std::vector<uint64_t> next_V = K2;
                                next_V.insert(next_V.end(), c2_12.new_vals.begin(), c2_12.new_vals.end());
                                std::sort(next_V.begin(), next_V.end());
                                next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());
                                if (try_commit_V(next_V, /*is_strict=*/true, /*allow_thorough=*/true,
                                                 std::min<int>(15, c1.net_ops + c2_12.net_ops), FORM_JOINT_HUB)) {
                                    ++rep.accepted_cone_moves;
                                    return true;
                                }
                            }
                            int max_op2 = std::min(rem_b - 1, 7);
                            if (max_op2 < 3) continue;
                            auto div2 = (max_op2 >= 5 && oracle.config().enable_6d)
                                            ? nt::build_divisor_queries(B, K2, L, max_op2)
                                            : std::vector<DivisorPairQuery>{};
                            auto qst2 = oracle.query_target(B, max_op2, false, div2, gpu_hits, false);
                            accum_qst(qst2);
                            for (const auto& vh : gpu_hits) {
                                RebuildCandidate rc2;
                                if (!reconstruct_gpu_hit(vh, B, K2, S1_buf, L, rc2)) {
                                    ++rep.reconstruct_failures;
                                    continue;
                                }
                                if (c1.net_ops + rc2.net_ops < b_cone) {
                                    std::vector<uint64_t> next_V = K2;
                                    next_V.insert(next_V.end(), rc2.new_vals.begin(), rc2.new_vals.end());
                                    std::sort(next_V.begin(), next_V.end());
                                    next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());
                                    if (try_commit_V(next_V, /*is_strict=*/true, /*allow_thorough=*/true,
                                                     std::min<int>(15, rc2.net_ops), rc2.form)) {
                                        ++rep.accepted_cone_moves;
                                        return true;
                                    }
                                }
                            }
                        }
                        return false;
                    };

                    if (try_seq_dir(X1, X2, true) || try_seq_dir(X2, X1, false)) {
                        cone_win = true;
                        break;
                    }
                } else if (ct.tnodes.size() == 3) {
                    // 3-target shared-helper cone: rebuild targets greedily (largest first) on K_cone
                    std::vector<uint64_t> tvals = {
                        vg.values[ct.tnodes[0]], vg.values[ct.tnodes[1]], vg.values[ct.tnodes[2]]
                    };
                    std::sort(tvals.begin(), tvals.end(), std::greater<uint64_t>());
                    std::vector<uint64_t> K_cur = K_cone;
                    int rem_b = b_cone;
                    bool all_ok = true;
                    for (int ti = 0; ti < 3; ++ti) {
                        if (ti > 0 && !build_s1_and_gpu_d2(K_cur)) { all_ok = false; break; }
                        int allow = (ti == 2) ? (rem_b - 1) : std::min(rem_b - 2, 7);
                        if (allow < 1) { all_ok = false; break; }
                        RebuildCandidate best_ti;
                        bool got_ti = cpu_find_1_2_op_sorted(tvals[ti], K_cur, S1_buf, L, allow, best_ti);
                        if (!got_ti && allow >= 3) {
                            auto qst = oracle.query_target(tvals[ti], std::min(allow, 7), false, {}, gpu_hits, false);
                            accum_qst(qst);
                            for (const auto& vh : gpu_hits) {
                                RebuildCandidate rc;
                                if (!reconstruct_gpu_hit(vh, tvals[ti], K_cur, S1_buf, L, rc)) continue;
                                if (rc.net_ops <= allow && (!got_ti || rc.net_ops < best_ti.net_ops)) {
                                    best_ti = std::move(rc);
                                    got_ti = true;
                                }
                            }
                        }
                        if (!got_ti) { all_ok = false; break; }
                        rem_b -= best_ti.net_ops;
                        K_cur.insert(K_cur.end(), best_ti.new_vals.begin(), best_ti.new_vals.end());
                        std::sort(K_cur.begin(), K_cur.end());
                        K_cur.erase(std::unique(K_cur.begin(), K_cur.end()), K_cur.end());
                    }
                    if (all_ok && rem_b > 0) {
                        if (try_commit_V(K_cur, /*is_strict=*/true, /*allow_thorough=*/true,
                                         std::min<int>(15, b_cone - rem_b), FORM_JOINT_HUB)) {
                            ++rep.accepted_cone_moves;
                            cone_win = true;
                            break;
                        }
                    }
                }
            }
            if (cone_win) continue;
        }

        // 3B. Independent / Mixed 2-Target Joint GPU D2 Hub Discovery (even when b_pair == b1 + b2!)
        if (oracle.config().enable_joint_hub && singles.size() >= 2) {
            bool joint_win = false;
            struct PairRank {
                size_t i;
                size_t j;
                double score;
            };
            std::vector<PairRank> pairs;
            const size_t lim_s = std::min<size_t>(singles.size(), 16);
            for (size_t i = 0; i < lim_s; ++i) {
                if (singles[i].budget < 5) continue;
                double bi = std::log2(static_cast<double>(std::max<uint64_t>(2ULL, singles[i].target_val)));
                for (size_t j = i + 1; j < lim_s; ++j) {
                    if (singles[j].budget < 5) continue;
                    double bj = std::log2(static_cast<double>(std::max<uint64_t>(2ULL, singles[j].target_val)));
                    double bit_gap = std::abs(bi - bj);
                    double sc = static_cast<double>(singles[i].budget + singles[j].budget) * 2.0 - bit_gap * 0.35;
                    pairs.push_back(PairRank{i, j, sc});
                }
            }
            std::sort(pairs.begin(), pairs.end(), [](const PairRank& a, const PairRank& b) {
                return a.score > b.score;
            });

            int pairs_tried = 0;
            for (const auto& pr : pairs) {
                if (pairs_tried >= 6 || elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) break;
                int t1 = singles[pr.i].target_node;
                int t2 = singles[pr.j].target_node;
                uint64_t X1 = singles[pr.i].target_val;
                uint64_t X2 = singles[pr.j].target_val;

                std::vector<uint64_t> K_pair;
                int b_pair = 0;
                if (!compute_surviving_pool(frg, {t1, t2}, /*greedy_shrink=*/true, K_pair, b_pair)) continue;
                if (b_pair < 10 || static_cast<int>(K_pair.size()) > kMaxK) continue;

                uint64_t jkey = sm64(hash_sorted_vec(K_pair) ^ sm64(X1) ^ sm64(X2) ^ 0x99999999ULL);
                if (!queried_kx_keys.insert(jkey).second) continue;
                ++pairs_tried;

                if (!build_s1_and_gpu_d2(K_pair)) continue;
                if (try_joint_pair_on_built_d2(X1, X2, K_pair, b_pair, /*scan_d2_hubs=*/true, /*is_cone=*/false)) {
                    joint_win = true;
                    break;
                }
            }
            if (joint_win) continue;
        }

        // 4. Take best equal-cost lateral move
        if (opts.enable_lateral_walk && best_lateral.score >= 0) {
            if (try_commit_V(best_lateral.next_V, /*is_strict=*/false, /*allow_thorough=*/false,
                             best_lateral.cost, best_lateral.form)) {
                ++lateral_since_best;
                if (lateral_since_best >= opts.max_lateral_without_best) {
                    curr_V = best_V;
                    curr_prog = best_prog;
                    curr_peak = best_peak;
                    lateral_since_best = 0;
                    rng = sm64(rng ^ 0x123456789abcdef0ULL);
                }
                continue;
            }
        }

        // 5. Deep lateral perturbation when basin is locally exhausted (supports up to 12-op 60b targets!)
        if (opts.enable_lateral_walk) {
            bool found_deep_lat = false;
            for (const auto& dc : singles) {
                if (elapsed_sec_since(t_start) >= opts.seconds_per_puzzle) break;
                if (dc.budget < 4 || dc.budget > 12) continue;

                std::vector<uint64_t> K_sorted;
                int budget = 0;
                if (!compute_surviving_pool(frg, {dc.target_node}, true, K_sorted, budget)) continue;
                if (budget < 4 || budget > 12 || static_cast<int>(K_sorted.size()) > kMaxK) continue;

                uint64_t dkey = sm64(hash_sorted_vec(K_sorted) ^ sm64(dc.target_val) ^ 0x77777777ULL);
                if (!queried_kx_keys.insert(dkey).second) continue;

                if (!build_s1_and_gpu_d2(K_sorted)) continue;

                const int q_max = std::min(budget, 8);
                auto div_q = oracle.config().enable_6d
                                 ? nt::build_divisor_queries(dc.target_val, K_sorted, L, q_max)
                                 : std::vector<DivisorPairQuery>{};
                bool want_rems = (budget >= 7);
                auto qst = oracle.query_target(
                    dc.target_val, q_max, /*want_deep_even_if_hit=*/true, div_q, gpu_hits, want_rems);
                accum_qst(qst);

                std::vector<RebuildCandidate> d_strict;
                std::vector<RebuildCandidate> d_lat;
                std::unordered_set<uint64_t> d_seen;
                for (const auto& vh : gpu_hits) {
                    RebuildCandidate rc;
                    if (!reconstruct_gpu_hit(vh, dc.target_val, K_sorted, S1_buf, L, rc)) {
                        ++rep.reconstruct_failures;
                        continue;
                    }
                    if (!d_seen.insert(hash_sorted_vec(rc.new_vals)).second) continue;
                    if (rc.net_ops < budget) d_strict.push_back(std::move(rc));
                    else if (rc.net_ops == budget) d_lat.push_back(std::move(rc));
                }
                if (want_rems && d_strict.empty() && d_lat.empty()) {
                    run_rem_mitm(dc.target_val, budget, /*strict_only=*/false, K_sorted, d_strict, d_lat, d_seen);
                    if (d_strict.empty() && d_lat.empty()) {
                        run_quot_split_mitm(dc.target_val, budget, /*strict_only=*/false, K_sorted, d_strict, d_lat, d_seen);
                    }
                }

                for (const auto& rc : d_strict) {
                    std::vector<uint64_t> next_V = K_sorted;
                    next_V.insert(next_V.end(), rc.new_vals.begin(), rc.new_vals.end());
                    std::sort(next_V.begin(), next_V.end());
                    next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());
                    if (try_commit_V(next_V, /*is_strict=*/true, /*allow_thorough=*/true, rc.net_ops, rc.form)) {
                        found_deep_lat = true;
                        break;
                    }
                }
                if (found_deep_lat) break;

                PendingLateral pick;
                for (const auto& rc : d_lat) {
                    std::vector<uint64_t> next_V = K_sorted;
                    next_V.insert(next_V.end(), rc.new_vals.begin(), rc.new_vals.end());
                    std::sort(next_V.begin(), next_V.end());
                    next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());
                    if (visited_V_hashes.count(hash_sorted_vec(next_V))) continue;
                    int sc = score_lateral_candidate(rc, K_sorted, expensive_targets, curr_V_set, L);
                    if (sc > pick.score) {
                        pick.score = sc;
                        pick.next_V = std::move(next_V);
                        pick.cost = rc.net_ops;
                        pick.form = rc.form;
                    }
                }
                if (pick.score >= 0 &&
                    try_commit_V(pick.next_V, /*is_strict=*/false, /*allow_thorough=*/false, pick.cost, pick.form)) {
                    ++lateral_since_best;
                    found_deep_lat = true;
                    break;
                }
            }
            if (found_deep_lat) continue;
        }

        break;
    }

    // Final compaction & strict verification on best_prog
    {
        auto t_sc = Clock::now();
        reg_sched::ScheduleOptions sopts;
        sopts.mode = reg_sched::Mode::Fast;
        sopts.target_registers = puzzle.registers;
        sopts.early_stop_at_target = false;
        sopts.allow_cross_recipes = true;
        sopts.prune_dead_nodes = true;
        sopts.minimize_peak_strictly = false;
        sopts.max_recomputations = 0;
        sopts.seed = rng ^ 0xf00dbabeULL;
        auto sr = reg_sched::schedule_value_set(spec, best_V, sopts);
        rep.total_sched_ms += elapsed_ms_since(t_sc);
        if (sr.feasible && sr.verified) {
            auto comp = from_sched_program(sr.program);
            auto vr = santa2026::verify_program(puzzle, comp, true);
            if (vr.valid &&
                (comp.size() < best_prog.size() ||
                 (comp.size() == best_prog.size() && vr.peak_live_regs < best_peak))) {
                best_prog = std::move(comp);
                best_peak = vr.peak_live_regs;
            }
        }
    }

    auto final_vr = santa2026::verify_program(puzzle, best_prog, true);
    rep.verified_ok = final_vr.valid;
    rep.final_len = static_cast<int>(best_prog.size());
    rep.final_peak_regs = final_vr.peak_live_regs;
    rep.elapsed_sec = elapsed_sec_since(t_start);
    rep.best_program = std::move(best_prog);
    return rep;
}

}  // namespace d2_engine
