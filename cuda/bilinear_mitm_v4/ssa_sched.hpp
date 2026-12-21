#pragma once

// Clean-room SSA lifting, exact liveness analysis, target exclusive-cone analysis,
// liveness-windowed K pools, SSA-preserving splice scheduler, bounded Belady
// rematerialization rescue, and 48-register schedule wrapper.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "arith_utils.hpp"
#include "reg_sched.hpp"
#include "verifier.hpp"

namespace bilinear_mitm {

struct SsaOp {
    char op = '+';
    int id_a = 0;  // SSA node id: 0..S-1 are starts, S+k is output of op k
    int id_b = 0;
    uint64_t val = 0;
};

struct SsaLiveness {
    int peak = 0;
    int over_sum = 0;
    int at_peak_steps = 0;     // count of steps with live_at[t] >= R (e.g. == 48 for R=48)
    int near_peak_steps = 0;   // count of steps with live_at[t] >= max(1, R - 1) (e.g. >= 47 for R=48)
    std::vector<int> birth;    // -1 for starts, step index t for op t
    std::vector<int> death;    // last step reading this SSA node (or birth if unused)
    std::vector<int> live_at;  // live register count during step t
};

inline reg_sched::PuzzleSpec to_sched_spec(const santa2026::Puzzle& p) {
    reg_sched::PuzzleSpec spec;
    spec.starting_values.reserve(p.starting_values.size());
    for (int64_t v : p.starting_values) spec.starting_values.push_back(static_cast<uint64_t>(v));
    spec.targets.reserve(p.targets.size());
    for (int64_t v : p.targets) spec.targets.push_back(static_cast<uint64_t>(v));
    spec.value_limit = static_cast<uint64_t>(p.value_limit);
    spec.num_registers = p.registers;
    return spec;
}

inline std::vector<santa2026::Instruction> from_sched_program(
    const std::vector<reg_sched::Instruction>& prog) {
    std::vector<santa2026::Instruction> out;
    out.reserve(prog.size());
    for (const auto& ins : prog) {
        out.push_back(santa2026::Instruction{
            reg_sched::op_to_char(ins.op),
            static_cast<int>(ins.i),
            static_cast<int>(ins.j),
            static_cast<int>(ins.d)});
    }
    return out;
}

// Replay program into exact SSA form (handling overwrites & recomputations accurately).
inline bool lift_program_to_ssa(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    std::vector<SsaOp>& out_seq,
    std::vector<uint64_t>& out_node_vals) {
    const int S = static_cast<int>(puzzle.starting_values.size());
    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    out_seq.clear();
    out_seq.reserve(prog.size());
    out_node_vals.clear();
    out_node_vals.reserve(static_cast<size_t>(S) + prog.size());

    std::vector<int> reg_node(static_cast<size_t>(R), -1);
    std::vector<uint64_t> reg_val(static_cast<size_t>(R), 0ULL);
    for (int i = 0; i < S; ++i) {
        uint64_t v = static_cast<uint64_t>(puzzle.starting_values[i]);
        reg_node[i] = i;
        reg_val[i] = v;
        out_node_vals.push_back(v);
    }

    for (const auto& ins : prog) {
        if (ins.i < 0 || ins.i >= R || ins.j < 0 || ins.j >= R || ins.d < 0 || ins.d >= R) return false;
        int na = reg_node[ins.i];
        int nb = reg_node[ins.j];
        if (na < 0 || nb < 0) return false;
        OpCode op = OP_ADD;
        if (ins.op == '+') op = OP_ADD;
        else if (ins.op == '-') op = OP_SUB;
        else if (ins.op == '*') op = OP_MUL;
        else if (ins.op == '/') op = OP_DIV;
        else return false;

        uint64_t res = 0ULL;
        if (!eval_op_u64(op, reg_val[ins.i], reg_val[ins.j], L, res)) return false;

        int new_id = static_cast<int>(out_node_vals.size());
        out_seq.push_back(SsaOp{ins.op, na, nb, res});
        out_node_vals.push_back(res);
        reg_node[ins.d] = new_id;
        reg_val[ins.d] = res;
    }
    return true;
}

// Compute exact SSA liveness: at step t, write_width = |live_after | {S+t}|, before_width = |(live_after \ {S+t}) | {id_a, id_b}|.
inline SsaLiveness compute_ssa_liveness(int S, int R, const std::vector<SsaOp>& seq) {
    SsaLiveness lv;
    const int n = static_cast<int>(seq.size());
    const int tot = S + n;
    lv.birth.assign(static_cast<size_t>(tot), -1);
    lv.death.assign(static_cast<size_t>(tot), -1);
    lv.live_at.assign(static_cast<size_t>(n), 0);

    for (int t = 0; t < n; ++t) {
        lv.birth[S + t] = t;
        lv.death[S + t] = t;
    }
    for (int t = 0; t < n; ++t) {
        int a = seq[t].id_a;
        int b = seq[t].id_b;
        if (a >= 0 && a < tot && t > lv.death[a]) lv.death[a] = t;
        if (b >= 0 && b < tot && t > lv.death[b]) lv.death[b] = t;
    }

    // Sweep backward to get exact live counts at every step t
    std::vector<int> delta(static_cast<size_t>(n + 2), 0);
    // Use exact set via death events:
    std::vector<std::vector<int>> dies_at(static_cast<size_t>(n));
    for (int u = 0; u < tot; ++u) {
        int d = lv.death[u];
        if (d >= 0 && d < n) {
            dies_at[d].push_back(u);
        }
    }

    // Exact backward count
    std::vector<uint8_t> is_live(static_cast<size_t>(tot), 0);
    int cur_live = 0;
    for (int t = n - 1; t >= 0; --t) {
        int dst = S + t;
        bool dst_was_live = (is_live[dst] != 0);
        int write_w = cur_live + (dst_was_live ? 0 : 1);
        if (dst_was_live) {
            is_live[dst] = 0;
            --cur_live;
        }
        int a = seq[t].id_a;
        int b = seq[t].id_b;
        if (a >= 0 && a < tot && !is_live[a]) { is_live[a] = 1; ++cur_live; }
        if (b >= 0 && b < tot && !is_live[b]) { is_live[b] = 1; ++cur_live; }
        int step_w = std::max(write_w, cur_live);
        lv.live_at[t] = step_w;
        if (step_w > lv.peak) lv.peak = step_w;
        if (step_w > R) lv.over_sum += (step_w - R);
        if (step_w >= R) ++lv.at_peak_steps;
        if (step_w >= std::max(1, R - 1)) ++lv.near_peak_steps;
    }
    return lv;
}

// Compute exact register peak, at-cap (>= R) step count, and near-peak (>= R-1) step count of a program.
inline bool compute_prog_pressure(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    int& out_peak,
    int& out_at_peak_steps,
    int& out_near_peak_steps) {
    out_peak = 999;
    out_at_peak_steps = 999999;
    out_near_peak_steps = 999999;
    std::vector<SsaOp> seq;
    std::vector<uint64_t> nvals;
    if (!lift_program_to_ssa(puzzle, prog, seq, nvals)) return false;
    auto lv = compute_ssa_liveness(static_cast<int>(puzzle.starting_values.size()), puzzle.registers, seq);
    out_peak = lv.peak;
    out_at_peak_steps = lv.at_peak_steps;
    out_near_peak_steps = lv.near_peak_steps;
    return true;
}

inline bool compute_prog_pressure(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    int& out_peak,
    int& out_near_peak_steps) {
    int dummy_at = 0;
    return compute_prog_pressure(puzzle, prog, out_peak, dummy_at, out_near_peak_steps);
}

// Allocate registers for an SSA sequence whose peak <= R via exact forward linear scan.
inline bool alloc_ssa_linear_scan(
    const santa2026::Puzzle& puzzle,
    const std::vector<SsaOp>& seq,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak) {
    const int S = static_cast<int>(puzzle.starting_values.size());
    const int R = puzzle.registers;
    const int n = static_cast<int>(seq.size());
    const int tot = S + n;

    auto lv = compute_ssa_liveness(S, R, seq);
    if (lv.peak > R) return false;

    std::vector<int> node_reg(static_cast<size_t>(tot), -1);
    std::vector<int> reg_owner(static_cast<size_t>(R), -1);
    std::vector<uint8_t> reg_used(static_cast<size_t>(R), 0);

    for (int i = 0; i < S; ++i) {
        if (lv.death[i] >= 0) {
            node_reg[i] = i;
            reg_owner[i] = i;
            reg_used[i] = 1;
        }
    }

    out_prog.clear();
    out_prog.reserve(static_cast<size_t>(n));

    for (int t = 0; t < n; ++t) {
        int a = seq[t].id_a;
        int b = seq[t].id_b;
        int ra = (a >= 0 && a < tot) ? node_reg[a] : -1;
        int rb = (b >= 0 && b < tot) ? node_reg[b] : -1;
        if (ra < 0 || rb < 0) return false;

        // Free any operand whose last use is step t BEFORE choosing destination register!
        // Note: Santa 2026 allows d == i or d == j (operands are read before d is written).
        int dst_reg = -1;
        // Prefer overwriting a dying operand first (minimal register footprint)
        if (lv.death[a] == t) {
            dst_reg = ra;
        } else if (lv.death[b] == t) {
            dst_reg = rb;
        } else {
            for (int r = 0; r < R; ++r) {
                if (!reg_used[r]) {
                    dst_reg = r;
                    break;
                }
            }
        }
        if (dst_reg < 0) return false;

        // Release operands dying at step t
        if (lv.death[a] == t) {
            reg_used[ra] = 0;
            reg_owner[ra] = -1;
        }
        if (lv.death[b] == t && rb != ra) {
            reg_used[rb] = 0;
            reg_owner[rb] = -1;
        }

        out_prog.push_back(santa2026::Instruction{seq[t].op, ra, rb, dst_reg});

        int nid = S + t;
        if (lv.death[nid] > t) {
            node_reg[nid] = dst_reg;
            reg_owner[dst_reg] = nid;
            reg_used[dst_reg] = 1;
        } else {
            // Node is a terminal target (not read later): register stays free after write!
            node_reg[nid] = dst_reg;
        }
    }

    auto vr = santa2026::verify_program(puzzle, out_prog, false);
    if (!vr.valid) return false;
    out_peak = vr.peak_live_regs;
    return true;
}

// Convert SSA sequence to reg_sched::FixedDag for Thorough multi-order fallback
inline reg_sched::FixedDag ssa_to_fixed_dag(
    const santa2026::Puzzle& puzzle,
    const std::vector<SsaOp>& seq) {
    const int S = static_cast<int>(puzzle.starting_values.size());
    const int n = static_cast<int>(seq.size());
    const int tot = S + n;
    std::unordered_set<uint64_t> target_set;
    for (int64_t t : puzzle.targets) target_set.insert(static_cast<uint64_t>(t));

    reg_sched::FixedDag fd;
    fd.num_nodes = tot;
    fd.values.resize(static_cast<size_t>(tot));
    fd.is_start.assign(static_cast<size_t>(tot), false);
    fd.is_target.assign(static_cast<size_t>(tot), false);
    fd.pred_a.assign(static_cast<size_t>(tot), -1);
    fd.pred_b.assign(static_cast<size_t>(tot), -1);
    fd.op.assign(static_cast<size_t>(tot), reg_sched::Op::Add);
    fd.any_defined_unit.assign(static_cast<size_t>(tot), false);

    for (int i = 0; i < S; ++i) {
        uint64_t v = static_cast<uint64_t>(puzzle.starting_values[i]);
        fd.values[i] = v;
        fd.is_start[i] = true;
        fd.is_target[i] = target_set.count(v) > 0;
        fd.start_node_ids.push_back(i);
    }
    for (int t = 0; t < n; ++t) {
        int id = S + t;
        fd.values[id] = seq[t].val;
        fd.is_target[id] = target_set.count(seq[t].val) > 0;
        fd.pred_a[id] = seq[t].id_a;
        fd.pred_b[id] = seq[t].id_b;
        reg_sched::Op rop = reg_sched::Op::Add;
        reg_sched::char_to_op(seq[t].op, rop);
        fd.op[id] = rop;
        if (seq[t].op == '/' && seq[t].id_a == seq[t].id_b && seq[t].val == 1ULL) {
            fd.any_defined_unit[id] = true;
            fd.pred_a[id] = -1;
            fd.pred_b[id] = -1;
        }
    }
    return fd;
}

// Prune dead non-target instructions from an SSA program while keeping all targets covered.
inline std::vector<santa2026::Instruction> prune_dead_ops(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog) {
    std::vector<SsaOp> seq;
    std::vector<uint64_t> nvals;
    if (!lift_program_to_ssa(puzzle, prog, seq, nvals)) return prog;

    const int S = static_cast<int>(puzzle.starting_values.size());
    const int n = static_cast<int>(seq.size());
    const int tot = S + n;

    std::unordered_set<uint64_t> uncovered;
    for (int64_t t : puzzle.targets) uncovered.insert(static_cast<uint64_t>(t));
    for (int i = 0; i < S; ++i) uncovered.erase(nvals[i]);

    std::vector<uint8_t> needed(static_cast<size_t>(tot), 0);
    // Mark first occurrence of each target as needed
    for (int t = 0; t < n; ++t) {
        if (uncovered.erase(seq[t].val) > 0) {
            needed[S + t] = 1;
        }
    }
    if (!uncovered.empty()) return prog;

    for (int t = n - 1; t >= 0; --t) {
        if (!needed[S + t]) continue;
        needed[seq[t].id_a] = 1;
        needed[seq[t].id_b] = 1;
    }

    int kept_ops = 0;
    for (int t = 0; t < n; ++t) kept_ops += needed[S + t];
    if (kept_ops == n) return prog;

    // Remap SSA ids
    std::vector<int> remap(static_cast<size_t>(tot), -1);
    for (int i = 0; i < S; ++i) remap[i] = i;
    std::vector<SsaOp> pruned;
    pruned.reserve(static_cast<size_t>(kept_ops));
    for (int t = 0; t < n; ++t) {
        if (!needed[S + t]) continue;
        int new_id = S + static_cast<int>(pruned.size());
        remap[S + t] = new_id;
        pruned.push_back(SsaOp{seq[t].op, remap[seq[t].id_a], remap[seq[t].id_b], seq[t].val});
    }

    std::vector<santa2026::Instruction> out;
    int pk = 0;
    if (alloc_ssa_linear_scan(puzzle, pruned, out, pk) && out.size() < prog.size()) {
        return out;
    }
    return prog;
}

// Target exclusive-cone info when stripping target T from a program.
struct TargetConeInfo {
    uint64_t target = 0;
    int target_step = -1;     // first step producing target (-1 if start)
    int exclusive_ops = 0;    // ops saved if we strip target's exclusive cone
    std::vector<uint64_t> kept_vals_sorted;  // unique values remaining after stripping target's exclusive cone
};

// Compute exclusive-cone info when stripping an arbitrary set of targets `replaced_targets`.
inline bool compute_strip_cone_multi(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    const std::vector<uint64_t>& replaced_targets,
    TargetConeInfo& out_info) {
    out_info = TargetConeInfo{};
    if (!replaced_targets.empty()) out_info.target = replaced_targets[0];

    std::vector<SsaOp> seq;
    std::vector<uint64_t> nvals;
    if (!lift_program_to_ssa(puzzle, prog, seq, nvals)) return false;

    const int S = static_cast<int>(puzzle.starting_values.size());
    const int n = static_cast<int>(seq.size());
    const int tot = S + n;

    std::unordered_set<uint64_t> strip_set(replaced_targets.begin(), replaced_targets.end());
    std::unordered_set<uint64_t> other_targets;
    for (int64_t t : puzzle.targets) {
        uint64_t tv = static_cast<uint64_t>(t);
        if (!strip_set.count(tv)) other_targets.insert(tv);
    }
    for (int i = 0; i < S; ++i) other_targets.erase(nvals[i]);

    std::vector<uint8_t> needed_other(static_cast<size_t>(tot), 0);
    for (int t = 0; t < n; ++t) {
        if (!replaced_targets.empty() && seq[t].val == replaced_targets[0] && out_info.target_step < 0) {
            out_info.target_step = t;
        }
        if (other_targets.erase(seq[t].val) > 0) {
            needed_other[S + t] = 1;
        }
    }
    for (int t = n - 1; t >= 0; --t) {
        if (!needed_other[S + t]) continue;
        needed_other[seq[t].id_a] = 1;
        needed_other[seq[t].id_b] = 1;
    }

    int excl = 0;
    std::unordered_set<uint64_t> kept_set;
    for (int i = 0; i < S; ++i) kept_set.insert(nvals[i]);
    for (int t = 0; t < n; ++t) {
        if (needed_other[S + t]) {
            kept_set.insert(seq[t].val);
        } else {
            ++excl;
        }
    }

    out_info.exclusive_ops = excl;
    out_info.kept_vals_sorted.assign(kept_set.begin(), kept_set.end());
    std::sort(out_info.kept_vals_sorted.begin(), out_info.kept_vals_sorted.end());
    return true;
}

struct TargetClusterInfo {
    std::vector<uint64_t> targets;
    int shared_ops = 0;    // ops exclusively shared by this exact cluster
    int total_freed = 0;   // total ops freed when stripping all targets in this cluster
};

// Find exact fanout-2 pairs, fanout-3 triples, and (v2) fanout-4 quads sharing exclusive sub-cones in `prog`.
inline void find_shared_target_clusters(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    std::vector<TargetClusterInfo>& out_pairs,
    std::vector<TargetClusterInfo>& out_triples,
    std::vector<TargetClusterInfo>* out_quads = nullptr) {
    out_pairs.clear();
    out_triples.clear();
    if (out_quads) out_quads->clear();

    std::vector<SsaOp> seq;
    std::vector<uint64_t> nvals;
    if (!lift_program_to_ssa(puzzle, prog, seq, nvals)) return;

    const int S = static_cast<int>(puzzle.starting_values.size());
    const int n = static_cast<int>(seq.size());
    const int tot = S + n;
    const int nt = static_cast<int>(puzzle.targets.size());
    if (nt < 2 || n == 0) return;

    // For each op node (0..n-1), record sorted list of target indices (0..nt-1) that depend on it
    std::vector<std::vector<int>> op_users(static_cast<size_t>(n));
    for (int ti = 0; ti < nt; ++ti) {
        uint64_t tv = static_cast<uint64_t>(puzzle.targets[ti]);
        int root = -1;
        for (int i = 0; i < S; ++i) {
            if (nvals[i] == tv) { root = i; break; }
        }
        if (root < 0) {
            for (int t = 0; t < n; ++t) {
                if (seq[t].val == tv) { root = S + t; break; }
            }
        }
        if (root < S) continue;

        std::vector<uint8_t> vis(static_cast<size_t>(tot), 0);
        std::vector<int> st{root};
        vis[root] = 1;
        while (!st.empty()) {
            int u = st.back();
            st.pop_back();
            if (u >= S) {
                op_users[u - S].push_back(ti);
                int a = seq[u - S].id_a;
                int b = seq[u - S].id_b;
                if (!vis[a]) { vis[a] = 1; st.push_back(a); }
                if (!vis[b]) { vis[b] = 1; st.push_back(b); }
            }
        }
    }

    auto key2 = [](int a, int b) -> uint64_t {
        return (static_cast<uint64_t>(a) << 16) | static_cast<uint64_t>(b);
    };
    auto key3 = [](int a, int b, int c) -> uint64_t {
        return (static_cast<uint64_t>(a) << 32) |
               (static_cast<uint64_t>(b) << 16) |
               static_cast<uint64_t>(c);
    };
    auto key4 = [](int a, int b, int c, int d) -> uint64_t {
        return (static_cast<uint64_t>(a) << 48) |
               (static_cast<uint64_t>(b) << 32) |
               (static_cast<uint64_t>(c) << 16) |
               static_cast<uint64_t>(d);
    };

    std::vector<int> excl(static_cast<size_t>(nt), 0);
    std::unordered_map<uint64_t, int> pair_cnt;
    std::unordered_map<uint64_t, int> triple_cnt;
    std::unordered_map<uint64_t, int> quad_cnt;

    for (int t = 0; t < n; ++t) {
        const auto& u = op_users[t];
        if (u.size() == 1) {
            ++excl[u[0]];
        } else if (u.size() == 2) {
            ++pair_cnt[key2(u[0], u[1])];
        } else if (u.size() == 3) {
            ++triple_cnt[key3(u[0], u[1], u[2])];
        } else if (u.size() == 4) {
            ++quad_cnt[key4(u[0], u[1], u[2], u[3])];
        }
    }

    auto get_p = [&](int a, int b) -> int {
        auto it = pair_cnt.find(key2(a, b));
        return (it != pair_cnt.end()) ? it->second : 0;
    };
    auto get_t = [&](int a, int b, int c) -> int {
        auto it = triple_cnt.find(key3(a, b, c));
        return (it != triple_cnt.end()) ? it->second : 0;
    };

    for (const auto& kv : pair_cnt) {
        int i = static_cast<int>((kv.first >> 16) & 0xFFFFULL);
        int j = static_cast<int>(kv.first & 0xFFFFULL);
        int sh = kv.second;
        int freed = excl[i] + excl[j] + sh;
        if (freed >= 9) {
            TargetClusterInfo tc;
            tc.targets = {static_cast<uint64_t>(puzzle.targets[i]), static_cast<uint64_t>(puzzle.targets[j])};
            tc.shared_ops = sh;
            tc.total_freed = freed;
            out_pairs.push_back(std::move(tc));
        }
    }
    std::sort(out_pairs.begin(), out_pairs.end(), [](const TargetClusterInfo& a, const TargetClusterInfo& b) {
        if (a.total_freed != b.total_freed) return a.total_freed > b.total_freed;
        return a.shared_ops > b.shared_ops;
    });

    for (const auto& kv : triple_cnt) {
        int i = static_cast<int>((kv.first >> 32) & 0xFFFFULL);
        int j = static_cast<int>((kv.first >> 16) & 0xFFFFULL);
        int k = static_cast<int>(kv.first & 0xFFFFULL);
        int sh3 = kv.second;
        int sh_sub = get_p(i, j) + get_p(i, k) + get_p(j, k);
        int freed = excl[i] + excl[j] + excl[k] + sh_sub + sh3;
        if (sh3 >= 2 && freed >= 14) {
            TargetClusterInfo tc;
            tc.targets = {
                static_cast<uint64_t>(puzzle.targets[i]),
                static_cast<uint64_t>(puzzle.targets[j]),
                static_cast<uint64_t>(puzzle.targets[k]),
            };
            tc.shared_ops = sh3 + sh_sub;
            tc.total_freed = freed;
            out_triples.push_back(std::move(tc));
        }
    }
    std::sort(out_triples.begin(), out_triples.end(), [](const TargetClusterInfo& a, const TargetClusterInfo& b) {
        if (a.total_freed != b.total_freed) return a.total_freed > b.total_freed;
        return a.shared_ops > b.shared_ops;
    });

    if (out_quads) {
        for (const auto& kv : quad_cnt) {
            int i = static_cast<int>((kv.first >> 48) & 0xFFFFULL);
            int j = static_cast<int>((kv.first >> 32) & 0xFFFFULL);
            int k = static_cast<int>((kv.first >> 16) & 0xFFFFULL);
            int l = static_cast<int>(kv.first & 0xFFFFULL);
            int sh4 = kv.second;
            int sh_p = get_p(i, j) + get_p(i, k) + get_p(i, l) + get_p(j, k) + get_p(j, l) + get_p(k, l);
            int sh_t = get_t(i, j, k) + get_t(i, j, l) + get_t(i, k, l) + get_t(j, k, l);
            int freed = excl[i] + excl[j] + excl[k] + excl[l] + sh_p + sh_t + sh4;
            if (sh4 >= 2 && freed >= 18) {
                TargetClusterInfo tc;
                tc.targets = {
                    static_cast<uint64_t>(puzzle.targets[i]),
                    static_cast<uint64_t>(puzzle.targets[j]),
                    static_cast<uint64_t>(puzzle.targets[k]),
                    static_cast<uint64_t>(puzzle.targets[l]),
                };
                tc.shared_ops = sh4 + sh_p + sh_t;
                tc.total_freed = freed;
                out_quads->push_back(std::move(tc));
            }
        }
        std::sort(out_quads->begin(), out_quads->end(), [](const TargetClusterInfo& a, const TargetClusterInfo& b) {
            if (a.total_freed != b.total_freed) return a.total_freed > b.total_freed;
            return a.shared_ops > b.shared_ops;
        });
    }
}

// Compute exclusive-cone info for a target (or a pair of targets if target2 != 0).
inline bool compute_strip_cone(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    uint64_t target1,
    uint64_t target2,
    TargetConeInfo& out_info) {
    out_info = TargetConeInfo{};
    out_info.target = target1;

    std::vector<SsaOp> seq;
    std::vector<uint64_t> nvals;
    if (!lift_program_to_ssa(puzzle, prog, seq, nvals)) return false;

    const int S = static_cast<int>(puzzle.starting_values.size());
    const int n = static_cast<int>(seq.size());
    const int tot = S + n;

    // Mark all OTHER targets as roots
    std::unordered_set<uint64_t> other_targets;
    for (int64_t t : puzzle.targets) {
        uint64_t tv = static_cast<uint64_t>(t);
        if (tv != target1 && tv != target2) other_targets.insert(tv);
    }
    for (int i = 0; i < S; ++i) other_targets.erase(nvals[i]);

    std::vector<uint8_t> needed_other(static_cast<size_t>(tot), 0);
    for (int t = 0; t < n; ++t) {
        if (seq[t].val == target1 && out_info.target_step < 0) out_info.target_step = t;
        if (other_targets.erase(seq[t].val) > 0) {
            needed_other[S + t] = 1;
        }
    }
    for (int t = n - 1; t >= 0; --t) {
        if (!needed_other[S + t]) continue;
        needed_other[seq[t].id_a] = 1;
        needed_other[seq[t].id_b] = 1;
    }

    int excl = 0;
    std::unordered_set<uint64_t> kept_set;
    for (int i = 0; i < S; ++i) kept_set.insert(nvals[i]);
    for (int t = 0; t < n; ++t) {
        if (needed_other[S + t]) {
            kept_set.insert(seq[t].val);
        } else {
            ++excl;
        }
    }

    out_info.exclusive_ops = excl;
    out_info.kept_vals_sorted.assign(kept_set.begin(), kept_set.end());
    std::sort(out_info.kept_vals_sorted.begin(), out_info.kept_vals_sorted.end());
    return true;
}

// Compute the shared backbone of a program: values that are NOT exclusive to any single target
// (i.e. starts + values needed by >= 2 targets, plus live prefix values if small).
inline std::vector<uint64_t> compute_shared_backbone(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    int max_size = 64) {
    std::vector<SsaOp> seq;
    std::vector<uint64_t> nvals;
    if (!lift_program_to_ssa(puzzle, prog, seq, nvals)) return {};

    const int S = static_cast<int>(puzzle.starting_values.size());
    const int n = static_cast<int>(seq.size());
    const int tot = S + n;

    // For each target, backward-BFS its ancestor SSA nodes and count how many targets use each node
    std::vector<int> use_targets(static_cast<size_t>(tot), 0);
    for (int64_t t_signed : puzzle.targets) {
        uint64_t tv = static_cast<uint64_t>(t_signed);
        int root = -1;
        for (int i = 0; i < S; ++i) {
            if (nvals[i] == tv) { root = i; break; }
        }
        if (root < 0) {
            for (int t = 0; t < n; ++t) {
                if (seq[t].val == tv) { root = S + t; break; }
            }
        }
        if (root < 0) continue;

        std::vector<uint8_t> vis(static_cast<size_t>(tot), 0);
        std::vector<int> st{root};
        vis[root] = 1;
        while (!st.empty()) {
            int u = st.back();
            st.pop_back();
            ++use_targets[u];
            if (u >= S) {
                int a = seq[u - S].id_a;
                int b = seq[u - S].id_b;
                if (!vis[a]) { vis[a] = 1; st.push_back(a); }
                if (!vis[b]) { vis[b] = 1; st.push_back(b); }
            }
        }
    }

    // Rank values by target fanout (starts always included!)
    std::unordered_map<uint64_t, int> best_fanout;
    for (int i = 0; i < S; ++i) best_fanout[nvals[i]] = 1000000;
    for (int t = 0; t < n; ++t) {
        int f = use_targets[S + t];
        if (f >= 2) {
            uint64_t v = seq[t].val;
            if (f > best_fanout[v]) best_fanout[v] = f;
        }
    }

    std::vector<std::pair<int, uint64_t>> ranked;
    ranked.reserve(best_fanout.size());
    for (const auto& kv : best_fanout) ranked.push_back({kv.second, kv.first});
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    std::vector<uint64_t> out;
    out.reserve(static_cast<size_t>(std::min<int>(max_size, static_cast<int>(ranked.size()))));
    for (size_t i = 0; i < ranked.size() && static_cast<int>(out.size()) < max_size; ++i) {
        out.push_back(ranked[i].second);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// v4 Upgrade 1: Compact |K_local| <= 60 register windows for 8-10 GiB D3 Bloom on warm DAGs
struct WindowedKPools {
    std::vector<uint64_t> K_core;     // W_core: top-reach shared backbone + scale anchors (<= cap)
    std::vector<uint64_t> K_local;    // W_live: live or low-extension-peak at target's original step (<= cap)
    std::vector<uint64_t> K_band;     // W_band: bit-band-matched & recent-ancestor window (<= cap)
    std::vector<uint64_t> K_tail;     // W_tail: post-peak low-pressure tail window (<= cap)
    std::vector<uint64_t> K_curated;  // scale-diverse <= cap subset of K_kept
    int orig_step = -1;
};

// Build W_core (<= cap, default 56) for batch D3 sweeping across all targets on warm DAGs:
// starts + highest target-fanout backbone nodes + small constants + scale anchors across [b/4, b/2, 3b/4].
inline std::vector<uint64_t> build_core_d3_window(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    int cap = 56) {
    cap = std::clamp(cap, 16, 64);
    std::vector<uint64_t> bb = compute_shared_backbone(puzzle, prog, std::max(cap * 2, 128));
    if (static_cast<int>(bb.size()) <= cap) return bb;

    int max_tb = 16;
    for (int64_t ts : puzzle.targets) {
        int b = bit_length_u64(static_cast<uint64_t>(ts));
        if (b > max_tb) max_tb = b;
    }
    int b_qtr = max_tb / 4;
    int b_half = max_tb / 2;
    int b_3q = (3 * max_tb) / 4;

    // Preserve starts + highest-fanout top half, plus scale-diverse anchors
    std::vector<uint64_t> top_bb = compute_shared_backbone(puzzle, prog, std::max(16, (cap * 2) / 3));
    std::unordered_set<uint64_t> picked(top_bb.begin(), top_bb.end());
    for (int64_t sv : puzzle.starting_values) picked.insert(static_cast<uint64_t>(sv));

    struct Sc { double sc; uint64_t v; };
    std::vector<Sc> rem;
    for (uint64_t v : bb) {
        if (picked.count(v)) continue;
        int b = bit_length_u64(v);
        double s = 0.0;
        if (v <= 64ULL) s += 10.0;
        s += std::max(0.0, 12.0 - 2.0 * std::abs(b - b_half));
        s += std::max(0.0, 8.0 - 2.0 * std::abs(b - b_qtr));
        s += std::max(0.0, 7.0 - 1.5 * std::abs(b - b_3q));
        if ((v & 1ULL) != 0ULL) s += 0.5;
        rem.push_back(Sc{s, v});
    }
    std::sort(rem.begin(), rem.end(), [](const Sc& a, const Sc& b) {
        if (a.sc != b.sc) return a.sc > b.sc;
        return a.v < b.v;
    });
    for (const auto& r : rem) {
        if (static_cast<int>(picked.size()) >= cap) break;
        picked.insert(r.v);
    }

    std::vector<uint64_t> out(picked.begin(), picked.end());
    std::sort(out.begin(), out.end());
    if (static_cast<int>(out.size()) > cap) out.resize(static_cast<size_t>(cap));
    return out;
}

inline bool build_windowed_k_pools(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& base_prog,
    const std::vector<uint64_t>& K_kept_sorted,
    uint64_t target_val,
    WindowedKPools& out_pools,
    int window_cap = 56) {
    window_cap = std::clamp(window_cap, 16, 64);
    out_pools = WindowedKPools{};
    if (base_prog.empty() || K_kept_sorted.empty()) return false;

    std::vector<SsaOp> full_seq;
    std::vector<uint64_t> full_vals;
    if (!lift_program_to_ssa(puzzle, base_prog, full_seq, full_vals)) return false;

    const int S = static_cast<int>(puzzle.starting_values.size());
    const int nF = static_cast<int>(full_seq.size());
    std::unordered_set<uint64_t> want(K_kept_sorted.begin(), K_kept_sorted.end());

    // Build kept SSA sequence preserving base_prog's exact order & recomputations
    std::vector<uint8_t> keep_op(static_cast<size_t>(nF), 0);
    int orig_step = -1;
    for (int t = 0; t < nF; ++t) {
        if (full_seq[t].val == target_val && orig_step < 0) orig_step = t;
        if (want.count(full_seq[t].val)) keep_op[t] = 1;
    }
    for (int t = nF - 1; t >= 0; --t) {
        if (!keep_op[t]) continue;
        if (full_seq[t].id_a >= S) keep_op[full_seq[t].id_a - S] = 1;
        if (full_seq[t].id_b >= S) keep_op[full_seq[t].id_b - S] = 1;
    }

    std::vector<int> remap(static_cast<size_t>(S + nF), -1);
    for (int i = 0; i < S; ++i) remap[i] = i;
    std::vector<SsaOp> kept_seq;
    std::unordered_map<uint64_t, std::vector<int>> val_nodes;
    for (int i = 0; i < S; ++i) val_nodes[full_vals[i]].push_back(i);

    int mapped_orig = -1;
    for (int t = 0; t < nF; ++t) {
        if (t == orig_step) mapped_orig = static_cast<int>(kept_seq.size());
        if (!keep_op[t]) continue;
        int nid = S + static_cast<int>(kept_seq.size());
        remap[S + t] = nid;
        kept_seq.push_back(SsaOp{full_seq[t].op, remap[full_seq[t].id_a], remap[full_seq[t].id_b], full_seq[t].val});
        val_nodes[full_seq[t].val].push_back(nid);
    }
    if (mapped_orig < 0) mapped_orig = static_cast<int>(kept_seq.size());
    out_pools.orig_step = mapped_orig;

    const int nB = static_cast<int>(kept_seq.size());
    auto lv = compute_ssa_liveness(S, puzzle.registers, kept_seq);

    auto max_live_in = [&](int lo, int hi) -> int {
        int mx = 0;
        lo = std::max(0, lo);
        hi = std::min(nB - 1, hi);
        for (int t = lo; t <= hi; ++t) mx = std::max(mx, lv.live_at[t]);
        return mx;
    };

    // 1. K_local: values live at mapped_orig (0 reg pressure!) or smallest extension peak to mapped_orig
    if (nB > 0 && mapped_orig > 0) {
        struct Entry { int ext_pk; int dist; uint64_t v; };
        std::vector<Entry> ranked;
        for (uint64_t v : K_kept_sorted) {
            auto it = val_nodes.find(v);
            if (it == val_nodes.end()) continue;
            int best_ep = 999, best_d = 999999;
            bool ok = false;
            for (int nid : it->second) {
                int b = lv.birth[nid];
                if (b >= mapped_orig) continue;
                ok = true;
                int d = std::max(b, lv.death[nid]);
                if (d >= mapped_orig) { best_ep = 0; best_d = 0; break; }
                int ep = max_live_in(d + 1, std::min(mapped_orig, nB - 1));
                int dist = mapped_orig - d;
                if (ep < best_ep || (ep == best_ep && dist < best_d)) {
                    best_ep = ep;
                    best_d = dist;
                }
            }
            if (ok) ranked.push_back(Entry{best_ep, best_d, v});
        }
        std::sort(ranked.begin(), ranked.end(), [](const Entry& a, const Entry& b) {
            if (a.ext_pk != b.ext_pk) return a.ext_pk < b.ext_pk;
            if (a.dist != b.dist) return a.dist < b.dist;
            return a.v < b.v;
        });
        int cap = std::min<int>(window_cap, static_cast<int>(ranked.size()));
        for (int i = 0; i < cap; ++i) out_pools.K_local.push_back(ranked[i].v);
        std::sort(out_pools.K_local.begin(), out_pools.K_local.end());
    }

    // 2. W_tail: values live/defined past last high-pressure step (<= window_cap)
    if (nB > 0) {
        int t_hi = -1;
        int hi_thresh = std::max(2, puzzle.registers - 3);
        for (int t = 0; t < nB; ++t) {
            if (lv.live_at[t] >= hi_thresh) t_hi = t;
        }
        struct Entry { int ext_pk; int neg_end; uint64_t v; };
        std::vector<Entry> ranked;
        for (uint64_t v : K_kept_sorted) {
            auto it = val_nodes.find(v);
            if (it == val_nodes.end()) continue;
            int best_ep = 999, max_end = -1;
            for (int nid : it->second) {
                int b = lv.birth[nid];
                int d = std::max(b, lv.death[nid]);
                if (d > max_end) max_end = d;
                if (t_hi < 0 || b > t_hi || d > t_hi) {
                    best_ep = 0;
                } else {
                    int ep = max_live_in(d + 1, nB - 1);
                    if (ep < best_ep) best_ep = ep;
                }
            }
            ranked.push_back(Entry{best_ep, -max_end, v});
        }
        std::sort(ranked.begin(), ranked.end(), [](const Entry& a, const Entry& b) {
            if (a.ext_pk != b.ext_pk) return a.ext_pk < b.ext_pk;
            if (a.neg_end != b.neg_end) return a.neg_end < b.neg_end;
            return a.v < b.v;
        });
        int cap = std::min<int>(window_cap, static_cast<int>(ranked.size()));
        for (int i = 0; i < cap; ++i) out_pools.K_tail.push_back(ranked[i].v);
        std::sort(out_pools.K_tail.begin(), out_pools.K_tail.end());
    }

    // 3. W_band: bit-band-matched (small, b/4, b/2, 3b/4, near-T shifts) + recent-ancestor window (<= window_cap)
    {
        int tb = std::max(8, bit_length_u64(target_val));
        int b_qtr = tb / 4;
        int b_half = tb / 2;
        int b_3q = (3 * tb) / 4;
        std::unordered_set<uint64_t> starts;
        for (int64_t sv : puzzle.starting_values) starts.insert(static_cast<uint64_t>(sv));

        // Mark values that are direct/2-hop kept ancestors of target_val in base_prog
        std::unordered_set<uint64_t> recent_anc;
        if (orig_step >= 0 && orig_step < nF) {
            std::vector<std::pair<int, int>> bfs{{S + orig_step, 0}};
            std::unordered_set<int> vis{S + orig_step};
            for (size_t qi = 0; qi < bfs.size(); ++qi) {
                int u = bfs[qi].first;
                int dep = bfs[qi].second;
                if (u >= S && dep < 4) {
                    int pa = full_seq[u - S].id_a;
                    int pb = full_seq[u - S].id_b;
                    for (int p : {pa, pb}) {
                        if (p >= 0 && vis.insert(p).second) {
                            bfs.push_back({p, dep + 1});
                            if (p < S || keep_op[p - S]) recent_anc.insert(full_vals[p]);
                        }
                    }
                }
            }
        }

        struct BEntry { double score; uint64_t v; };
        std::vector<BEntry> ranked;
        ranked.reserve(K_kept_sorted.size());
        for (uint64_t v : K_kept_sorted) {
            int b = bit_length_u64(v);
            double sc = 0.0;
            if (starts.count(v)) sc += 100.0;
            if (recent_anc.count(v)) sc += 16.0;
            if (v <= 64ULL) sc += 9.0;
            sc += std::max(0.0, 13.0 - 2.0 * std::abs(b - b_half));
            sc += std::max(0.0, 8.5 - 2.0 * std::abs(b - b_qtr));
            sc += std::max(0.0, 7.0 - 1.5 * std::abs(b - b_3q));
            // Near-T band bonus for K2/K8 shifts |T - k|
            if (std::abs(b - tb) <= 2) sc += 6.0;
            // Small-divisor bonus for K10 Exact-Div T*b <= L
            if (v >= 2ULL && target_val > 0ULL && v <= static_cast<uint64_t>(puzzle.value_limit) / target_val) {
                sc += 4.5;
            }
            if ((v & 1ULL) != 0ULL) sc += 0.4;
            ranked.push_back(BEntry{sc, v});
        }
        std::sort(ranked.begin(), ranked.end(), [](const BEntry& a, const BEntry& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.v < b.v;
        });
        int cap = std::min<int>(window_cap, static_cast<int>(ranked.size()));
        for (int i = 0; i < cap; ++i) out_pools.K_band.push_back(ranked[i].v);
        std::sort(out_pools.K_band.begin(), out_pools.K_band.end());
    }

    // 4. W_core: top-reach shared backbone filtered to K_kept_sorted (<= window_cap)
    {
        auto core_raw = build_core_d3_window(puzzle, base_prog, window_cap);
        std::unordered_set<uint64_t> kept_set(K_kept_sorted.begin(), K_kept_sorted.end());
        for (uint64_t v : core_raw) {
            if (kept_set.count(v)) out_pools.K_core.push_back(v);
        }
        // Top up from K_band if stripping removed some backbone entries
        if (static_cast<int>(out_pools.K_core.size()) < std::min<int>(window_cap, static_cast<int>(K_kept_sorted.size()))) {
            std::unordered_set<uint64_t> cur(out_pools.K_core.begin(), out_pools.K_core.end());
            for (uint64_t v : out_pools.K_band) {
                if (static_cast<int>(out_pools.K_core.size()) >= window_cap) break;
                if (cur.insert(v).second) out_pools.K_core.push_back(v);
            }
            std::sort(out_pools.K_core.begin(), out_pools.K_core.end());
        }
    }

    // 5. K_curated: scale-diverse <= window_cap subset of K_kept_sorted (always includes starts)
    if (static_cast<int>(K_kept_sorted.size()) <= window_cap) {
        out_pools.K_curated = K_kept_sorted;
    } else {
        std::unordered_set<uint64_t> picked;
        for (int64_t sv : puzzle.starting_values) picked.insert(static_cast<uint64_t>(sv));
        size_t n = K_kept_sorted.size();
        for (int i = 0; i < window_cap && static_cast<int>(picked.size()) < window_cap; ++i) {
            picked.insert(K_kept_sorted[(static_cast<size_t>(i) * n) / static_cast<size_t>(window_cap)]);
        }
        out_pools.K_curated.assign(picked.begin(), picked.end());
        std::sort(out_pools.K_curated.begin(), out_pools.K_curated.end());
    }
    return true;
}

// Bounded Belady rematerialization rescue on an infeasible SSA sequence (peak > R).
// Iteratively finds a long-lived bottleneck value spanning a peak > R step and inserts
// a 1-op (or 2-op) local rematerialization after the peak to drop peak live count <= R!
inline bool try_belady_remat_rescue(
    const santa2026::Puzzle& puzzle,
    const std::vector<SsaOp>& init_seq,
    int max_remat,
    int max_final_len,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak,
    int& out_remats_used) {
    out_remats_used = 0;
    const int S = static_cast<int>(puzzle.starting_values.size());
    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    std::vector<SsaOp> cur = init_seq;
    const int start_len = static_cast<int>(cur.size());
    auto cur_lv = compute_ssa_liveness(S, R, cur);
    if (cur_lv.peak <= R && start_len <= max_final_len) {
        return alloc_ssa_linear_scan(puzzle, cur, out_prog, out_peak);
    }

    for (int iter = 0; iter < max_remat; ++iter) {
        const int n = static_cast<int>(cur.size());
        if (n >= max_final_len) break;
        const int tot = S + n;

        std::vector<uint64_t> node_val(static_cast<size_t>(tot));
        for (int i = 0; i < S; ++i) node_val[i] = static_cast<uint64_t>(puzzle.starting_values[i]);
        for (int t = 0; t < n; ++t) node_val[S + t] = cur[t].val;

        // Find peak step t_pk
        int t_pk = 0;
        for (int t = 1; t < n; ++t) {
            if (cur_lv.live_at[t] > cur_lv.live_at[t_pk]) t_pk = t;
        }
        if (cur_lv.live_at[t_pk] <= R) break;

        // Find SSA nodes live strictly across t_pk (birth < t_pk and death > t_pk)
        struct Cand { int u; int t_late; int span; };
        std::vector<Cand> cands;
        for (int u = 0; u < tot; ++u) {
            if (cur_lv.birth[u] < t_pk && cur_lv.death[u] > t_pk) {
                // Find first use strictly after t_pk
                int first_after = n;
                for (int t = t_pk + 1; t < n; ++t) {
                    if (cur[t].id_a == u || cur[t].id_b == u) {
                        first_after = t;
                        break;
                    }
                }
                if (first_after < n) {
                    cands.push_back(Cand{u, first_after, first_after - cur_lv.birth[u]});
                }
            }
        }
        // Try longest-spanning bottlenecks first
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return a.span > b.span;
        });

        struct BestTrial {
            bool valid = false;
            int peak = 999;
            int over = 999999;
            std::vector<SsaOp> seq;
        } best;
        best.peak = cur_lv.peak;
        best.over = cur_lv.over_sum;

        auto test_insert = [&](int u, int t_ins, const SsaOp& rem_op) {
            std::vector<SsaOp> trial;
            trial.reserve(static_cast<size_t>(n + 1));
            int new_u_id = S + t_ins;
            for (int t = 0; t < t_ins; ++t) trial.push_back(cur[t]);
            trial.push_back(rem_op);
            for (int t = t_ins; t < n; ++t) {
                SsaOp op = cur[t];
                auto fix_id = [&](int id) -> int {
                    if (id == u) return new_u_id;
                    if (id >= S + t_ins) return id + 1;
                    return id;
                };
                op.id_a = fix_id(op.id_a);
                op.id_b = fix_id(op.id_b);
                trial.push_back(op);
            }
            auto tlv = compute_ssa_liveness(S, R, trial);
            if (tlv.peak < best.peak || (tlv.peak == best.peak && tlv.over_sum < best.over)) {
                best.valid = true;
                best.peak = tlv.peak;
                best.over = tlv.over_sum;
                best.seq = std::move(trial);
            }
        };

        auto test_insert_2op = [&](int u, int t_ins, const SsaOp& rem1, const SsaOp& rem2) {
            if (n + 2 > max_final_len) return;
            std::vector<SsaOp> trial;
            trial.reserve(static_cast<size_t>(n + 2));
            int new_u_id = S + t_ins + 1;
            for (int t = 0; t < t_ins; ++t) trial.push_back(cur[t]);
            trial.push_back(rem1);
            trial.push_back(rem2);
            for (int t = t_ins; t < n; ++t) {
                SsaOp op = cur[t];
                auto fix_id = [&](int id) -> int {
                    if (id == u) return new_u_id;
                    if (id >= S + t_ins) return id + 2;
                    return id;
                };
                op.id_a = fix_id(op.id_a);
                op.id_b = fix_id(op.id_b);
                trial.push_back(op);
            }
            auto tlv = compute_ssa_liveness(S, R, trial);
            if (tlv.peak < best.peak || (tlv.peak == best.peak && tlv.over_sum < best.over)) {
                best.valid = true;
                best.peak = tlv.peak;
                best.over = tlv.over_sum;
                best.seq = std::move(trial);
            }
        };

        int tried = 0;
        for (const auto& c : cands) {
            if (++tried > 48) break;
            int u = c.u;
            int t_late = c.t_late;
            uint64_t V = node_val[u];

            // Collect values live right before t_late (excluding u itself)
            std::unordered_map<uint64_t, int> live_map;
            std::vector<int> live_ids;
            for (int w = 0; w < S + t_late; ++w) {
                if (w == u) continue;
                if (cur_lv.birth[w] < t_late && cur_lv.death[w] >= t_late) {
                    live_map[node_val[w]] = w;
                    live_ids.push_back(w);
                }
            }

            // 1. Unit remat: V == 1 via w / w
            if (V == 1ULL && !live_ids.empty()) {
                test_insert(u, t_late, SsaOp{'/', live_ids[0], live_ids[0], 1ULL});
            }
            // 2. 1-op remat from already-live values at t_late (0 extra live extensions!)
            for (int wa : live_ids) {
                uint64_t a = node_val[wa];
                if (V > a) {
                    auto it = live_map.find(V - a);
                    if (it != live_map.end()) { test_insert(u, t_late, SsaOp{'+', wa, it->second, V}); break; }
                }
                if (V <= L - a) {
                    auto it = live_map.find(V + a);
                    if (it != live_map.end()) { test_insert(u, t_late, SsaOp{'-', it->second, wa, V}); break; }
                }
                if (a > V) {
                    auto it = live_map.find(a - V);
                    if (it != live_map.end()) { test_insert(u, t_late, SsaOp{'-', wa, it->second, V}); break; }
                }
                if (a >= 2ULL && (V % a) == 0ULL) {
                    auto it = live_map.find(V / a);
                    if (it != live_map.end()) { test_insert(u, t_late, SsaOp{'*', wa, it->second, V}); break; }
                }
                uint64_t va = 0ULL;
                if (a >= 2ULL && mul_le_limit(V, a, L, va)) {
                    auto it = live_map.find(va);
                    if (it != live_map.end()) { test_insert(u, t_late, SsaOp{'/', it->second, wa, V}); break; }
                }
            }
            // 3. Original recipe of u (if both operands are live or defined before t_late)
            if (u >= S) {
                const auto& orig = cur[u - S];
                if (orig.id_a < S + t_late && orig.id_b < S + t_late &&
                    orig.id_a != u && orig.id_b != u) {
                    test_insert(u, t_late, SsaOp{orig.op, orig.id_a, orig.id_b, V});
                }
                // 4. (v2) 2-op local chained rematerialization when 1-op didn't drop peak <= R:
                // If one parent of `u` is live at `t_late` and the other parent `p` died before `t_late`
                // but `p`'s own operands are live at `t_late`, remat `p` then `u` right at `t_late`!
                if ((!best.valid || best.peak > R) && (max_remat - iter >= 2) && (n + 2 <= max_final_len)) {
                    auto is_live_at_late = [&](int w) -> bool {
                        return w != u && w < S + t_late && cur_lv.birth[w] < t_late && cur_lv.death[w] >= t_late;
                    };
                    bool a_live = is_live_at_late(orig.id_a);
                    bool b_live = is_live_at_late(orig.id_b);
                    if (a_live && !b_live && orig.id_b >= S && orig.id_b < S + t_late) {
                        const auto& pb = cur[orig.id_b - S];
                        if (is_live_at_late(pb.id_a) && is_live_at_late(pb.id_b)) {
                            int tmp_id = S + t_late;
                            test_insert_2op(u, t_late,
                                            SsaOp{pb.op, pb.id_a, pb.id_b, pb.val},
                                            SsaOp{orig.op, orig.id_a, tmp_id, V});
                        }
                    } else if (b_live && !a_live && orig.id_a >= S && orig.id_a < S + t_late) {
                        const auto& pa = cur[orig.id_a - S];
                        if (is_live_at_late(pa.id_a) && is_live_at_late(pa.id_b)) {
                            int tmp_id = S + t_late;
                            test_insert_2op(u, t_late,
                                            SsaOp{pa.op, pa.id_a, pa.id_b, pa.val},
                                            SsaOp{orig.op, tmp_id, orig.id_b, V});
                        }
                    }
                }
            }
            if (best.valid && best.peak <= R) break;
        }

        if (!best.valid) break;
        cur = std::move(best.seq);
        cur_lv = compute_ssa_liveness(S, R, cur);
        if (cur_lv.peak <= R && static_cast<int>(cur.size()) <= max_final_len) {
            if (alloc_ssa_linear_scan(puzzle, cur, out_prog, out_peak)) {
                out_remats_used = std::max(1, static_cast<int>(out_prog.size()) - start_len);
                return true;
            }
        }
    }
    return false;
}

// ============================================================================
// v4 Upgrade 4: Soft-Reg-Cap (<=54) Beam/Priority Topological Min-Live
// Re-Scheduler + Cheap-Node (cost <= 2) Rematerializer
// ============================================================================

struct SoftRegCapConfig {
    bool enable = true;
    int soft_cap = 54;       // Accept infeasible candidate DAGs up to peak_live <= 54
    int beam_width = 24;     // Forward topological min-live beam width
    bool allow_reg_sched_fallback = true;
};

struct SoftRegCapResult {
    bool attempted = false;
    bool succeeded = false;
    uint8_t rescue_kind = 0; // 0=none, 1=topo_beam (0-remat), 2=cheap_remat+resched, 3=reg_sched
    int init_peak = 0;
    int final_peak = 0;
};

// Re-schedule an SSA DAG using 12 diverse min-live topological priority heuristics +
// bounded forward Beam Search (width = beam_width). Zero extra ops!
// Returns true iff a schedule with peak <= target_R was found; always writes the
// lowest-peak topological schedule found into out_best_seq / out_best_peak.
inline bool reschedule_ssa_min_live(
    int S,
    int target_R,
    const std::vector<SsaOp>& init_seq,
    int beam_width,
    uint64_t seed,
    std::vector<SsaOp>& out_best_seq,
    int& out_best_peak,
    int& out_best_over) {
    const int n = static_cast<int>(init_seq.size());
    const int tot = S + n;
    out_best_seq = init_seq;
    auto init_lv = compute_ssa_liveness(S, target_R, init_seq);
    out_best_peak = init_lv.peak;
    out_best_over = init_lv.over_sum;
    if (n == 0 || init_lv.peak <= target_R) return init_lv.peak <= target_R;

    // Build exact DAG adjacency (deduplicated operand edges for rem_uses & in_deg!)
    std::vector<std::vector<int>> children(static_cast<size_t>(tot));
    std::vector<int> base_in_deg(static_cast<size_t>(n), 0);
    std::vector<int> base_rem_uses(static_cast<size_t>(tot), 0);
    for (int t = 0; t < n; ++t) {
        int u = S + t;
        int a = init_seq[t].id_a;
        int b = init_seq[t].id_b;
        if (a >= 0 && a < tot) {
            children[a].push_back(t);
            ++base_rem_uses[a];
            if (a >= S) ++base_in_deg[t];
        }
        if (b >= 0 && b < tot && b != a) {
            children[b].push_back(t);
            ++base_rem_uses[b];
            if (b >= S) ++base_in_deg[t];
        }
        (void)u;
    }

    int init_live_starts = 0;
    for (int i = 0; i < S; ++i) {
        if (base_rem_uses[i] > 0) ++init_live_starts;
    }

    // Compute forward depth & Sethi-Ullman (Ershov) register demand + reverse height
    std::vector<int> fwd_depth(static_cast<size_t>(tot), 0);
    std::vector<int> ershov(static_cast<size_t>(tot), 1);
    for (int t = 0; t < n; ++t) {
        int a = init_seq[t].id_a;
        int b = init_seq[t].id_b;
        int da = (a >= 0 && a < tot) ? fwd_depth[a] : 0;
        int db = (b >= 0 && b < tot) ? fwd_depth[b] : 0;
        fwd_depth[S + t] = 1 + std::max(da, db);
        int ea = (a >= 0 && a < tot) ? ershov[a] : 1;
        int eb = (b >= 0 && b < tot) ? ershov[b] : 1;
        ershov[S + t] = (ea == eb) ? (ea + 1) : std::max(ea, eb);
    }
    std::vector<int> rev_height(static_cast<size_t>(n), 0);
    for (int t = n - 1; t >= 0; --t) {
        int h = 0;
        for (int ch : children[S + t]) {
            if (rev_height[ch] + 1 > h) h = rev_height[ch] + 1;
        }
        rev_height[t] = h;
    }

    // Materialize a topological op-index order (0..n-1) into a remapped SsaOp sequence
    auto build_order_seq = [&](const std::vector<int>& order, std::vector<SsaOp>& seq_out) {
        std::vector<int> remap(static_cast<size_t>(tot), -1);
        for (int i = 0; i < S; ++i) remap[i] = i;
        seq_out.clear();
        seq_out.reserve(static_cast<size_t>(n));
        for (int pos = 0; pos < n; ++pos) {
            int orig_t = order[pos];
            remap[S + orig_t] = S + pos;
            int fa = remap[init_seq[orig_t].id_a];
            int fb = remap[init_seq[orig_t].id_b];
            seq_out.push_back(SsaOp{init_seq[orig_t].op, fa, fb, init_seq[orig_t].val});
        }
    };

    auto consider_order = [&](const std::vector<int>& order) -> bool {
        if (static_cast<int>(order.size()) != n) return false;
        std::vector<SsaOp> cand;
        build_order_seq(order, cand);
        auto lv = compute_ssa_liveness(S, target_R, cand);
        if (lv.peak < out_best_peak || (lv.peak == out_best_peak && lv.over_sum < out_best_over)) {
            out_best_peak = lv.peak;
            out_best_over = lv.over_sum;
            out_best_seq = std::move(cand);
        }
        return lv.peak <= target_R;
    };

    // Part 1: 12 diverse fast O(n * |ready|) priority min-live topological schedules
    std::vector<int> in_deg(static_cast<size_t>(n));
    std::vector<int> rem_uses(static_cast<size_t>(tot));
    std::vector<int> birth_pos(static_cast<size_t>(tot));
    std::vector<int> ready;
    ready.reserve(static_cast<size_t>(n));
    std::vector<int> order;
    order.reserve(static_cast<size_t>(n));

    for (int mode = 0; mode < 12; ++mode) {
        in_deg = base_in_deg;
        rem_uses = base_rem_uses;
        birth_pos.assign(static_cast<size_t>(tot), -1);
        ready.clear();
        order.clear();
        for (int t = 0; t < n; ++t) {
            if (in_deg[t] == 0) ready.push_back(t);
        }
        int cur_live = init_live_starts;
        uint64_t rng_s = splitmix64(seed ^ (static_cast<uint64_t>(mode + 1) * 0x9e3779b97f4a7c15ULL));

        for (int step = 0; step < n && !ready.empty(); ++step) {
            int best_ri = 0;
            int64_t best_key = std::numeric_limits<int64_t>::max();

            for (int ri = 0; ri < static_cast<int>(ready.size()); ++ri) {
                int t = ready[ri];
                int a = init_seq[t].id_a;
                int b = init_seq[t].id_b;
                int freed = (rem_uses[a] == 1 ? 1 : 0) + ((b != a && rem_uses[b] == 1) ? 1 : 0);
                int is_leaf = (base_rem_uses[S + t] == 0) ? 1 : 0;
                int step_w = (freed == 0) ? (cur_live + 1) : cur_live;
                int delta = (is_leaf ? 0 : 1) - freed;
                int max_op_rem = std::max(rem_uses[a], rem_uses[b]);
                int sum_op_rem = rem_uses[a] + (b != a ? rem_uses[b] : 0);
                int max_birth = std::max(birth_pos[a], birth_pos[b]);

                // Primary: avoid exceeding target_R (or current best_peak), then minimize delta
                int over_pen = (step_w > target_R) ? (step_w - target_R) * 100 : 0;
                int64_t k = static_cast<int64_t>(over_pen + delta * 16 - freed * 4 - is_leaf * 3) * 100000LL;

                int64_t tie = 0;
                switch (mode % 6) {
                    case 0: // Drain nearly-dead operands + finish shallow fanout cones first
                        tie = static_cast<int64_t>(base_rem_uses[S + t]) * 400 + sum_op_rem * 40 + rev_height[t] * 10;
                        break;
                    case 1: // Schedule-preserving min-live
                        tie = static_cast<int64_t>(t) * 10;
                        break;
                    case 2: // Sethi-Ullman (heavy Ershov first when live low, drain when live high)
                        tie = (cur_live >= target_R - 4)
                            ? (static_cast<int64_t>(max_op_rem) * 300 + rev_height[t] * 20)
                            : (-static_cast<int64_t>(ershov[S + t]) * 300 + t);
                        break;
                    case 3: // Strict min operand remaining uses (closes open live intervals fast!)
                        tie = static_cast<int64_t>(max_op_rem) * 500 + sum_op_rem * 80 + base_rem_uses[S + t] * 30;
                        break;
                    case 4: // LIFO locality (consume most recently born operands immediately!)
                        tie = -static_cast<int64_t>(max_birth) * 200 + sum_op_rem * 40;
                        break;
                    default: // Deep-cone first (finish highest fwd_depth / lowest rev_height!)
                        tie = static_cast<int64_t>(rev_height[t]) * 300 - fwd_depth[S + t] * 50 + sum_op_rem * 20;
                        break;
                }
                if (mode >= 6) {
                    rng_s = splitmix64(rng_s);
                    tie += static_cast<int64_t>(rng_s & 0x7FFULL);
                }
                k += tie;
                if (k < best_key) {
                    best_key = k;
                    best_ri = ri;
                }
            }

            int pick = ready[best_ri];
            ready[best_ri] = ready.back();
            ready.pop_back();
            order.push_back(pick);
            birth_pos[S + pick] = step;

            int a = init_seq[pick].id_a;
            int b = init_seq[pick].id_b;
            int freed = 0;
            if (--rem_uses[a] == 0) ++freed;
            if (b != a && --rem_uses[b] == 0) ++freed;
            cur_live = cur_live - freed + (base_rem_uses[S + pick] > 0 ? 1 : 0);

            for (int ch : children[S + pick]) {
                if (--in_deg[ch] == 0) ready.push_back(ch);
            }
        }

        if (consider_order(order)) return true;
    }

    // Part 2: Bounded Forward Min-Live Topological Beam Search (finds non-greedy cone interleavings!)
    if (beam_width >= 2 && n <= 420) {
        const int bw = std::min(beam_width, 32);
        struct BeamState {
            std::vector<int> order;
            std::vector<int> in_deg;
            std::vector<int> rem_uses;
            std::vector<int> ready;
            int cur_live = 0;
            int peak = 0;
            int over_sum = 0;
            uint64_t state_hash = 0;
        };

        BeamState root;
        root.order.reserve(static_cast<size_t>(n));
        root.in_deg = base_in_deg;
        root.rem_uses = base_rem_uses;
        for (int t = 0; t < n; ++t) {
            if (root.in_deg[t] == 0) root.ready.push_back(t);
        }
        root.cur_live = init_live_starts;
        root.peak = init_live_starts;
        root.over_sum = std::max(0, init_live_starts - target_R);
        root.state_hash = 0x517cc1b727220a95ULL;

        std::vector<BeamState> beam;
        beam.push_back(std::move(root));

        std::vector<uint64_t> op_zobrist(static_cast<size_t>(n));
        for (int t = 0; t < n; ++t) {
            op_zobrist[t] = splitmix64(0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(t + 1));
        }

        for (int step = 0; step < n && !beam.empty(); ++step) {
            struct NextCand {
                int parent_idx;
                int ready_pos;
                int pick;
                int next_peak;
                int next_over;
                int next_live;
                int drain_score;
                uint64_t next_hash;
            };
            std::vector<NextCand> next_cands;
            next_cands.reserve(beam.size() * 4);

            for (int bi = 0; bi < static_cast<int>(beam.size()); ++bi) {
                const auto& st = beam[bi];
                if (st.ready.empty()) continue;
                // Rank ready ops inside this beam state and branch on top 4
                struct RScore { int sc; int rpos; int pick; int npk; int nover; int nlive; int drain; };
                std::vector<RScore> rlist;
                rlist.reserve(st.ready.size());
                for (int ri = 0; ri < static_cast<int>(st.ready.size()); ++ri) {
                    int t = st.ready[ri];
                    int a = init_seq[t].id_a;
                    int b = init_seq[t].id_b;
                    int freed = (st.rem_uses[a] == 1 ? 1 : 0) + ((b != a && st.rem_uses[b] == 1) ? 1 : 0);
                    int is_leaf = (base_rem_uses[S + t] == 0) ? 1 : 0;
                    int step_w = (freed == 0) ? (st.cur_live + 1) : st.cur_live;
                    int nlive = st.cur_live - freed + (is_leaf ? 0 : 1);
                    int npk = std::max(st.peak, step_w);
                    int nover = st.over_sum + std::max(0, step_w - target_R);
                    int sum_rem = st.rem_uses[a] + (b != a ? st.rem_uses[b] : 0);
                    int drain = sum_rem * 8 + base_rem_uses[S + t] * 4 + rev_height[t];
                    int sc = (npk * 1000) + (nlive * 32) + drain;
                    rlist.push_back(RScore{sc, ri, t, npk, nover, nlive, drain});
                }
                int k_branch = std::min<int>(4, static_cast<int>(rlist.size()));
                std::partial_sort(rlist.begin(), rlist.begin() + k_branch, rlist.end(),
                                  [](const RScore& x, const RScore& y) { return x.sc < y.sc; });

                // If there is a strictly live-reducing op (nlive < st.cur_live), branch <= 2 to save beam diversity!
                if (rlist[0].nlive < st.cur_live && k_branch > 2) k_branch = 2;

                for (int k = 0; k < k_branch; ++k) {
                    const auto& r = rlist[k];
                    // Prune states already worse than current best_peak + 1
                    if (r.npk > out_best_peak + 1) continue;
                    next_cands.push_back(NextCand{
                        bi, r.rpos, r.pick, r.npk, r.nover, r.nlive, r.drain,
                        st.state_hash ^ op_zobrist[r.pick]});
                }
            }

            if (next_cands.empty()) break;
            std::sort(next_cands.begin(), next_cands.end(), [](const NextCand& a, const NextCand& b) {
                if (a.next_peak != b.next_peak) return a.next_peak < b.next_peak;
                if (a.next_over != b.next_over) return a.next_over < b.next_over;
                if (a.next_live != b.next_live) return a.next_live < b.next_live;
                return a.drain_score < b.drain_score;
            });

            std::vector<BeamState> next_beam;
            next_beam.reserve(static_cast<size_t>(bw));
            std::unordered_set<uint64_t> seen_h;
            for (const auto& nc : next_cands) {
                if (!seen_h.insert(nc.next_hash).second) continue;
                BeamState ns = beam[nc.parent_idx];
                ns.order.push_back(nc.pick);
                ns.ready[nc.ready_pos] = ns.ready.back();
                ns.ready.pop_back();
                int a = init_seq[nc.pick].id_a;
                int b = init_seq[nc.pick].id_b;
                --ns.rem_uses[a];
                if (b != a) --ns.rem_uses[b];
                for (int ch : children[S + nc.pick]) {
                    if (--ns.in_deg[ch] == 0) ns.ready.push_back(ch);
                }
                ns.cur_live = nc.next_live;
                ns.peak = nc.next_peak;
                ns.over_sum = nc.next_over;
                ns.state_hash = nc.next_hash;
                next_beam.push_back(std::move(ns));
                if (static_cast<int>(next_beam.size()) >= bw) break;
            }
            beam.swap(next_beam);
        }

        for (const auto& st : beam) {
            if (consider_order(st.order)) return true;
        }
    }

    return out_best_peak <= target_R;
}

// Unified Soft-Reg-Cap (<=54) Rescue Pipeline:
//   Stage 4A: 0-remat Beam/Priority Topological Min-Live Re-Scheduler
//   Stage 4B: Cheap-Node (cost <= 2) Belady Rematerializer + post-remat Min-Live Re-Schedule
//   Stage 4C: reg_sched::schedule_fixed_dag Thorough fallback on the compressed DAG
inline bool try_soft_reg_cap_reschedule(
    const santa2026::Puzzle& puzzle,
    const std::vector<SsaOp>& inf_seq,
    int init_peak,
    int max_remat,
    int max_final_len,
    uint64_t seed,
    const SoftRegCapConfig& cfg,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak,
    int& out_remats_used,
    SoftRegCapResult* out_res = nullptr) {
    out_remats_used = 0;
    SoftRegCapResult res{};
    res.init_peak = init_peak;

    const int S = static_cast<int>(puzzle.starting_values.size());
    const int R = puzzle.registers;
    const int eff_cap = cfg.enable ? std::max(R + 1, cfg.soft_cap) : (R + 12);
    if (inf_seq.empty() || init_peak > eff_cap || static_cast<int>(inf_seq.size()) > max_final_len) {
        if (out_res) *out_res = res;
        return false;
    }

    res.attempted = true;
    std::vector<SsaOp> cur_seq = inf_seq;
    int cur_peak = init_peak;
    int cur_over = 999999;

    // Stage 4A: 0-remat Beam/Priority Topological Min-Live Re-Scheduler
    if (cfg.enable) {
        std::vector<SsaOp> best_topo;
        int topo_pk = init_peak;
        int topo_over = 999999;
        if (reschedule_ssa_min_live(S, R, inf_seq, cfg.beam_width, seed, best_topo, topo_pk, topo_over)) {
            if (alloc_ssa_linear_scan(puzzle, best_topo, out_prog, out_peak)) {
                out_remats_used = 0;
                res.succeeded = true;
                res.rescue_kind = 1;  // topo_beam 0-remat win!
                res.final_peak = out_peak;
                if (out_res) *out_res = res;
                return true;
            }
        }
        if (topo_pk < cur_peak || (topo_pk == cur_peak && topo_over < cur_over)) {
            cur_seq = std::move(best_topo);
            cur_peak = topo_pk;
            cur_over = topo_over;
        }
    }

    // Stage 4B: Cheap-Node (cost <= 2) Belady Rematerialization on the min-live DAG
    if (max_remat > 0 && static_cast<int>(cur_seq.size()) < max_final_len) {
        if (try_belady_remat_rescue(puzzle, cur_seq, max_remat, max_final_len,
                                    out_prog, out_peak, out_remats_used)) {
            res.succeeded = true;
            res.rescue_kind = 2;  // cheap_remat win!
            res.final_peak = out_peak;
            if (out_res) *out_res = res;
            return true;
        }
    }

    // Stage 4B+: Coupled 1-op cheap-node remat + topological min-live re-schedule!
    // Even if a 1-op remat only drops peak from 51 -> 49, re-scheduling the rematerialized DAG can hit <= 48!
    if (cfg.enable && max_remat >= 1 && static_cast<int>(cur_seq.size()) + 1 <= max_final_len && cur_peak <= R + 4) {
        const int n = static_cast<int>(cur_seq.size());
        const int tot = S + n;
        auto cur_lv = compute_ssa_liveness(S, R, cur_seq);
        int t_pk = 0;
        for (int t = 1; t < n; ++t) if (cur_lv.live_at[t] > cur_lv.live_at[t_pk]) t_pk = t;

        int tried_u = 0;
        for (int u = S; u < tot && tried_u < 16; ++u) {
            if (cur_lv.birth[u] >= t_pk || cur_lv.death[u] <= t_pk) continue;
            int t_late = n;
            for (int t = t_pk + 1; t < n; ++t) {
                if (cur_seq[t].id_a == u || cur_seq[t].id_b == u) { t_late = t; break; }
            }
            if (t_late >= n) continue;
            const auto& orig = cur_seq[u - S];
            // Only remat cheap nodes whose operands are already born before t_late (and not u itself)
            if (orig.id_a >= S + t_late || orig.id_b >= S + t_late || orig.id_a == u || orig.id_b == u) continue;
            ++tried_u;

            std::vector<SsaOp> trial;
            trial.reserve(static_cast<size_t>(n + 1));
            int new_u_id = S + t_late;
            for (int t = 0; t < t_late; ++t) trial.push_back(cur_seq[t]);
            trial.push_back(SsaOp{orig.op, orig.id_a, orig.id_b, orig.val});
            for (int t = t_late; t < n; ++t) {
                SsaOp op = cur_seq[t];
                auto fix_id = [&](int id) -> int {
                    if (id == u) return new_u_id;
                    if (id >= S + t_late) return id + 1;
                    return id;
                };
                op.id_a = fix_id(op.id_a);
                op.id_b = fix_id(op.id_b);
                trial.push_back(op);
            }
            std::vector<SsaOp> resched;
            int rpk = 999, rover = 999999;
            if (reschedule_ssa_min_live(S, R, trial, std::min(12, cfg.beam_width), seed ^ static_cast<uint64_t>(u),
                                        resched, rpk, rover)) {
                if (alloc_ssa_linear_scan(puzzle, resched, out_prog, out_peak)) {
                    out_remats_used = 1;
                    res.succeeded = true;
                    res.rescue_kind = 2;
                    res.final_peak = out_peak;
                    if (out_res) *out_res = res;
                    return true;
                }
            }
        }
    }

    // Stage 4C: Thorough reg_sched::schedule_fixed_dag fallback on the already-compressed DAG
    if (cfg.allow_reg_sched_fallback && static_cast<int>(cur_seq.size()) <= max_final_len) {
        auto spec = to_sched_spec(puzzle);
        auto fd = ssa_to_fixed_dag(puzzle, cur_seq);
        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Thorough;
        opts.target_registers = R;
        opts.early_stop_at_target = true;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = false;
        opts.max_recomputations = std::max(0, std::min(max_remat, max_final_len - static_cast<int>(cur_seq.size())));
        opts.time_budget_ms = 55.0;
        opts.seed = seed;
        opts.verify = true;
        auto fr = reg_sched::schedule_fixed_dag(spec, fd, opts);
        if (fr.feasible && fr.verified && static_cast<int>(fr.program.size()) <= max_final_len) {
            auto cand = from_sched_program(fr.program);
            auto vr = santa2026::verify_program(puzzle, cand, false);
            if (vr.valid) {
                out_prog = std::move(cand);
                out_peak = vr.peak_live_regs;
                out_remats_used = fr.num_recomputations;
                res.succeeded = true;
                res.rescue_kind = 3;
                res.final_peak = out_peak;
                if (out_res) *out_res = res;
                return true;
            }
        }
    }

    if (out_res) *out_res = res;
    return false;
}
// Generalized multi-target SSA-preserving splice scheduler:
// Removes replaced_targets' exclusive cone from base_prog, splices new_vals_ordered into
// candidate insertion points (earliest-legal step, orig_step, lowest-pressure valleys, tail),
// and runs bounded Belady remat rescue + reg_sched fallback if needed!
inline bool try_splice_new_vals_multi(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& base_prog,
    const std::vector<uint64_t>& replaced_targets,
    const std::vector<uint64_t>& new_vals_ordered,
    int max_remat,
    int max_final_len,
    uint64_t seed,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak,
    int& out_remats_used,
    bool allow_thorough_fallback = false,
    const SoftRegCapConfig* soft_cfg = nullptr,
    SoftRegCapResult* soft_res = nullptr) {
    out_remats_used = 0;
    const int S = static_cast<int>(puzzle.starting_values.size());
    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    std::vector<SsaOp> full_seq;
    std::vector<uint64_t> full_vals;
    if (!lift_program_to_ssa(puzzle, base_prog, full_seq, full_vals)) return false;
    const int nF = static_cast<int>(full_seq.size());

    std::unordered_set<uint64_t> strip_set(replaced_targets.begin(), replaced_targets.end());
    std::unordered_set<uint64_t> other_targets;
    for (int64_t t : puzzle.targets) {
        uint64_t tv = static_cast<uint64_t>(t);
        if (!strip_set.count(tv)) other_targets.insert(tv);
    }
    for (int i = 0; i < S; ++i) other_targets.erase(full_vals[i]);

    std::vector<uint8_t> keep_op(static_cast<size_t>(nF), 0);
    int orig_step = -1;
    for (int t = 0; t < nF; ++t) {
        if (!replaced_targets.empty() && full_seq[t].val == replaced_targets[0] && orig_step < 0) orig_step = t;
        if (other_targets.erase(full_seq[t].val) > 0) keep_op[t] = 1;
    }
    for (int t = nF - 1; t >= 0; --t) {
        if (!keep_op[t]) continue;
        if (full_seq[t].id_a >= S) keep_op[full_seq[t].id_a - S] = 1;
        if (full_seq[t].id_b >= S) keep_op[full_seq[t].id_b - S] = 1;
    }

    // Build kept SSA sequence
    std::vector<int> remap(static_cast<size_t>(S + nF), -1);
    for (int i = 0; i < S; ++i) remap[i] = i;
    std::vector<SsaOp> kept_seq;
    int mapped_orig = -1;
    for (int t = 0; t < nF; ++t) {
        if (t == orig_step) mapped_orig = static_cast<int>(kept_seq.size());
        if (!keep_op[t]) continue;
        int nid = S + static_cast<int>(kept_seq.size());
        remap[S + t] = nid;
        kept_seq.push_back(SsaOp{full_seq[t].op, remap[full_seq[t].id_a], remap[full_seq[t].id_b], full_seq[t].val});
    }
    const int nB = static_cast<int>(kept_seq.size());
    if (mapped_orig < 0) mapped_orig = nB;

    // Filter new_vals_ordered to values not already in kept_seq/starts
    std::unordered_map<uint64_t, int> val_birth_id;
    std::unordered_map<uint64_t, int> val_birth_step;
    for (int i = 0; i < S; ++i) {
        val_birth_id[full_vals[i]] = i;
        val_birth_step[full_vals[i]] = -1;
    }
    for (int t = 0; t < nB; ++t) {
        if (!val_birth_id.count(kept_seq[t].val)) {
            val_birth_id[kept_seq[t].val] = S + t;
            val_birth_step[kept_seq[t].val] = t;
        }
    }

    std::vector<uint64_t> missing;
    std::unordered_set<uint64_t> missing_set;
    for (uint64_t v : new_vals_ordered) {
        if (!val_birth_id.count(v) && missing_set.insert(v).second) {
            missing.push_back(v);
        }
    }
    if (nB + static_cast<int>(missing.size()) > max_final_len) return false;

    // Find earliest legal insertion step by tracing recipe operands at tail first
    int earliest_legal = 0;
    {
        std::unordered_map<uint64_t, int> avail_step = val_birth_step;
        for (uint64_t v : missing) {
            if (avail_step.count(v)) continue;
            int best_s = nB;
            if (v == 1ULL) {
                best_s = 0;
            } else {
                for (const auto& kv : avail_step) {
                    uint64_t a = kv.first;
                    int sa = kv.second;
                    auto chk = [&](uint64_t b) {
                        auto it = avail_step.find(b);
                        if (it != avail_step.end()) {
                            int s = std::max(sa, it->second) + 1;
                            if (s < best_s) best_s = s;
                        }
                    };
                    if (v > a) chk(v - a);
                    if (v <= L - a) chk(v + a);
                    if (a > v) chk(a - v);
                    if (a >= 2ULL && (v % a) == 0ULL) chk(v / a);
                    uint64_t va = 0ULL;
                    if (a >= 2ULL && mul_le_limit(v, a, L, va)) chk(va);
                }
            }
            if (best_s > earliest_legal) earliest_legal = best_s;
            avail_step[v] = -1;
        }
        earliest_legal = std::clamp(earliest_legal, 0, nB);
    }

    auto build_spliced_at = [&](int ins_step, std::vector<SsaOp>& out_seq) -> bool {
        std::unordered_map<uint64_t, int> avail_id;
        for (int i = 0; i < S; ++i) avail_id[full_vals[i]] = i;
        for (int t = 0; t < ins_step; ++t) avail_id[kept_seq[t].val] = S + t;

        std::vector<SsaOp> patch;
        patch.reserve(missing.size());
        for (uint64_t v : missing) {
            if (avail_id.count(v)) continue;
            bool found = false;
            SsaOp op{'+', 0, 0, v};
            if (v == 1ULL && !avail_id.empty()) {
                int any_id = avail_id.begin()->second;
                op = SsaOp{'/', any_id, any_id, 1ULL};
                found = true;
            } else {
                for (const auto& kv : avail_id) {
                    uint64_t a = kv.first;
                    int ida = kv.second;
                    if (v > a) {
                        auto it = avail_id.find(v - a);
                        if (it != avail_id.end()) { op = SsaOp{'+', ida, it->second, v}; found = true; break; }
                    }
                    if (v <= L - a) {
                        auto it = avail_id.find(v + a);
                        if (it != avail_id.end()) { op = SsaOp{'-', it->second, ida, v}; found = true; break; }
                    }
                    if (a > v) {
                        auto it = avail_id.find(a - v);
                        if (it != avail_id.end()) { op = SsaOp{'-', ida, it->second, v}; found = true; break; }
                    }
                    if (a >= 2ULL && (v % a) == 0ULL) {
                        auto it = avail_id.find(v / a);
                        if (it != avail_id.end()) { op = SsaOp{'*', ida, it->second, v}; found = true; break; }
                    }
                    uint64_t va = 0ULL;
                    if (a >= 2ULL && mul_le_limit(v, a, L, va)) {
                        auto it = avail_id.find(va);
                        if (it != avail_id.end()) { op = SsaOp{'/', it->second, ida, v}; found = true; break; }
                    }
                }
            }
            if (!found) return false;
            int nid = S + ins_step + static_cast<int>(patch.size());
            patch.push_back(op);
            avail_id[v] = nid;
        }

        const int shift = static_cast<int>(patch.size());
        out_seq.clear();
        out_seq.reserve(static_cast<size_t>(nB + shift));
        for (int t = 0; t < ins_step; ++t) out_seq.push_back(kept_seq[t]);
        for (const auto& p : patch) out_seq.push_back(p);
        for (int t = ins_step; t < nB; ++t) {
            SsaOp op = kept_seq[t];
            if (op.id_a >= S + ins_step) op.id_a += shift;
            if (op.id_b >= S + ins_step) op.id_b += shift;
            out_seq.push_back(op);
        }
        return true;
    };

    // Candidate insertion positions: earliest_legal, orig_step, tail (nB), plus lowest-liveness valleys >= earliest_legal!
    auto kept_lv = compute_ssa_liveness(S, R, kept_seq);
    std::vector<int> ins_positions;
    auto push_pos = [&](int p) {
        p = std::clamp(p, 0, nB);
        for (int x : ins_positions) if (x == p) return;
        ins_positions.push_back(p);
    };
    push_pos(earliest_legal);
    if (mapped_orig >= earliest_legal && mapped_orig < nB) push_pos(mapped_orig);
    push_pos(nB);
    if (nB > earliest_legal + 2) {
        std::vector<std::pair<int, int>> valleys;
        for (int t = std::max(1, earliest_legal); t < nB; ++t) {
            valleys.push_back({kept_lv.live_at[t], t});
        }
        std::sort(valleys.begin(), valleys.end());
        for (const auto& vp : valleys) {
            bool far = true;
            for (int p : ins_positions) {
                if (std::abs(p - vp.second) < 3) { far = false; break; }
            }
            if (far) {
                ins_positions.push_back(vp.second);
                if (ins_positions.size() >= 10) break;
            }
        }
    }

    bool any_ok = false;
    int best_pk = 999;
    int best_at_pk = 999999;
    int best_near_pk = 999999;
    std::vector<santa2026::Instruction> best_p;

    std::vector<SsaOp> best_inf_seq;
    int best_inf_pk = 999;
    int best_inf_over = 999999;

    for (int pos : ins_positions) {
        std::vector<SsaOp> cand_seq;
        if (!build_spliced_at(pos, cand_seq)) continue;
        if (static_cast<int>(cand_seq.size()) > max_final_len) continue;
        auto lv = compute_ssa_liveness(S, R, cand_seq);
        if (lv.peak <= R) {
            std::vector<santa2026::Instruction> cp;
            int cpk = 999;
            if (alloc_ssa_linear_scan(puzzle, cand_seq, cp, cpk)) {
                bool better = !any_ok || cp.size() < best_p.size() ||
                              (cp.size() == best_p.size() &&
                               (cpk < best_pk ||
                                (cpk == best_pk && lv.at_peak_steps < best_at_pk) ||
                                (cpk == best_pk && lv.at_peak_steps == best_at_pk && lv.near_peak_steps < best_near_pk)));
                if (better) {
                    any_ok = true;
                    best_pk = cpk;
                    best_at_pk = lv.at_peak_steps;
                    best_near_pk = lv.near_peak_steps;
                    best_p = std::move(cp);
                }
            }
        } else if (lv.peak < best_inf_pk || (lv.peak == best_inf_pk && lv.over_sum < best_inf_over)) {
            best_inf_pk = lv.peak;
            best_inf_over = lv.over_sum;
            best_inf_seq = std::move(cand_seq);
        }
    }

    if (any_ok) {
        out_prog = std::move(best_p);
        out_peak = best_pk;
        out_remats_used = 0;
        return true;
    }

    // v4 Upgrade 4: Soft-Reg-Cap (<=54) Beam/Priority Min-Live Re-Scheduler + Cheap-Node Remat + reg_sched!
    if (!best_inf_seq.empty()) {
        SoftRegCapConfig eff_cfg = soft_cfg ? *soft_cfg : SoftRegCapConfig{false, R + 6, 16, allow_thorough_fallback};
        eff_cfg.allow_reg_sched_fallback = allow_thorough_fallback;
        if (eff_cfg.enable && best_inf_pk <= eff_cfg.soft_cap) {
            if (try_soft_reg_cap_reschedule(
                    puzzle, best_inf_seq, best_inf_pk, max_remat, max_final_len,
                    seed, eff_cfg, out_prog, out_peak, out_remats_used, soft_res)) {
                return true;
            }
            return false;
        }
        // Legacy fallback when soft_reg_cap is disabled or peak > soft_cap
        if (max_remat > 0 && best_inf_pk <= R + 12) {
            if (try_belady_remat_rescue(puzzle, best_inf_seq, max_remat, max_final_len,
                                        out_prog, out_peak, out_remats_used)) {
                return true;
            }
        }
        if (allow_thorough_fallback && best_inf_pk <= R + 14 &&
            static_cast<int>(best_inf_seq.size()) <= max_final_len) {
            auto spec = to_sched_spec(puzzle);
            auto fd = ssa_to_fixed_dag(puzzle, best_inf_seq);
            reg_sched::ScheduleOptions opts;
            opts.mode = reg_sched::Mode::Thorough;
            opts.target_registers = R;
            opts.early_stop_at_target = true;
            opts.prune_dead_nodes = true;
            opts.minimize_peak_strictly = false;
            opts.max_recomputations = std::max(0, std::min(max_remat, max_final_len - static_cast<int>(best_inf_seq.size())));
            opts.time_budget_ms = 55.0;
            opts.seed = seed;
            opts.verify = true;
            auto fr = reg_sched::schedule_fixed_dag(spec, fd, opts);
            if (fr.feasible && fr.verified && static_cast<int>(fr.program.size()) <= max_final_len) {
                auto cand = from_sched_program(fr.program);
                auto vr = santa2026::verify_program(puzzle, cand, false);
                if (vr.valid) {
                    out_prog = std::move(cand);
                    out_peak = vr.peak_live_regs;
                    out_remats_used = fr.num_recomputations;
                    return true;
                }
            }
        }
    }
    return false;
}

// 1- or 2-target convenience wrapper
inline bool try_splice_new_vals(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& base_prog,
    uint64_t replaced_target1,
    uint64_t replaced_target2,
    const std::vector<uint64_t>& new_vals_ordered,
    int max_remat,
    int max_final_len,
    uint64_t seed,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak,
    int& out_remats_used,
    bool allow_thorough_fallback = false,
    const SoftRegCapConfig* soft_cfg = nullptr,
    SoftRegCapResult* soft_res = nullptr) {
    std::vector<uint64_t> rep{replaced_target1};
    if (replaced_target2 != 0ULL && replaced_target2 != replaced_target1) rep.push_back(replaced_target2);
    return try_splice_new_vals_multi(
        puzzle, base_prog, rep, new_vals_ordered,
        max_remat, max_final_len, seed, out_prog, out_peak, out_remats_used,
        allow_thorough_fallback, soft_cfg, soft_res);
}

// Schedule a complete value set via reg_sched (Fast then optional Thorough).
inline bool schedule_value_set_48(
    const santa2026::Puzzle& puzzle,
    const std::vector<uint64_t>& value_set,
    uint64_t seed,
    bool thorough,
    int max_recomp,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak) {
    auto spec = to_sched_spec(puzzle);
    reg_sched::ScheduleOptions opts;
    opts.mode = thorough ? reg_sched::Mode::Thorough : reg_sched::Mode::Fast;
    opts.target_registers = puzzle.registers;
    opts.early_stop_at_target = true;
    opts.allow_cross_recipes = true;
    opts.prune_dead_nodes = true;
    opts.minimize_peak_strictly = false;
    opts.max_recomputations = max_recomp;
    opts.time_budget_ms = thorough ? 120.0 : 20.0;
    opts.seed = seed;
    opts.verify = true;

    auto sr = reg_sched::schedule_value_set(spec, value_set, opts);
    if (sr.feasible && sr.verified) {
        auto cand = from_sched_program(sr.program);
        auto vr = santa2026::verify_program(puzzle, cand, false);
        if (vr.valid) {
            out_prog = std::move(cand);
            out_peak = vr.peak_live_regs;
            return true;
        }
    }
    return false;
}

// ============================================================================
// v3 Upgrade 1 & 2: Dominator-Exact Internal Shared-Backbone Cut Analysis
// and Acyclic SSA Cut Splicing (unified engine for Pass E1 and Pass E2!)
// ============================================================================

struct InternalCutInfo {
    std::vector<int> cut_nodes;            // SSA node ids in C (each in [S, S + n))
    std::vector<uint64_t> cut_vals;        // val(c) for each c in C
    int hub_node = -1;                     // For E2: stripped internal hub u; for E1: cut_nodes[0]
    int excl_ops = 0;                      // |ExclAnc(C)| (exact ops freed by stripping ExclAnc(C))
    int downstream_targets = 0;            // distinct puzzle targets reachable from C
    int first_consumer_step = 0;           // earliest step in full_seq reading any c in C (outside C)
    std::vector<uint64_t> k_safe_sorted;   // unique values in SafeNodes(C) = starts U (Kept \ Reach(C))
    std::vector<uint64_t> k_prefix_sorted; // unique values in SafeNodes(C) born before first_consumer_step
};

// Internal helper: compute exact target root SSA nodes (one per distinct non-start target).
inline void find_target_root_nodes(
    const santa2026::Puzzle& puzzle,
    const std::vector<SsaOp>& seq,
    const std::vector<uint64_t>& nvals,
    std::vector<int>& out_t_roots,
    std::vector<uint8_t>& out_is_t_root) {
    const int S = static_cast<int>(puzzle.starting_values.size());
    const int n = static_cast<int>(seq.size());
    const int tot = S + n;
    out_t_roots.clear();
    out_is_t_root.assign(static_cast<size_t>(tot), 0);

    std::unordered_set<uint64_t> rem_targets;
    for (int64_t t : puzzle.targets) rem_targets.insert(static_cast<uint64_t>(t));
    for (int i = 0; i < S; ++i) rem_targets.erase(nvals[i]);

    for (int t = 0; t < n; ++t) {
        if (rem_targets.erase(seq[t].val) > 0) {
            int nid = S + t;
            out_t_roots.push_back(nid);
            out_is_t_root[nid] = 1;
        }
    }
}

// Compute exact dominator/reachability cut cone for an arbitrary set of internal SSA op nodes C:
//   Reach(C)      = forward reachability from C (including C)
//   NeededNo(C)   = backward reachability from T_roots \ C blocking all c in C
//   ExclAnc(C)    = {x in [S, tot) : !NeededNo(C)[x]}  (contains C, zero external targets!)
//   SafeNodes(C)  = {0..S-1} U {x in [S, tot) : NeededNo(C)[x] && !Reach(C)[x]}
inline bool compute_internal_cut_cone_from_ssa(
    const santa2026::Puzzle& puzzle,
    const std::vector<SsaOp>& seq,
    const std::vector<uint64_t>& nvals,
    const std::vector<int>& t_roots,
    const std::vector<std::vector<int>>& children,
    const std::vector<int>& cut_nodes_in,
    InternalCutInfo& out_info) {
    out_info = InternalCutInfo{};
    const int S = static_cast<int>(puzzle.starting_values.size());
    const int n = static_cast<int>(seq.size());
    const int tot = S + n;
    if (cut_nodes_in.empty() || n == 0) return false;

    std::vector<uint8_t> in_cut(static_cast<size_t>(tot), 0);
    for (int c : cut_nodes_in) {
        if (c < S || c >= tot) return false;
        if (!in_cut[c]) {
            in_cut[c] = 1;
            out_info.cut_nodes.push_back(c);
            out_info.cut_vals.push_back(nvals[c]);
        }
    }
    if (out_info.cut_nodes.empty()) return false;
    out_info.hub_node = out_info.cut_nodes[0];

    // 1. Forward BFS: Reach(C)
    std::vector<uint8_t> reach(static_cast<size_t>(tot), 0);
    std::vector<int> st = out_info.cut_nodes;
    for (int c : out_info.cut_nodes) reach[c] = 1;
    while (!st.empty()) {
        int x = st.back();
        st.pop_back();
        for (int ch : children[x]) {
            if (!reach[ch]) {
                reach[ch] = 1;
                st.push_back(ch);
            }
        }
    }

    int dt = 0;
    for (int tr : t_roots) {
        if (reach[tr]) ++dt;
    }
    out_info.downstream_targets = dt;

    // 2. Backward target reachability blocking C: NeededWithout(C)
    std::vector<uint8_t> needed(static_cast<size_t>(tot), 0);
    for (int tr : t_roots) {
        if (!in_cut[tr]) needed[tr] = 1;
    }
    for (int t = n - 1; t >= 0; --t) {
        int nid = S + t;
        if (in_cut[nid] || !needed[nid]) continue;
        int a = seq[t].id_a;
        int b = seq[t].id_b;
        if (a >= 0 && a < tot && !in_cut[a]) needed[a] = 1;
        if (b >= 0 && b < tot && !in_cut[b]) needed[b] = 1;
    }

    int excl = 0;
    int first_cons = n;
    for (int t = 0; t < n; ++t) {
        int nid = S + t;
        if (!needed[nid]) {
            ++excl;
        } else if (first_cons == n) {
            if (in_cut[seq[t].id_a] || in_cut[seq[t].id_b]) {
                first_cons = t;
            }
        }
    }
    out_info.excl_ops = excl;
    out_info.first_consumer_step = first_cons;

    std::unordered_set<uint64_t> safe_set;
    std::unordered_set<uint64_t> pref_set;
    safe_set.reserve(static_cast<size_t>(tot));
    pref_set.reserve(static_cast<size_t>(S + first_cons + 1));
    for (int i = 0; i < S; ++i) {
        safe_set.insert(nvals[i]);
        pref_set.insert(nvals[i]);
    }
    for (int t = 0; t < n; ++t) {
        int nid = S + t;
        if (needed[nid] && !reach[nid]) {
            safe_set.insert(seq[t].val);
            if (t < first_cons) pref_set.insert(seq[t].val);
        }
    }

    out_info.k_safe_sorted.assign(safe_set.begin(), safe_set.end());
    std::sort(out_info.k_safe_sorted.begin(), out_info.k_safe_sorted.end());
    out_info.k_prefix_sorted.assign(pref_set.begin(), pref_set.end());
    std::sort(out_info.k_prefix_sorted.begin(), out_info.k_prefix_sorted.end());
    return true;
}

inline bool compute_internal_cut_cone(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    const std::vector<int>& cut_nodes,
    InternalCutInfo& out_info) {
    std::vector<SsaOp> seq;
    std::vector<uint64_t> nvals;
    if (!lift_program_to_ssa(puzzle, prog, seq, nvals)) return false;

    const int S = static_cast<int>(puzzle.starting_values.size());
    const int n = static_cast<int>(seq.size());
    const int tot = S + n;

    std::vector<int> t_roots;
    std::vector<uint8_t> is_t_root;
    find_target_root_nodes(puzzle, seq, nvals, t_roots, is_t_root);

    std::vector<std::vector<int>> children(static_cast<size_t>(tot));
    for (int t = 0; t < n; ++t) {
        int nid = S + t;
        children[seq[t].id_a].push_back(nid);
        if (seq[t].id_b != seq[t].id_a) children[seq[t].id_b].push_back(nid);
    }

    return compute_internal_cut_cone_from_ssa(puzzle, seq, nvals, t_roots, children, cut_nodes, out_info);
}

// Pass E1 discovery: find all internal shared-backbone SSA nodes u (downstream targets >= 2 or
// consumers >= 2) with |ExclAnc(u)| >= 2 (or >= 1 when spanning a peak >= R-1 bottleneck in decomp mode).
inline std::vector<InternalCutInfo> find_internal_e1_candidates(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    bool include_excl1_for_decomp = false) {
    std::vector<InternalCutInfo> out;
    std::vector<SsaOp> seq;
    std::vector<uint64_t> nvals;
    if (!lift_program_to_ssa(puzzle, prog, seq, nvals)) return out;

    const int S = static_cast<int>(puzzle.starting_values.size());
    const int R = puzzle.registers;
    const int n = static_cast<int>(seq.size());
    const int tot = S + n;
    if (n == 0) return out;

    std::vector<int> t_roots;
    std::vector<uint8_t> is_t_root;
    find_target_root_nodes(puzzle, seq, nvals, t_roots, is_t_root);

    std::vector<std::vector<int>> children(static_cast<size_t>(tot));
    for (int t = 0; t < n; ++t) {
        int nid = S + t;
        children[seq[t].id_a].push_back(nid);
        if (seq[t].id_b != seq[t].id_a) children[seq[t].id_b].push_back(nid);
    }

    // Count distinct downstream targets per SSA node
    std::vector<int> t_cnt(static_cast<size_t>(tot), 0);
    for (int tr : t_roots) {
        std::vector<uint8_t> vis(static_cast<size_t>(tot), 0);
        std::vector<int> st{tr};
        vis[tr] = 1;
        while (!st.empty()) {
            int x = st.back();
            st.pop_back();
            ++t_cnt[x];
            if (x >= S) {
                int a = seq[x - S].id_a;
                int b = seq[x - S].id_b;
                if (!vis[a]) { vis[a] = 1; st.push_back(a); }
                if (!vis[b]) { vis[b] = 1; st.push_back(b); }
            }
        }
    }

    std::vector<uint8_t> spans_hi(static_cast<size_t>(tot), 0);
    if (include_excl1_for_decomp) {
        auto lv = compute_ssa_liveness(S, R, seq);
        int hi_thresh = std::max(1, R - 1);
        std::vector<int> hi_steps;
        for (int t = 0; t < n; ++t) {
            if (lv.live_at[t] >= hi_thresh) hi_steps.push_back(t);
        }
        if (!hi_steps.empty()) {
            for (int u = S; u < tot; ++u) {
                int b = lv.birth[u];
                int d = lv.death[u];
                for (int ht : hi_steps) {
                    if (b < ht && d > ht) {
                        spans_hi[u] = 1;
                        break;
                    }
                }
            }
        }
    }

    for (int u = S; u < tot; ++u) {
        if (children[u].empty()) continue;  // Leaf target (handled by Pass A/B/C)
        if (t_cnt[u] < 2 && children[u].size() < 2) continue;
        InternalCutInfo info;
        if (!compute_internal_cut_cone_from_ssa(puzzle, seq, nvals, t_roots, children, {u}, info)) continue;
        if (info.excl_ops >= 2 || (include_excl1_for_decomp && info.excl_ops >= 1 && spans_hi[u])) {
            out.push_back(std::move(info));
        }
    }

    std::sort(out.begin(), out.end(), [](const InternalCutInfo& a, const InternalCutInfo& b) {
        if (a.excl_ops != b.excl_ops) return a.excl_ops > b.excl_ops;
        bool a_d3 = (a.k_prefix_sorted.size() <= 64);
        bool b_d3 = (b.k_prefix_sorted.size() <= 64);
        if (a_d3 != b_d3) return a_d3 > b_d3;
        if (a.downstream_targets != b.downstream_targets) return a.downstream_targets > b.downstream_targets;
        return a.cut_vals[0] > b.cut_vals[0];
    });
    return out;
}

// Pass E2 discovery: find internal shared hubs u (not a target root) with m in {2, 3} immediate
// external-facing consumers C = {c_1..c_m}, stripping u + C + all exclusive ancestors of C!
inline std::vector<InternalCutInfo> find_internal_e2_clusters(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog) {
    std::vector<InternalCutInfo> out;
    std::vector<SsaOp> seq;
    std::vector<uint64_t> nvals;
    if (!lift_program_to_ssa(puzzle, prog, seq, nvals)) return out;

    const int S = static_cast<int>(puzzle.starting_values.size());
    const int n = static_cast<int>(seq.size());
    const int tot = S + n;
    if (n == 0) return out;

    std::vector<int> t_roots;
    std::vector<uint8_t> is_t_root;
    find_target_root_nodes(puzzle, seq, nvals, t_roots, is_t_root);

    std::vector<std::vector<int>> children(static_cast<size_t>(tot));
    for (int t = 0; t < n; ++t) {
        int nid = S + t;
        children[seq[t].id_a].push_back(nid);
        if (seq[t].id_b != seq[t].id_a) children[seq[t].id_b].push_back(nid);
    }

    std::unordered_set<uint64_t> seen_cuts;
    for (int u = S; u < tot; ++u) {
        if (is_t_root[u]) continue;  // Do not strip u if u itself is a target root
        const auto& ch = children[u];
        if (ch.size() < 2 || ch.size() > 3) continue;

        // Filter to consumers that either are targets or have at least one consumer outside ch
        std::vector<int> c_out;
        c_out.reserve(ch.size());
        for (int c : ch) {
            bool ext = (is_t_root[c] != 0);
            if (!ext) {
                for (int cc : children[c]) {
                    bool in_ch = false;
                    for (int other : ch) {
                        if (cc == other) { in_ch = true; break; }
                    }
                    if (!in_ch) { ext = true; break; }
                }
            }
            if (ext) c_out.push_back(c);
        }
        if (c_out.size() < 2 || c_out.size() > 3) continue;
        std::sort(c_out.begin(), c_out.end());

        uint64_t key = 0x517cc1b727220a95ULL;
        for (int c : c_out) key = splitmix64(key ^ static_cast<uint64_t>(c));
        if (!seen_cuts.insert(key).second) continue;

        InternalCutInfo info;
        if (!compute_internal_cut_cone_from_ssa(puzzle, seq, nvals, t_roots, children, c_out, info)) continue;
        // Require stripping u + C to actually free >= |C| + 1 ops (u is stripped!)
        if (info.excl_ops < static_cast<int>(c_out.size()) + 1) continue;
        info.hub_node = u;
        out.push_back(std::move(info));
    }

    std::sort(out.begin(), out.end(), [](const InternalCutInfo& a, const InternalCutInfo& b) {
        int a_extra = a.excl_ops - static_cast<int>(a.cut_nodes.size());
        int b_extra = b.excl_ops - static_cast<int>(b.cut_nodes.size());
        if (a_extra != b_extra) return a_extra > b_extra;
        if (a.excl_ops != b.excl_ops) return a.excl_ops > b.excl_ops;
        bool a_d3 = (a.k_prefix_sorted.size() <= 64);
        bool b_d3 = (b.k_prefix_sorted.size() <= 64);
        if (a_d3 != b_d3) return a_d3 > b_d3;
        return a.downstream_targets > b.downstream_targets;
    });
    return out;
}

// Acyclic SSA splice scheduler for Pass E1 (|C|=1) and Pass E2 (|C|=2..3):
// Strips ExclAnc(C), synthesizes `new_vals_ordered` strictly from SafeNodes(C) (guaranteeing
// acyclicity!), re-links all downstream consumers of C to the newly synthesized nodes, and
// schedules via:
//   Mode A: fast zero-reordering in-place splice in [earliest_legal, first_cons] (when prefix-safe)
//   Mode B: schedule-preserving Kahn topological sort (handles arbitrary later SafeNodes(C)!)
// followed by linear-scan 48-reg allocation, Belady remat rescue, and optional Thorough reg_sched!
inline bool try_splice_internal_cut(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& base_prog,
    const std::vector<int>& cut_nodes,
    const std::vector<uint64_t>& cut_vals,
    const std::vector<uint64_t>& new_vals_ordered,
    int max_remat,
    int max_final_len,
    uint64_t seed,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak,
    int& out_remats_used,
    bool allow_thorough_fallback = false,
    const SoftRegCapConfig* soft_cfg = nullptr,
    SoftRegCapResult* soft_res = nullptr) {
    out_remats_used = 0;
    if (cut_nodes.empty() || cut_nodes.size() != cut_vals.size()) return false;

    const int S = static_cast<int>(puzzle.starting_values.size());
    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    std::vector<SsaOp> full_seq;
    std::vector<uint64_t> full_vals;
    if (!lift_program_to_ssa(puzzle, base_prog, full_seq, full_vals)) return false;
    const int nF = static_cast<int>(full_seq.size());
    const int totF = S + nF;
    const int kCut = static_cast<int>(cut_nodes.size());

    std::vector<int> cut_index_of(static_cast<size_t>(totF), -1);
    for (int j = 0; j < kCut; ++j) {
        int c = cut_nodes[j];
        if (c < S || c >= totF || full_vals[c] != cut_vals[j]) return false;
        cut_index_of[c] = j;
    }

    std::vector<int> t_roots;
    std::vector<uint8_t> is_t_root;
    find_target_root_nodes(puzzle, full_seq, full_vals, t_roots, is_t_root);

    std::vector<std::vector<int>> children(static_cast<size_t>(totF));
    for (int t = 0; t < nF; ++t) {
        int nid = S + t;
        children[full_seq[t].id_a].push_back(nid);
        if (full_seq[t].id_b != full_seq[t].id_a) children[full_seq[t].id_b].push_back(nid);
    }

    // Forward Reach(C)
    std::vector<uint8_t> reach(static_cast<size_t>(totF), 0);
    {
        std::vector<int> st = cut_nodes;
        for (int c : cut_nodes) reach[c] = 1;
        while (!st.empty()) {
            int x = st.back();
            st.pop_back();
            for (int ch : children[x]) {
                if (!reach[ch]) {
                    reach[ch] = 1;
                    st.push_back(ch);
                }
            }
        }
    }

    // Backward NeededWithout(C)
    std::vector<uint8_t> needed(static_cast<size_t>(totF), 0);
    for (int tr : t_roots) {
        if (cut_index_of[tr] < 0) needed[tr] = 1;
    }
    for (int t = nF - 1; t >= 0; --t) {
        int nid = S + t;
        if (cut_index_of[nid] >= 0 || !needed[nid]) continue;
        int a = full_seq[t].id_a;
        int b = full_seq[t].id_b;
        if (a >= 0 && a < totF && cut_index_of[a] < 0) needed[a] = 1;
        if (b >= 0 && b < totF && cut_index_of[b] < 0) needed[b] = 1;
    }

    // Build kept_seq with placeholder -(j + 1) for any operand equal to cut_nodes[j]
    std::vector<int> remap(static_cast<size_t>(totF), -1);
    for (int i = 0; i < S; ++i) remap[i] = i;
    for (int j = 0; j < kCut; ++j) remap[cut_nodes[j]] = -(j + 1);

    std::vector<SsaOp> kept_seq;
    std::vector<uint8_t> is_safe_kept;
    kept_seq.reserve(static_cast<size_t>(nF));
    is_safe_kept.reserve(static_cast<size_t>(nF));

    int first_cut_orig = nF;
    for (int c : cut_nodes) first_cut_orig = std::min(first_cut_orig, c - S);
    int mapped_cut_pos = -1;

    for (int t = 0; t < nF; ++t) {
        if (t == first_cut_orig) mapped_cut_pos = static_cast<int>(kept_seq.size());
        int nid = S + t;
        if (!needed[nid]) continue;
        int new_id = S + static_cast<int>(kept_seq.size());
        remap[nid] = new_id;
        int ra = remap[full_seq[t].id_a];
        int rb = remap[full_seq[t].id_b];
        if (ra == -1 && cut_index_of[full_seq[t].id_a] < 0) return false;
        if (rb == -1 && cut_index_of[full_seq[t].id_b] < 0) return false;
        kept_seq.push_back(SsaOp{full_seq[t].op, ra, rb, full_seq[t].val});
        is_safe_kept.push_back(reach[nid] ? 0 : 1);
    }
    const int nB = static_cast<int>(kept_seq.size());
    if (mapped_cut_pos < 0) mapped_cut_pos = nB;

    int first_cons = nB;
    for (int t = 0; t < nB; ++t) {
        if (kept_seq[t].id_a < 0 || kept_seq[t].id_b < 0) {
            first_cons = t;
            break;
        }
    }

    // Collect earliest SafeNode birth id & step for every value in SafeNodes(C) ONLY!
    std::unordered_map<uint64_t, int> safe_val_id;
    std::unordered_map<uint64_t, int> safe_val_step;
    for (int i = 0; i < S; ++i) {
        if (!safe_val_id.count(full_vals[i])) {
            safe_val_id[full_vals[i]] = i;
            safe_val_step[full_vals[i]] = -1;
        }
    }
    for (int t = 0; t < nB; ++t) {
        if (!is_safe_kept[t]) continue;
        if (!safe_val_id.count(kept_seq[t].val)) {
            safe_val_id[kept_seq[t].val] = S + t;
            safe_val_step[kept_seq[t].val] = t;
        }
    }

    // Filter new_vals_ordered against SafeNodes(C)
    std::vector<uint64_t> missing;
    std::unordered_set<uint64_t> missing_set;
    for (uint64_t v : new_vals_ordered) {
        if (!safe_val_id.count(v) && missing_set.insert(v).second) {
            missing.push_back(v);
        }
    }
    for (uint64_t cv : cut_vals) {
        if (!safe_val_id.count(cv) && !missing_set.count(cv)) return false;
    }
    if (nB + static_cast<int>(missing.size()) > max_final_len) return false;

    // Helper: find recipe for v from an available value->id map
    auto find_op_from_avail = [&](uint64_t v, const std::unordered_map<uint64_t, int>& avail_id, SsaOp& out_op) -> bool {
        if (v == 1ULL && !avail_id.empty()) {
            int any_id = avail_id.begin()->second;
            out_op = SsaOp{'/', any_id, any_id, 1ULL};
            return true;
        }
        for (const auto& kv : avail_id) {
            uint64_t a = kv.first;
            int ida = kv.second;
            if (v > a) {
                auto it = avail_id.find(v - a);
                if (it != avail_id.end()) { out_op = SsaOp{'+', ida, it->second, v}; return true; }
            }
            if (v <= L - a) {
                auto it = avail_id.find(v + a);
                if (it != avail_id.end()) { out_op = SsaOp{'-', it->second, ida, v}; return true; }
            }
            if (a > v) {
                auto it = avail_id.find(a - v);
                if (it != avail_id.end()) { out_op = SsaOp{'-', ida, it->second, v}; return true; }
            }
            if (a >= 2ULL && (v % a) == 0ULL) {
                auto it = avail_id.find(v / a);
                if (it != avail_id.end()) { out_op = SsaOp{'*', ida, it->second, v}; return true; }
            }
            uint64_t va = 0ULL;
            if (a >= 2ULL && mul_le_limit(v, a, L, va)) {
                auto it = avail_id.find(va);
                if (it != avail_id.end()) { out_op = SsaOp{'/', it->second, ida, v}; return true; }
            }
        }
        return false;
    };

    // Determine earliest step at which all operands of `missing` + `cut_vals` exist in SafeNodes(C)
    int earliest_legal = 0;
    {
        std::unordered_map<uint64_t, int> avail_step = safe_val_step;
        for (uint64_t cv : cut_vals) {
            auto it = safe_val_step.find(cv);
            if (it != safe_val_step.end()) {
                earliest_legal = std::max(earliest_legal, it->second + 1);
            }
        }
        for (uint64_t v : missing) {
            if (avail_step.count(v)) continue;
            int best_s = nB + 1;
            if (v == 1ULL) {
                best_s = 0;
            } else {
                for (const auto& kv : avail_step) {
                    uint64_t a = kv.first;
                    int sa = kv.second;
                    auto chk = [&](uint64_t b) {
                        auto it = avail_step.find(b);
                        if (it != avail_step.end()) {
                            int s = std::max(sa, it->second) + 1;
                            if (s < best_s) best_s = s;
                        }
                    };
                    if (v > a) chk(v - a);
                    if (v <= L - a) chk(v + a);
                    if (a > v) chk(a - v);
                    if (a >= 2ULL && (v % a) == 0ULL) chk(v / a);
                    uint64_t va = 0ULL;
                    if (a >= 2ULL && mul_le_limit(v, a, L, va)) chk(va);
                }
            }
            if (best_s > earliest_legal) earliest_legal = best_s;
            avail_step[v] = -1;
        }
    }

    bool any_ok = false;
    int best_pk = 999;
    int best_at_pk = 999999;
    int best_near_pk = 999999;
    std::vector<santa2026::Instruction> best_p;

    std::vector<SsaOp> best_inf_seq;
    int best_inf_pk = 999;
    int best_inf_over = 999999;

    auto evaluate_cand_seq = [&](std::vector<SsaOp>&& cand_seq) {
        if (static_cast<int>(cand_seq.size()) > max_final_len) return;
        auto lv = compute_ssa_liveness(S, R, cand_seq);
        if (lv.peak <= R) {
            std::vector<santa2026::Instruction> cp;
            int cpk = 999;
            if (alloc_ssa_linear_scan(puzzle, cand_seq, cp, cpk)) {
                bool better = !any_ok || cp.size() < best_p.size() ||
                              (cp.size() == best_p.size() &&
                               (cpk < best_pk ||
                                (cpk == best_pk && lv.at_peak_steps < best_at_pk) ||
                                (cpk == best_pk && lv.at_peak_steps == best_at_pk && lv.near_peak_steps < best_near_pk)));
                if (better) {
                    any_ok = true;
                    best_pk = cpk;
                    best_at_pk = lv.at_peak_steps;
                    best_near_pk = lv.near_peak_steps;
                    best_p = std::move(cp);
                }
            }
        } else if (lv.peak < best_inf_pk || (lv.peak == best_inf_pk && lv.over_sum < best_inf_over)) {
            best_inf_pk = lv.peak;
            best_inf_over = lv.over_sum;
            best_inf_seq = std::move(cand_seq);
        }
    };

    // Mode A: Fast zero-reordering in-place splice in [earliest_legal, first_cons]
    if (earliest_legal <= first_cons) {
        auto build_inplace = [&](int ins_step, std::vector<SsaOp>& out_seq) -> bool {
            std::unordered_map<uint64_t, int> avail_id;
            for (int i = 0; i < S; ++i) {
                if (!avail_id.count(full_vals[i])) avail_id[full_vals[i]] = i;
            }
            for (int t = 0; t < ins_step; ++t) {
                if (!is_safe_kept[t]) continue;
                if (!avail_id.count(kept_seq[t].val)) avail_id[kept_seq[t].val] = S + t;
            }

            std::vector<SsaOp> patch;
            patch.reserve(missing.size());
            for (uint64_t v : missing) {
                if (avail_id.count(v)) continue;
                SsaOp op{};
                if (!find_op_from_avail(v, avail_id, op)) return false;
                int nid = S + ins_step + static_cast<int>(patch.size());
                patch.push_back(op);
                avail_id[v] = nid;
            }

            std::vector<int> new_cut_id(static_cast<size_t>(kCut), -1);
            for (int j = 0; j < kCut; ++j) {
                auto it = avail_id.find(cut_vals[j]);
                if (it == avail_id.end()) return false;
                new_cut_id[j] = it->second;
            }

            const int shift = static_cast<int>(patch.size());
            out_seq.clear();
            out_seq.reserve(static_cast<size_t>(nB + shift));
            for (int t = 0; t < ins_step; ++t) out_seq.push_back(kept_seq[t]);
            for (const auto& p : patch) out_seq.push_back(p);
            for (int t = ins_step; t < nB; ++t) {
                SsaOp op = kept_seq[t];
                auto fix_id = [&](int id) -> int {
                    if (id < 0) return new_cut_id[-id - 1];
                    if (id >= S + ins_step) return id + shift;
                    return id;
                };
                op.id_a = fix_id(op.id_a);
                op.id_b = fix_id(op.id_b);
                out_seq.push_back(op);
            }
            return true;
        };

        std::vector<int> ins_positions;
        auto push_pos = [&](int p) {
            p = std::clamp(p, earliest_legal, first_cons);
            for (int x : ins_positions) if (x == p) return;
            ins_positions.push_back(p);
        };
        push_pos(earliest_legal);
        if (mapped_cut_pos >= earliest_legal && mapped_cut_pos <= first_cons) push_pos(mapped_cut_pos);
        push_pos(first_cons);
        if (first_cons > earliest_legal + 2) {
            // Add lowest-liveness valleys inside [earliest_legal, first_cons]
            std::vector<SsaOp> proxy = kept_seq;
            for (auto& op : proxy) {
                if (op.id_a < 0) op.id_a = 0;
                if (op.id_b < 0) op.id_b = 0;
            }
            auto klv = compute_ssa_liveness(S, R, proxy);
            std::vector<std::pair<int, int>> valleys;
            for (int t = std::max(1, earliest_legal); t < first_cons; ++t) {
                valleys.push_back({klv.live_at[t], t});
            }
            std::sort(valleys.begin(), valleys.end());
            for (const auto& vp : valleys) {
                bool far = true;
                for (int p : ins_positions) {
                    if (std::abs(p - vp.second) < 3) { far = false; break; }
                }
                if (far) {
                    ins_positions.push_back(vp.second);
                    if (ins_positions.size() >= 8) break;
                }
            }
        }

        for (int pos : ins_positions) {
            std::vector<SsaOp> cand_seq;
            if (build_inplace(pos, cand_seq)) {
                evaluate_cand_seq(std::move(cand_seq));
            }
        }
    }

    // Mode B: General Acyclic Schedule-Preserving Kahn Topo-Sort
    // Handles patches referencing SafeNodes(C) born after first_cons (or as a fallback order)!
    if (!any_ok) {
        std::unordered_map<uint64_t, int> avail_id = safe_val_id;
        std::vector<SsaOp> patch;
        patch.reserve(missing.size());
        bool patch_ok = true;
        for (uint64_t v : missing) {
            if (avail_id.count(v)) continue;
            SsaOp op{};
            if (!find_op_from_avail(v, avail_id, op)) {
                patch_ok = false;
                break;
            }
            int dag_id = S + nB + static_cast<int>(patch.size());
            patch.push_back(op);
            avail_id[v] = dag_id;
        }
        std::vector<int> new_cut_dag_id(static_cast<size_t>(kCut), -1);
        if (patch_ok) {
            for (int j = 0; j < kCut; ++j) {
                auto it = avail_id.find(cut_vals[j]);
                if (it == avail_id.end()) { patch_ok = false; break; }
                new_cut_dag_id[j] = it->second;
            }
        }

        if (patch_ok) {
            const int P = static_cast<int>(patch.size());
            const int num_ops = nB + P;
            const int totD = S + num_ops;

            std::vector<SsaOp> dag_ops(static_cast<size_t>(num_ops));
            for (int t = 0; t < nB; ++t) {
                SsaOp op = kept_seq[t];
                if (op.id_a < 0) op.id_a = new_cut_dag_id[-op.id_a - 1];
                if (op.id_b < 0) op.id_b = new_cut_dag_id[-op.id_b - 1];
                dag_ops[t] = op;
            }
            for (int p = 0; p < P; ++p) {
                dag_ops[nB + p] = patch[p];
            }

            // Mark all kept SafeNodes that are transitive prerequisites of patch or new_cut_dag_id
            std::vector<uint8_t> patch_anc(static_cast<size_t>(totD), 0);
            std::vector<int> st;
            for (int p = 0; p < P; ++p) {
                int id = S + nB + p;
                patch_anc[id] = 1;
                st.push_back(id);
            }
            for (int j = 0; j < kCut; ++j) {
                int id = new_cut_dag_id[j];
                if (id >= S && !patch_anc[id]) {
                    patch_anc[id] = 1;
                    st.push_back(id);
                }
            }
            while (!st.empty()) {
                int x = st.back();
                st.pop_back();
                if (x >= S) {
                    int a = dag_ops[x - S].id_a;
                    int b = dag_ops[x - S].id_b;
                    if (a >= S && !patch_anc[a]) { patch_anc[a] = 1; st.push_back(a); }
                    if (b >= S && !patch_anc[b]) { patch_anc[b] = 1; st.push_back(b); }
                }
            }

            // Build adjacency & in-degree over non-start nodes [S .. totD-1]
            std::vector<std::vector<int>> adj(static_cast<size_t>(totD));
            std::vector<int> in_deg(static_cast<size_t>(totD), 0);
            for (int idx = 0; idx < num_ops; ++idx) {
                int nid = S + idx;
                int a = dag_ops[idx].id_a;
                int b = dag_ops[idx].id_b;
                if (a >= S) { adj[a].push_back(nid); ++in_deg[nid]; }
                if (b >= S && b != a) { adj[b].push_back(nid); ++in_deg[nid]; }
            }

            // Priority key (group, order_idx):
            //   group 0: kept nodes before first_cons
            //   group 1: kept SafeNodes at >= first_cons needed by patch (pulled cleanly before patch!)
            //   group 2: patch nodes
            //   group 3: remaining kept nodes at >= first_cons
            auto prio_of = [&](int nid) -> uint64_t {
                int idx = nid - S;
                uint64_t grp = 3ULL;
                uint64_t ord = static_cast<uint64_t>(idx);
                if (idx >= nB) {
                    grp = 2ULL;
                    ord = static_cast<uint64_t>(idx - nB);
                } else if (idx < first_cons) {
                    grp = 0ULL;
                } else if (patch_anc[nid]) {
                    grp = 1ULL;
                }
                return (grp << 32) | ord;
            };

            using QItem = std::pair<uint64_t, int>;
            std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
            for (int idx = 0; idx < num_ops; ++idx) {
                int nid = S + idx;
                if (in_deg[nid] == 0) pq.push({prio_of(nid), nid});
            }

            std::vector<int> dag_to_final(static_cast<size_t>(totD), -1);
            for (int i = 0; i < S; ++i) dag_to_final[i] = i;
            std::vector<SsaOp> topo_seq;
            topo_seq.reserve(static_cast<size_t>(num_ops));

            while (!pq.empty()) {
                int nid = pq.top().second;
                pq.pop();
                int idx = nid - S;
                const auto& op = dag_ops[idx];
                int fa = dag_to_final[op.id_a];
                int fb = dag_to_final[op.id_b];
                if (fa < 0 || fb < 0) break;
                int final_id = S + static_cast<int>(topo_seq.size());
                dag_to_final[nid] = final_id;
                topo_seq.push_back(SsaOp{op.op, fa, fb, op.val});
                for (int nxt : adj[nid]) {
                    if (--in_deg[nxt] == 0) pq.push({prio_of(nxt), nxt});
                }
            }

            if (static_cast<int>(topo_seq.size()) == num_ops) {
                evaluate_cand_seq(std::move(topo_seq));
            }
        }
    }

    if (any_ok) {
        out_prog = std::move(best_p);
        out_peak = best_pk;
        out_remats_used = 0;
        return true;
    }

    // v4 Upgrade 4: Soft-Reg-Cap (<=54) Beam/Priority Min-Live Re-Scheduler + Cheap-Node Remat + reg_sched!
    if (!best_inf_seq.empty()) {
        SoftRegCapConfig eff_cfg = soft_cfg ? *soft_cfg : SoftRegCapConfig{false, R + 6, 16, allow_thorough_fallback};
        eff_cfg.allow_reg_sched_fallback = allow_thorough_fallback;
        if (eff_cfg.enable && best_inf_pk <= eff_cfg.soft_cap) {
            if (try_soft_reg_cap_reschedule(
                    puzzle, best_inf_seq, best_inf_pk, max_remat, max_final_len,
                    seed, eff_cfg, out_prog, out_peak, out_remats_used, soft_res)) {
                return true;
            }
            return false;
        }
        if (max_remat > 0 && best_inf_pk <= R + 12) {
            if (try_belady_remat_rescue(puzzle, best_inf_seq, max_remat, max_final_len,
                                        out_prog, out_peak, out_remats_used)) {
                return true;
            }
        }
        if (allow_thorough_fallback && best_inf_pk <= R + 14 &&
            static_cast<int>(best_inf_seq.size()) <= max_final_len) {
            auto spec = to_sched_spec(puzzle);
            auto fd = ssa_to_fixed_dag(puzzle, best_inf_seq);
            reg_sched::ScheduleOptions opts;
            opts.mode = reg_sched::Mode::Thorough;
            opts.target_registers = R;
            opts.early_stop_at_target = true;
            opts.prune_dead_nodes = true;
            opts.minimize_peak_strictly = false;
            opts.max_recomputations = std::max(0, std::min(max_remat, max_final_len - static_cast<int>(best_inf_seq.size())));
            opts.time_budget_ms = 55.0;
            opts.seed = seed;
            opts.verify = true;
            auto fr = reg_sched::schedule_fixed_dag(spec, fd, opts);
            if (fr.feasible && fr.verified && static_cast<int>(fr.program.size()) <= max_final_len) {
                auto cand = from_sched_program(fr.program);
                auto vr = santa2026::verify_program(puzzle, cand, false);
                if (vr.valid) {
                    out_prog = std::move(cand);
                    out_peak = vr.peak_live_regs;
                    out_remats_used = fr.num_recomputations;
                    return true;
                }
            }
        }
    }
    return false;
}

}  // namespace bilinear_mitm
