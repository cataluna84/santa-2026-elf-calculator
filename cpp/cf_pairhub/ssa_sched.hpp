#pragma once

// Clean-room SSA / Belady Register Scheduler & Value-DAG Compaction bridge
// for cpp/cf_pairhub.
//
// Pipeline:
//   1. Deduplicate & backward-prune RecipeStep DAG from puzzle targets.
//   2. Fast clean-room Belady (farthest-next-use) register allocator directly
//      on the topological sequence (<0.05 ms).
//   3. If peak > num_registers OR thorough compaction requested, invoke
//      reg_sched::schedule_value_set (Fast or Thorough) to compact peak_live <= 48.
//   4. Dual-verify via both reg_sched::verify_program and santa2026::verify_program_json.

#include "arith.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cf_pairhub {

struct SchedOutcome {
    bool valid = false;
    int length = 0;
    int peak_live_regs = 0;
    std::vector<reg_sched::Instruction> program;
    std::string error;
};

// Prune dead non-target steps backward from targets, preserving valid topological order.
inline std::vector<RecipeStep> prune_recipe_dag(
    const reg_sched::PuzzleSpec& spec,
    const std::vector<RecipeStep>& steps) {
    FlatU64Map<int> start_set;
    start_set.reserve(spec.starting_values.size() + 8);
    for (uint64_t s : spec.starting_values) start_set.emplace_if_absent(s, 1);

    // Keep first valid definition of each unique non-start value
    std::vector<RecipeStep> dedup;
    dedup.reserve(steps.size());
    FlatU64Map<int> def_idx;
    def_idx.reserve(steps.size() + 32);

    for (const auto& st : steps) {
        if (st.val == 0 || start_set.contains(st.val) || def_idx.contains(st.val)) continue;
        // Verify operands already defined (either in start or earlier in dedup)
        if (!start_set.contains(st.a) && !def_idx.contains(st.a)) continue;
        if (!start_set.contains(st.b) && !def_idx.contains(st.b)) continue;
        uint64_t check = 0;
        if (!eval_op(st.op, st.a, st.b, spec.value_limit, check) || check != st.val) continue;
        def_idx.emplace_if_absent(st.val, static_cast<int>(dedup.size()));
        dedup.push_back(st);
    }

    // Backward liveness from all non-start targets
    std::vector<uint8_t> needed(dedup.size(), 0);
    std::vector<int> stack;
    stack.reserve(dedup.size());

    for (uint64_t t : spec.targets) {
        if (start_set.contains(t)) continue;
        if (int* idx = def_idx.find(t)) {
            if (!needed[static_cast<std::size_t>(*idx)]) {
                needed[static_cast<std::size_t>(*idx)] = 1;
                stack.push_back(*idx);
            }
        }
    }

    while (!stack.empty()) {
        int u = stack.back();
        stack.pop_back();
        const auto& st = dedup[static_cast<std::size_t>(u)];
        if (int* ia = def_idx.find(st.a)) {
            if (!needed[static_cast<std::size_t>(*ia)]) {
                needed[static_cast<std::size_t>(*ia)] = 1;
                stack.push_back(*ia);
            }
        }
        if (int* ib = def_idx.find(st.b)) {
            if (!needed[static_cast<std::size_t>(*ib)]) {
                needed[static_cast<std::size_t>(*ib)] = 1;
                stack.push_back(*ib);
            }
        }
    }

    std::vector<RecipeStep> pruned;
    pruned.reserve(dedup.size());
    for (std::size_t i = 0; i < dedup.size(); ++i) {
        if (needed[i]) pruned.push_back(dedup[i]);
    }
    return pruned;
}

// Fast clean-room linear-scan / last-use SSA register allocator directly on a pruned RecipeStep sequence.
inline SchedOutcome fast_belady_allocate(
    const PuzzleRecord& pz,
    const std::vector<RecipeStep>& pruned) {
    SchedOutcome out;
    const int n_regs = pz.spec.num_registers;
    const int m = static_cast<int>(pruned.size());

    // Check all targets are covered
    FlatU64Map<int> val_to_node;
    val_to_node.reserve(pz.spec.starting_values.size() + pruned.size() + 32);

    std::vector<uint64_t> node_val;
    node_val.reserve(pz.spec.starting_values.size() + pruned.size());

    std::vector<int> start_reg_node(pz.spec.starting_values.size(), -1);
    for (std::size_t i = 0; i < pz.spec.starting_values.size(); ++i) {
        uint64_t sv = pz.spec.starting_values[i];
        if (int* existing = val_to_node.find(sv)) {
            start_reg_node[i] = *existing;
        } else {
            int nid = static_cast<int>(node_val.size());
            node_val.push_back(sv);
            val_to_node.emplace_if_absent(sv, nid);
            start_reg_node[i] = nid;
        }
    }

    std::vector<int> step_node(static_cast<std::size_t>(m), -1);
    std::vector<int> step_a(static_cast<std::size_t>(m), -1);
    std::vector<int> step_b(static_cast<std::size_t>(m), -1);

    for (int t = 0; t < m; ++t) {
        int* ia = val_to_node.find(pruned[static_cast<std::size_t>(t)].a);
        int* ib = val_to_node.find(pruned[static_cast<std::size_t>(t)].b);
        if (!ia || !ib) {
            out.error = "Undefined operand in pruned DAG";
            return out;
        }
        step_a[static_cast<std::size_t>(t)] = *ia;
        step_b[static_cast<std::size_t>(t)] = *ib;
        int nid = static_cast<int>(node_val.size());
        node_val.push_back(pruned[static_cast<std::size_t>(t)].val);
        val_to_node.emplace_if_absent(pruned[static_cast<std::size_t>(t)].val, nid);
        step_node[static_cast<std::size_t>(t)] = nid;
    }

    for (uint64_t tg : pz.spec.targets) {
        if (!val_to_node.contains(tg)) {
            out.error = "Missing target in pruned DAG";
            return out;
        }
    }

    // Last-use step index for every node (-1 if never used by any subsequent op)
    std::vector<int> last_use(node_val.size(), -1);
    for (int t = 0; t < m; ++t) {
        last_use[static_cast<std::size_t>(step_a[static_cast<std::size_t>(t)])] = t;
        last_use[static_cast<std::size_t>(step_b[static_cast<std::size_t>(t)])] = t;
    }

    // Active register table
    std::vector<int> reg_holds(static_cast<std::size_t>(n_regs), -1);
    std::vector<int> node_reg(node_val.size(), -1);
    for (std::size_t i = 0; i < start_reg_node.size(); ++i) {
        int nid = start_reg_node[i];
        if (node_reg[static_cast<std::size_t>(nid)] < 0) {
            reg_holds[i] = nid;
            node_reg[static_cast<std::size_t>(nid)] = static_cast<int>(i);
        }
    }

    // Free any starting registers that are never used
    for (int r = 0; r < n_regs; ++r) {
        int nid = reg_holds[static_cast<std::size_t>(r)];
        if (nid >= 0 && last_use[static_cast<std::size_t>(nid)] < 0) {
            if (node_reg[static_cast<std::size_t>(nid)] == r) {
                node_reg[static_cast<std::size_t>(nid)] = -1;
            }
            reg_holds[static_cast<std::size_t>(r)] = -1;
        }
    }

    std::vector<reg_sched::Instruction> prog;
    prog.reserve(static_cast<std::size_t>(m));

    for (int t = 0; t < m; ++t) {
        int na = step_a[static_cast<std::size_t>(t)];
        int nb = step_b[static_cast<std::size_t>(t)];
        int nd = step_node[static_cast<std::size_t>(t)];
        int ra = node_reg[static_cast<std::size_t>(na)];
        int rb = node_reg[static_cast<std::size_t>(nb)];
        if (ra < 0 || rb < 0) {
            out.error = "Internal SSA allocation error: operand not in register";
            return out;
        }

        // Choose destination register:
        // 1. Prefer a dead operand register (a or b whose last_use == t) so peak does not grow.
        // 2. Otherwise any empty register (lowest index).
        int rd = -1;
        if (last_use[static_cast<std::size_t>(na)] == t) {
            rd = ra;
        } else if (last_use[static_cast<std::size_t>(nb)] == t) {
            rd = rb;
        } else {
            for (int r = 0; r < n_regs; ++r) {
                if (reg_holds[static_cast<std::size_t>(r)] < 0) {
                    rd = r;
                    break;
                }
            }
        }

        if (rd < 0) {
            out.error = "Peak live registers exceeded " + std::to_string(n_regs);
            return out;
        }

        prog.push_back(reg_sched::Instruction{
            pruned[static_cast<std::size_t>(t)].op,
            static_cast<uint8_t>(ra),
            static_cast<uint8_t>(rb),
            static_cast<uint8_t>(rd)
        });

        // Expire operands whose last use was t
        if (last_use[static_cast<std::size_t>(na)] == t) {
            node_reg[static_cast<std::size_t>(na)] = -1;
            reg_holds[static_cast<std::size_t>(ra)] = -1;
        }
        if (last_use[static_cast<std::size_t>(nb)] == t) {
            node_reg[static_cast<std::size_t>(nb)] = -1;
            reg_holds[static_cast<std::size_t>(rb)] = -1;
        }

        // Write destination only if it is used later
        if (last_use[static_cast<std::size_t>(nd)] > t) {
            reg_holds[static_cast<std::size_t>(rd)] = nd;
            node_reg[static_cast<std::size_t>(nd)] = rd;
        } else {
            reg_holds[static_cast<std::size_t>(rd)] = -1;
            node_reg[static_cast<std::size_t>(nd)] = -1;
        }
    }

    DualVerifyOutcome dv = strict_verify_program(pz, prog);
    if (!dv.valid) {
        out.error = dv.error;
        return out;
    }
    out.valid = true;
    out.length = dv.length;
    out.peak_live_regs = dv.peak_live_regs;
    out.program = std::move(prog);
    return out;
}

// Schedule a RecipeStep DAG into a verified <= 48-register program.
// Uses fast_belady_allocate first; falls back to reg_sched::schedule_value_set
// if peak > 48 or if `use_thorough_compact` is true (e.g. final polish).
inline SchedOutcome schedule_and_verify_dag(
    const PuzzleRecord& pz,
    const std::vector<RecipeStep>& raw_steps,
    bool use_thorough_compact = false,
    uint64_t seed = 1) {
    std::vector<RecipeStep> pruned = prune_recipe_dag(pz.spec, raw_steps);
    SchedOutcome fast = fast_belady_allocate(pz, pruned);

    if (fast.valid && !use_thorough_compact) {
        return fast;
    }

    // Build value set for reg_sched
    std::vector<uint64_t> vset;
    vset.reserve(pz.spec.starting_values.size() + pruned.size());
    for (uint64_t s : pz.spec.starting_values) vset.push_back(s);
    for (const auto& st : pruned) vset.push_back(st.val);

    reg_sched::ScheduleOptions opts;
    opts.mode = use_thorough_compact ? reg_sched::Mode::Thorough : reg_sched::Mode::Fast;
    opts.target_registers = pz.spec.num_registers;
    opts.early_stop_at_target = !use_thorough_compact;
    opts.allow_cross_recipes = true;
    opts.prune_dead_nodes = true;
    opts.minimize_peak_strictly = false;
    opts.max_recomputations = 0;
    opts.seed = seed;
    opts.verify = true;
    if (use_thorough_compact) {
        opts.time_budget_ms = 250.0;
    }

    reg_sched::ScheduleResult sr = reg_sched::schedule_value_set(pz.spec, vset, opts);
    if (!sr.feasible && !fast.valid) {
        opts.max_recomputations = 1;
        opts.early_stop_at_target = true;
        sr = reg_sched::schedule_value_set(pz.spec, vset, opts);
    }

    if (sr.feasible) {
        DualVerifyOutcome dv = strict_verify_program(pz, sr.program);
        if (dv.valid) {
            bool take_sr = !fast.valid ||
                           dv.length < fast.length ||
                           (dv.length == fast.length && dv.peak_live_regs < fast.peak_live_regs);
            if (take_sr) {
                SchedOutcome out;
                out.valid = true;
                out.length = dv.length;
                out.peak_live_regs = dv.peak_live_regs;
                out.program = std::move(sr.program);
                return out;
            }
        }
    }

    return fast;
}

// Lift an existing verified program to its exact sequence of RecipeSteps.
inline bool lift_program_to_steps(
    const reg_sched::PuzzleSpec& spec,
    const std::vector<reg_sched::Instruction>& prog,
    std::vector<RecipeStep>& out_steps) {
    out_steps.clear();
    out_steps.reserve(prog.size());
    std::vector<uint64_t> regs(static_cast<std::size_t>(spec.num_registers), 0);
    std::vector<uint8_t> def(static_cast<std::size_t>(spec.num_registers), 0);
    for (std::size_t i = 0; i < spec.starting_values.size(); ++i) {
        regs[i] = spec.starting_values[i];
        def[i] = 1;
    }
    for (const auto& ins : prog) {
        if (ins.i >= spec.num_registers || ins.j >= spec.num_registers || ins.d >= spec.num_registers) {
            return false;
        }
        if (!def[ins.i] || !def[ins.j]) return false;
        uint64_t a = regs[ins.i];
        uint64_t b = regs[ins.j];
        uint64_t v = 0;
        if (!eval_op(ins.op, a, b, spec.value_limit, v)) return false;
        regs[ins.d] = v;
        def[ins.d] = 1;
        out_steps.push_back(RecipeStep{v, a, b, ins.op});
    }
    return true;
}

}  // namespace cf_pairhub
