#pragma once

// Clean-room C++20 Register Pool Manager (<=48 registers), Exact Straight-Line Backward DCE,
// SSA Value CSE, and reg_sched DAG Compactor for Wave 44A D3-TwoPointer-MITM.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "d3_table.hpp"
#include "reg_sched.hpp"
#include "verifier.hpp"

namespace d3_twoptr {

struct RegPool {
    int num_regs = 48;
    uint64_t limit = 0ULL;
    std::array<uint64_t, santa2026::kMaxRegisters> regs{};
    std::array<bool, santa2026::kMaxRegisters> defined{};
    std::array<int, santa2026::kMaxRegisters> last_touch{};
    int step_clock = 0;
    std::unordered_map<uint64_t, int> val_to_reg;

    void init_from_puzzle(const santa2026::Puzzle& puzzle) {
        num_regs = puzzle.registers;
        limit = static_cast<uint64_t>(puzzle.value_limit);
        regs.fill(0ULL);
        defined.fill(false);
        last_touch.fill(0);
        step_clock = 0;
        val_to_reg.clear();
        val_to_reg.reserve(96);

        for (std::size_t idx = 0U; idx < puzzle.starting_values.size(); ++idx) {
            const uint64_t v = static_cast<uint64_t>(puzzle.starting_values[idx]);
            regs[idx] = v;
            defined[idx] = true;
            last_touch[idx] = ++step_clock;
            if (val_to_reg.find(v) == val_to_reg.end()) {
                val_to_reg[v] = static_cast<int>(idx);
            }
        }
    }

    bool replay_prefix(
        const santa2026::Puzzle& puzzle,
        const std::vector<santa2026::Instruction>& prefix,
        std::unordered_set<uint64_t>& covered_out) {
        init_from_puzzle(puzzle);
        covered_out.clear();
        std::unordered_set<uint64_t> tset;
        for (int64_t t : puzzle.targets) tset.insert(static_cast<uint64_t>(t));

        for (int r = 0; r < num_regs; ++r) {
            if (defined[static_cast<std::size_t>(r)] && tset.count(regs[static_cast<std::size_t>(r)]) != 0U) {
                covered_out.insert(regs[static_cast<std::size_t>(r)]);
            }
        }

        for (const auto& ins : prefix) {
            if (ins.i < 0 || ins.i >= num_regs || ins.j < 0 || ins.j >= num_regs ||
                ins.d < 0 || ins.d >= num_regs) {
                return false;
            }
            if (!defined[static_cast<std::size_t>(ins.i)] || !defined[static_cast<std::size_t>(ins.j)]) {
                return false;
            }
            const uint64_t a = regs[static_cast<std::size_t>(ins.i)];
            const uint64_t b = regs[static_cast<std::size_t>(ins.j)];
            uint64_t out = 0ULL;
            if (!eval_op(char_to_op(ins.op), a, b, limit, out)) {
                return false;
            }
            write_reg(ins.d, out);
            if (tset.count(out) != 0U) {
                covered_out.insert(out);
            }
        }
        return true;
    }

    void write_reg(int rd, uint64_t val) {
        const std::size_t u = static_cast<std::size_t>(rd);
        const bool was_def = defined[u];
        const uint64_t old_val = regs[u];
        regs[u] = val;
        defined[u] = true;
        last_touch[u] = ++step_clock;

        if (was_def && old_val != val) {
            auto it = val_to_reg.find(old_val);
            if (it != val_to_reg.end() && it->second == rd) {
                // Check if another register still holds old_val
                int alt = -1;
                for (int r = 0; r < num_regs; ++r) {
                    if (r != rd && defined[static_cast<std::size_t>(r)] && regs[static_cast<std::size_t>(r)] == old_val) {
                        alt = r;
                        break;
                    }
                }
                if (alt >= 0) {
                    it->second = alt;
                } else {
                    val_to_reg.erase(it);
                }
            }
        }
        val_to_reg[val] = rd;
    }

    bool has_val(uint64_t v) const {
        return val_to_reg.find(v) != val_to_reg.end();
    }

    int reg_of(uint64_t v) const {
        auto it = val_to_reg.find(v);
        return (it == val_to_reg.end()) ? -1 : it->second;
    }

    std::vector<uint64_t> live_values() const {
        std::vector<uint64_t> out;
        out.reserve(static_cast<std::size_t>(num_regs));
        for (const auto& kv : val_to_reg) {
            out.push_back(kv.first);
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    // Choose a destination register: first free slot, else duplicate slot, else lowest-utility evictable slot.
    int pick_dest_reg(
        const std::unordered_set<uint64_t>& protected_vals,
        const std::vector<uint64_t>& rem_targets,
        int eviction_profile,
        std::mt19937_64& rng) const {
        // 1. Any undefined register
        for (int r = 0; r < num_regs; ++r) {
            if (!defined[static_cast<std::size_t>(r)]) return r;
        }
        // 2. Any register holding a duplicate value (non-canonical slot)
        for (int r = 0; r < num_regs; ++r) {
            const uint64_t v = regs[static_cast<std::size_t>(r)];
            auto it = val_to_reg.find(v);
            if (it != val_to_reg.end() && it->second != r) {
                return r;
            }
        }

        // 3. Bit-bucket balanced eviction among non-protected registers
        std::array<int, 16> bucket_cnt{};
        for (int r = 0; r < num_regs; ++r) {
            const int bkt = std::min(15, std::max(0, (bit_len(regs[static_cast<std::size_t>(r)]) - 1) / 4));
            ++bucket_cnt[static_cast<std::size_t>(bkt)];
        }

        int max_t_bits = 1;
        for (uint64_t t : rem_targets) {
            max_t_bits = std::max(max_t_bits, bit_len(t));
        }

        int best_r = -1;
        double best_evict_score = -1e18;  // higher => MORE willing to evict
        std::uniform_real_distribution<double> jitter(0.0, 0.35);

        for (int r = 0; r < num_regs; ++r) {
            const uint64_t v = regs[static_cast<std::size_t>(r)];
            if (protected_vals.count(v) != 0U) continue;

            const int bl = bit_len(v);
            const int bkt = std::min(15, std::max(0, (bl - 1) / 4));
            double ev = 0.0;

            // Strongly keep value 1 (useful for ±1 nudges and exact scaling)
            if (v == 1ULL) ev -= 25.0;
            else if (v <= 8ULL) ev -= 3.0;

            // Crowd penalty: evict from over-represented 4-bit buckets
            ev += 2.4 * static_cast<double>(bucket_cnt[static_cast<std::size_t>(bkt)]);

            // Age bonus: prefer evicting older untouched values
            const int age = step_clock - last_touch[static_cast<std::size_t>(r)];
            ev += 0.08 * static_cast<double>(std::min(age, 120));

            // Profile variations for multi-seed diversity
            if (eviction_profile == 1) {
                // Prefer preserving high-bit values near target band
                if (bl + 8 >= max_t_bits) ev -= 2.5;
            } else if (eviction_profile == 2) {
                // Prefer preserving mid-range multipliers (12..34b)
                if (bl >= 12 && bl <= 34) ev -= 2.0;
            }

            // Slight protection for values very close to an unsolved target
            for (uint64_t t : rem_targets) {
                const uint64_t diff = (t > v) ? (t - v) : (v - t);
                if (diff > 0ULL && bit_len(diff) + 10 <= bit_len(t)) {
                    ev -= 1.5;
                    break;
                }
            }

            ev += jitter(rng);
            if (ev > best_evict_score) {
                best_evict_score = ev;
                best_r = r;
            }
        }

        if (best_r < 0) {
            // Fallback (should never happen since |protected| <= 12 << 48)
            best_r = 0;
        }
        return best_r;
    }

    // Emit straight-line instructions for `steps`, updating pool in place.
    bool commit_steps(
        const std::vector<OpStep>& steps,
        const std::unordered_set<uint64_t>& external_protected,
        const std::vector<uint64_t>& rem_targets,
        int eviction_profile,
        std::mt19937_64& rng,
        std::vector<santa2026::Instruction>& prog_out) {
        const std::size_t ns = steps.size();
        for (std::size_t si = 0U; si < ns; ++si) {
            const OpStep& st = steps[si];
            if (has_val(st.out)) {
                const int r = reg_of(st.out);
                if (r >= 0) last_touch[static_cast<std::size_t>(r)] = ++step_clock;
                continue;
            }
            const int ri = reg_of(st.a);
            const int rj = reg_of(st.b);
            if (ri < 0 || rj < 0) return false;

            uint64_t chk = 0ULL;
            if (!eval_op(st.op, regs[static_cast<std::size_t>(ri)], regs[static_cast<std::size_t>(rj)], limit, chk) ||
                chk != st.out) {
                return false;
            }

            // Build protected set for remaining steps (note: ri and rj are read BEFORE rd is written,
            // so only protect operands needed by STRICTLY LATER steps si+1..ns-1!)
            std::unordered_set<uint64_t> prot = external_protected;
            for (std::size_t sj = si + 1U; sj < ns; ++sj) {
                prot.insert(steps[sj].a);
                prot.insert(steps[sj].b);
            }

            const int rd = pick_dest_reg(prot, rem_targets, eviction_profile, rng);
            prog_out.push_back(santa2026::Instruction{op_to_char(st.op), ri, rj, rd});
            last_touch[static_cast<std::size_t>(ri)] = ++step_clock;
            last_touch[static_cast<std::size_t>(rj)] = ++step_clock;
            write_reg(rd, st.out);
        }
        return true;
    }
};

// Exact Straight-Line Backward Dead-Code Elimination:
// Drops all instructions not needed to produce `target_vals` while keeping exact register indices
// of surviving instructions (guaranteed valid and peak_live <= original peak_live!).
inline std::vector<santa2026::Instruction> prune_dead_ops_straightline(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& program,
    const std::vector<uint64_t>& target_vals) {
    if (program.empty() || target_vals.empty()) return {};

    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    const int n_starts = static_cast<int>(puzzle.starting_values.size());
    const int n_ops = static_cast<int>(program.size());
    const int total_nodes = n_starts + n_ops;

    std::vector<uint64_t> node_val(static_cast<std::size_t>(total_nodes), 0ULL);
    std::vector<int> pred_a(static_cast<std::size_t>(total_nodes), -1);
    std::vector<int> pred_b(static_cast<std::size_t>(total_nodes), -1);

    std::array<int, santa2026::kMaxRegisters> cur_node{};
    cur_node.fill(-1);
    std::array<uint64_t, santa2026::kMaxRegisters> cur_val{};
    cur_val.fill(0ULL);

    std::unordered_set<uint64_t> start_vals;
    for (int i = 0; i < n_starts; ++i) {
        const uint64_t v = static_cast<uint64_t>(puzzle.starting_values[static_cast<std::size_t>(i)]);
        node_val[static_cast<std::size_t>(i)] = v;
        cur_node[static_cast<std::size_t>(i)] = i;
        cur_val[static_cast<std::size_t>(i)] = v;
        start_vals.insert(v);
    }

    std::unordered_map<uint64_t, std::vector<int>> val_producers;
    val_producers.reserve(static_cast<std::size_t>(n_ops) * 2U + 16U);

    for (int t = 0; t < n_ops; ++t) {
        const auto& ins = program[static_cast<std::size_t>(t)];
        if (ins.i < 0 || ins.i >= R || ins.j < 0 || ins.j >= R || ins.d < 0 || ins.d >= R) {
            return program;
        }
        const int na = cur_node[static_cast<std::size_t>(ins.i)];
        const int nb = cur_node[static_cast<std::size_t>(ins.j)];
        if (na < 0 || nb < 0) return program;

        uint64_t out = 0ULL;
        if (!eval_op(char_to_op(ins.op), cur_val[static_cast<std::size_t>(ins.i)],
                     cur_val[static_cast<std::size_t>(ins.j)], L, out)) {
            return program;
        }
        const int nid = n_starts + t;
        node_val[static_cast<std::size_t>(nid)] = out;
        pred_a[static_cast<std::size_t>(nid)] = na;
        pred_b[static_cast<std::size_t>(nid)] = nb;
        cur_node[static_cast<std::size_t>(ins.d)] = nid;
        cur_val[static_cast<std::size_t>(ins.d)] = out;
        val_producers[out].push_back(nid);
    }

    std::vector<uint8_t> alive(static_cast<std::size_t>(total_nodes), 0U);
    auto mark_cone = [&](int root) {
        std::vector<int> st;
        st.push_back(root);
        while (!st.empty()) {
            const int u = st.back();
            st.pop_back();
            if (u < 0 || alive[static_cast<std::size_t>(u)]) continue;
            alive[static_cast<std::size_t>(u)] = 1U;
            if (u >= n_starts) {
                st.push_back(pred_a[static_cast<std::size_t>(u)]);
                st.push_back(pred_b[static_cast<std::size_t>(u)]);
            }
        }
    };

    auto count_new_cone = [&](int root) -> int {
        std::vector<int> st;
        std::unordered_set<int> vis;
        st.push_back(root);
        int cnt = 0;
        while (!st.empty()) {
            const int u = st.back();
            st.pop_back();
            if (u < n_starts || alive[static_cast<std::size_t>(u)] || vis.count(u) != 0U) continue;
            vis.insert(u);
            ++cnt;
            st.push_back(pred_a[static_cast<std::size_t>(u)]);
            st.push_back(pred_b[static_cast<std::size_t>(u)]);
        }
        return cnt;
    };

    // Deduplicate target_vals
    std::vector<uint64_t> uniq_t = target_vals;
    std::sort(uniq_t.begin(), uniq_t.end());
    uniq_t.erase(std::unique(uniq_t.begin(), uniq_t.end()), uniq_t.end());

    // Pass 1: targets with a single producer
    std::vector<uint64_t> multi_t;
    for (uint64_t tv : uniq_t) {
        if (start_vals.count(tv) != 0U) continue;
        auto it = val_producers.find(tv);
        if (it == val_producers.end() || it->second.empty()) continue;
        if (it->second.size() == 1U) {
            mark_cone(it->second[0]);
        } else {
            multi_t.push_back(tv);
        }
    }

    // Pass 2: targets with multiple producers — pick producer with smallest newly added cone
    for (uint64_t tv : multi_t) {
        const auto& prods = val_producers[tv];
        int best_p = prods[0];
        int best_cost = std::numeric_limits<int>::max();
        for (int p : prods) {
            const int c = count_new_cone(p);
            if (c < best_cost) {
                best_cost = c;
                best_p = p;
                if (c == 0) break;
            }
        }
        mark_cone(best_p);
    }

    std::vector<santa2026::Instruction> out;
    out.reserve(program.size());
    for (int t = 0; t < n_ops; ++t) {
        if (alive[static_cast<std::size_t>(n_starts + t)]) {
            out.push_back(program[static_cast<std::size_t>(t)]);
        }
    }
    return out;
}

// Runs Straight-Line Backward DCE + SSA Value CSE + reg_sched compaction.
// Always verifies with santa2026::verify_program and returns the strictly best valid program on (length, peak_live_regs).
inline std::vector<santa2026::Instruction> compact_and_verify_program(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& raw_prog,
    uint64_t seed,
    santa2026::VerifyResult& best_vr_out,
    int* dce_saved_out = nullptr) {
    std::vector<uint64_t> all_targets;
    all_targets.reserve(puzzle.targets.size());
    for (int64_t t : puzzle.targets) all_targets.push_back(static_cast<uint64_t>(t));

    // Step 1: Straight-line backward DCE
    std::vector<santa2026::Instruction> best_prog = prune_dead_ops_straightline(puzzle, raw_prog, all_targets);
    santa2026::VerifyResult vr = santa2026::verify_program(puzzle, best_prog, true);
    if (!vr.valid) {
        // Fallback to raw_prog if anything unexpected happened
        best_prog = raw_prog;
        vr = santa2026::verify_program(puzzle, best_prog, true);
        if (dce_saved_out) *dce_saved_out = 0;
    } else {
        if (dce_saved_out) *dce_saved_out = static_cast<int>(raw_prog.size()) - static_cast<int>(best_prog.size());
    }
    best_vr_out = vr;
    if (!vr.valid || best_prog.empty()) return best_prog;

    // Step 2: Build CSE'd FixedDag and pack with reg_sched (0 extra recomputations, aiming for fewer ops or lower peak)
    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    const int n_starts = static_cast<int>(puzzle.starting_values.size());

    std::unordered_set<uint64_t> tset(all_targets.begin(), all_targets.end());
    std::unordered_map<uint64_t, int> val_to_node;
    std::array<int, santa2026::kMaxRegisters> cur_node{};
    cur_node.fill(-1);
    std::array<uint64_t, santa2026::kMaxRegisters> cur_val{};
    cur_val.fill(0ULL);

    reg_sched::FixedDag fd{};
    fd.start_node_ids.resize(static_cast<std::size_t>(n_starts), -1);

    for (int i = 0; i < n_starts; ++i) {
        const uint64_t v = static_cast<uint64_t>(puzzle.starting_values[static_cast<std::size_t>(i)]);
        const int nid = fd.num_nodes++;
        fd.values.push_back(v);
        fd.is_start.push_back(true);
        fd.is_target.push_back(tset.count(v) != 0U);
        fd.pred_a.push_back(-1);
        fd.pred_b.push_back(-1);
        fd.op.push_back(reg_sched::Op::Add);
        fd.any_defined_unit.push_back(false);
        fd.start_node_ids[static_cast<std::size_t>(i)] = nid;
        cur_node[static_cast<std::size_t>(i)] = nid;
        cur_val[static_cast<std::size_t>(i)] = v;
        if (val_to_node.find(v) == val_to_node.end()) val_to_node[v] = nid;
    }

    bool dag_ok = true;
    for (const auto& ins : best_prog) {
        const int na = cur_node[static_cast<std::size_t>(ins.i)];
        const int nb = cur_node[static_cast<std::size_t>(ins.j)];
        if (na < 0 || nb < 0) {
            dag_ok = false;
            break;
        }
        uint64_t out = 0ULL;
        const uint8_t opc = char_to_op(ins.op);
        if (!eval_op(opc, cur_val[static_cast<std::size_t>(ins.i)],
                     cur_val[static_cast<std::size_t>(ins.j)], L, out)) {
            dag_ok = false;
            break;
        }
        auto it = val_to_node.find(out);
        if (it != val_to_node.end()) {
            // CSE hit! Reuse existing SSA node
            cur_node[static_cast<std::size_t>(ins.d)] = it->second;
            cur_val[static_cast<std::size_t>(ins.d)] = out;
        } else {
            const int nid = fd.num_nodes++;
            fd.values.push_back(out);
            fd.is_start.push_back(false);
            fd.is_target.push_back(tset.count(out) != 0U);
            const bool is_unit = (out == 1ULL && opc == OP_DIV && na == nb);
            fd.pred_a.push_back(is_unit ? -1 : na);
            fd.pred_b.push_back(is_unit ? -1 : nb);
            fd.op.push_back(static_cast<reg_sched::Op>(opc));
            fd.any_defined_unit.push_back(is_unit);
            val_to_node[out] = nid;
            cur_node[static_cast<std::size_t>(ins.d)] = nid;
            cur_val[static_cast<std::size_t>(ins.d)] = out;
        }
    }

    if (dag_ok) {
        reg_sched::PuzzleSpec spec{};
        for (int64_t v : puzzle.starting_values) spec.starting_values.push_back(static_cast<uint64_t>(v));
        for (int64_t t : puzzle.targets) spec.targets.push_back(static_cast<uint64_t>(t));
        spec.value_limit = L;
        spec.num_registers = R;

        reg_sched::ScheduleOptions opts{};
        opts.mode = reg_sched::Mode::Fast;
        opts.target_registers = R;
        opts.early_stop_at_target = false;
        opts.allow_cross_recipes = true;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = false;
        opts.max_recomputations = 0;
        opts.time_budget_ms = 60.0;
        opts.seed = seed;

        auto sr = reg_sched::schedule_fixed_dag(spec, fd, opts);
        if (sr.feasible && sr.verified && !sr.program.empty()) {
            std::vector<santa2026::Instruction> cand;
            cand.reserve(sr.program.size());
            for (const auto& ins : sr.program) {
                cand.push_back(santa2026::Instruction{
                    reg_sched::op_to_char(ins.op),
                    static_cast<int>(ins.i),
                    static_cast<int>(ins.j),
                    static_cast<int>(ins.d)});
            }
            santa2026::VerifyResult cvr = santa2026::verify_program(puzzle, cand, true);
            if (cvr.valid && cvr.peak_live_regs <= R) {
                if (cvr.length < best_vr_out.length ||
                    (cvr.length == best_vr_out.length && cvr.peak_live_regs < best_vr_out.peak_live_regs)) {
                    best_prog = std::move(cand);
                    best_vr_out = cvr;
                }
            }
        }
    }

    return best_prog;
}

}  // namespace d3_twoptr
