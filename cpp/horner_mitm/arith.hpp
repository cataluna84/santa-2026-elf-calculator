#pragma once

// Clean-room 64-bit / __uint128_t arithmetic, fast exact-divisibility tables,
// flat open-addressing hash map, CSV/JSON I/O, SSA/Belady register allocator,
// direct hardware-register in-place splicer, and dual verification for cpp/horner_mitm.

#include "../include/verifier.hpp"
#include "../scheduler/reg_sched.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace horner_mitm {

__extension__ using u128 = unsigned __int128;
__extension__ using i128 = __int128;

using Op = reg_sched::Op;
using reg_sched::eval_op;

inline constexpr int bit_len(uint64_t x) noexcept {
    return x == 0 ? 0 : (64 - std::countl_zero(x));
}

inline constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t fnv1a_hash(std::string_view s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

inline constexpr bool mul_fits(uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) noexcept {
    if (a == 0 || b == 0) return false;
    u128 p = static_cast<u128>(a) * static_cast<u128>(b);
    if (p == 0 || p > static_cast<u128>(limit)) return false;
    out = static_cast<uint64_t>(p);
    return true;
}

inline constexpr bool add_fits(uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) noexcept {
    if (a == 0 || b == 0) return false;
    u128 s = static_cast<u128>(a) + static_cast<u128>(b);
    if (s == 0 || s > static_cast<u128>(limit)) return false;
    out = static_cast<uint64_t>(s);
    return true;
}

// Granlund-Montgomery branchless exact divisibility + quotient in ~3 cycles (zero div instruction).
struct FastExactDiv {
    uint64_t d = 1;       // original divisor >= 1
    uint64_t inv = 1;     // modular inverse of odd part mod 2^64
    uint64_t max_q = 0;   // UINT64_MAX / odd_part
    uint64_t tz_mask = 0; // (1ULL << shift) - 1
    uint8_t shift = 0;    // countr_zero(d)

    static FastExactDiv make(uint64_t divisor) noexcept {
        FastExactDiv fd;
        fd.d = divisor;
        if (divisor <= 1) {
            fd.inv = 1;
            fd.max_q = std::numeric_limits<uint64_t>::max();
            fd.tz_mask = 0;
            fd.shift = 0;
            return fd;
        }
        int tz = std::countr_zero(divisor);
        fd.shift = static_cast<uint8_t>(tz);
        fd.tz_mask = (tz == 0) ? 0ULL : ((uint64_t{1} << tz) - 1ULL);
        uint64_t odd = divisor >> tz;
        uint64_t inv = odd;
        for (int k = 0; k < 6; ++k) {
            inv *= (uint64_t{2} - odd * inv);
        }
        fd.inv = inv;
        fd.max_q = std::numeric_limits<uint64_t>::max() / odd;
        return fd;
    }

    inline bool divides(uint64_t x, uint64_t& q_out) const noexcept {
        if ((x & tz_mask) != 0) return false;
        uint64_t q = (x >> shift) * inv;
        if (q > max_q) return false;
        q_out = q;
        return true;
    }
};

// Open-addressing flat hash map for positive uint64_t keys (0 = empty sentinel).
template <typename V>
class FlatU64Map {
public:
    FlatU64Map() = default;

    void reserve(std::size_t expected) {
        std::size_t cap = 64;
        while (cap < expected * 2) cap <<= 1;
        if (cap <= keys_.size()) return;
        rehash(cap);
    }

    void clear() {
        std::fill(keys_.begin(), keys_.end(), uint64_t{0});
        size_ = 0;
    }

    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }

    V* find(uint64_t key) noexcept {
        if (key == 0 || keys_.empty()) return nullptr;
        std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == key) return &vals_[idx];
            if (k == 0) return nullptr;
            idx = (idx + 1) & mask_;
        }
    }

    const V* find(uint64_t key) const noexcept {
        if (key == 0 || keys_.empty()) return nullptr;
        std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == key) return &vals_[idx];
            if (k == 0) return nullptr;
            idx = (idx + 1) & mask_;
        }
    }

    bool contains(uint64_t key) const noexcept { return find(key) != nullptr; }

    bool emplace_if_absent(uint64_t key, const V& val) {
        if (key == 0) return false;
        if (keys_.empty()) {
            rehash(1024);
        } else if ((size_ + 1) * 10 >= keys_.size() * 7) {
            rehash(keys_.size() << 1);
        }
        std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == key) return false;
            if (k == 0) {
                keys_[idx] = key;
                vals_[idx] = val;
                ++size_;
                return true;
            }
            idx = (idx + 1) & mask_;
        }
    }

    void insert_or_assign(uint64_t key, const V& val) {
        if (key == 0) return;
        if (keys_.empty()) {
            rehash(1024);
        } else if ((size_ + 1) * 10 >= keys_.size() * 7) {
            rehash(keys_.size() << 1);
        }
        std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == key) {
                vals_[idx] = val;
                return;
            }
            if (k == 0) {
                keys_[idx] = key;
                vals_[idx] = val;
                ++size_;
                return;
            }
            idx = (idx + 1) & mask_;
        }
    }

    template <typename Fn>
    void for_each(Fn&& fn) const {
        for (std::size_t i = 0; i < keys_.size(); ++i) {
            if (keys_[i] != 0) fn(keys_[i], vals_[i]);
        }
    }

private:
    void rehash(std::size_t new_cap) {
        std::vector<uint64_t> old_k = std::move(keys_);
        std::vector<V> old_v = std::move(vals_);
        keys_.assign(new_cap, uint64_t{0});
        vals_.resize(new_cap);
        mask_ = new_cap - 1;
        size_ = 0;
        for (std::size_t i = 0; i < old_k.size(); ++i) {
            if (old_k[i] != 0) {
                std::size_t idx = static_cast<std::size_t>(splitmix64(old_k[i])) & mask_;
                while (keys_[idx] != 0) idx = (idx + 1) & mask_;
                keys_[idx] = old_k[i];
                vals_[idx] = std::move(old_v[i]);
                ++size_;
            }
        }
    }

    std::vector<uint64_t> keys_;
    std::vector<V> vals_;
    std::size_t mask_ = 0;
    std::size_t size_ = 0;
};

struct RecipeStep {
    uint64_t val = 0;
    uint64_t a = 0;
    uint64_t b = 0;
    Op op = Op::Add;
};

struct PuzzleRecord {
    std::string id;
    reg_sched::PuzzleSpec spec;
    santa2026::Puzzle verifier_puzzle;
    int max_target_bits = 0;
    int sum_target_bits = 0;
};

struct DualVerifyOutcome {
    bool valid = false;
    int length = 0;
    int peak_live_regs = 0;
    int distinct_regs_used = 0;
    int dead_non_target_ops = 0;
    std::size_t byte_length = 0;
    std::string error;
};

inline std::vector<santa2026::Instruction> to_verifier_program(
    const std::vector<reg_sched::Instruction>& prog) {
    std::vector<santa2026::Instruction> out;
    out.reserve(prog.size());
    for (const auto& ins : prog) {
        out.push_back(santa2026::Instruction{
            reg_sched::op_to_char(ins.op),
            static_cast<int>(ins.i),
            static_cast<int>(ins.j),
            static_cast<int>(ins.d)
        });
    }
    return out;
}

inline std::vector<reg_sched::Instruction> to_sched_program(
    const std::vector<santa2026::Instruction>& prog) {
    std::vector<reg_sched::Instruction> out;
    out.reserve(prog.size());
    for (const auto& ins : prog) {
        Op op = Op::Add;
        reg_sched::char_to_op(ins.op, op);
        out.push_back(reg_sched::Instruction{
            op,
            static_cast<uint8_t>(ins.i),
            static_cast<uint8_t>(ins.j),
            static_cast<uint8_t>(ins.d)
        });
    }
    return out;
}

inline DualVerifyOutcome strict_verify_program(
    const PuzzleRecord& pz,
    const std::vector<reg_sched::Instruction>& rs_prog) {
    DualVerifyOutcome out;
    reg_sched::VerifyResult rv = reg_sched::verify_program(
        pz.spec, rs_prog, pz.spec.num_registers, true);
    if (!rv.ok) {
        out.error = "reg_sched::verify_program failed: " + rv.error;
        return out;
    }
    std::vector<santa2026::Instruction> vprog = to_verifier_program(rs_prog);
    std::string canonical = santa2026::serialize_program(vprog);
    santa2026::VerifyResult sv = santa2026::verify_program_json(
        pz.verifier_puzzle, canonical, true);
    if (!sv.valid) {
        out.error = "santa2026::verify_program_json failed: " + sv.error;
        return out;
    }
    out.valid = true;
    out.length = sv.length;
    out.peak_live_regs = sv.peak_live_regs;
    out.distinct_regs_used = sv.distinct_regs_used;
    out.dead_non_target_ops = sv.dead_non_target_ops;
    out.byte_length = sv.byte_length;
    return out;
}

// ============================================================================
// SSA / Belady Register Allocation & Direct Hardware-Register In-Place Splicing
// ============================================================================

struct SchedOutcome {
    bool valid = false;
    int length = 0;
    int peak_live_regs = 0;
    std::vector<reg_sched::Instruction> program;
    std::string error;
};

inline std::vector<RecipeStep> prune_recipe_dag(
    const reg_sched::PuzzleSpec& spec,
    const std::vector<RecipeStep>& steps) {
    FlatU64Map<int> start_set;
    start_set.reserve(spec.starting_values.size() + 8);
    for (uint64_t s : spec.starting_values) start_set.emplace_if_absent(s, 1);

    std::vector<RecipeStep> dedup;
    dedup.reserve(steps.size());
    FlatU64Map<int> def_idx;
    def_idx.reserve(steps.size() + 32);

    for (const auto& st : steps) {
        if (st.val == 0 || start_set.contains(st.val) || def_idx.contains(st.val)) continue;
        if (!start_set.contains(st.a) && !def_idx.contains(st.a)) continue;
        if (!start_set.contains(st.b) && !def_idx.contains(st.b)) continue;
        uint64_t check = 0;
        if (!eval_op(st.op, st.a, st.b, spec.value_limit, check) || check != st.val) continue;
        def_idx.emplace_if_absent(st.val, static_cast<int>(dedup.size()));
        dedup.push_back(st);
    }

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

inline SchedOutcome fast_belady_allocate(
    const PuzzleRecord& pz,
    const std::vector<RecipeStep>& pruned) {
    SchedOutcome out;
    const int n_regs = pz.spec.num_registers;
    const int m = static_cast<int>(pruned.size());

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

    std::vector<int> last_use(node_val.size(), -1);
    for (int t = 0; t < m; ++t) {
        last_use[static_cast<std::size_t>(step_a[static_cast<std::size_t>(t)])] = t;
        last_use[static_cast<std::size_t>(step_b[static_cast<std::size_t>(t)])] = t;
    }

    std::vector<int> reg_holds(static_cast<std::size_t>(n_regs), -1);
    std::vector<int> node_reg(node_val.size(), -1);
    for (std::size_t i = 0; i < start_reg_node.size(); ++i) {
        int nid = start_reg_node[i];
        if (node_reg[static_cast<std::size_t>(nid)] < 0) {
            reg_holds[i] = nid;
            node_reg[static_cast<std::size_t>(nid)] = static_cast<int>(i);
        }
    }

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

        if (last_use[static_cast<std::size_t>(na)] == t) {
            node_reg[static_cast<std::size_t>(na)] = -1;
            reg_holds[static_cast<std::size_t>(ra)] = -1;
        }
        if (last_use[static_cast<std::size_t>(nb)] == t) {
            node_reg[static_cast<std::size_t>(nb)] = -1;
            reg_holds[static_cast<std::size_t>(rb)] = -1;
        }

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
        opts.time_budget_ms = 200.0;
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

// Allocate a valid register-level program for a partial RecipeStep sequence
// (where some targets were ripped out), preserving exact step order.
inline bool allocate_partial_program(
    const reg_sched::PuzzleSpec& spec,
    const std::vector<RecipeStep>& steps,
    std::vector<reg_sched::Instruction>& out_prog) {
    out_prog.clear();
    const int n_regs = spec.num_registers;
    const int m = static_cast<int>(steps.size());

    FlatU64Map<int> val_to_node;
    val_to_node.reserve(spec.starting_values.size() + steps.size() + 32);
    std::vector<uint64_t> node_val;
    node_val.reserve(spec.starting_values.size() + steps.size());

    std::vector<int> start_reg_node(spec.starting_values.size(), -1);
    for (std::size_t i = 0; i < spec.starting_values.size(); ++i) {
        uint64_t sv = spec.starting_values[i];
        if (int* ex = val_to_node.find(sv)) {
            start_reg_node[i] = *ex;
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
        int* ia = val_to_node.find(steps[static_cast<std::size_t>(t)].a);
        int* ib = val_to_node.find(steps[static_cast<std::size_t>(t)].b);
        if (!ia || !ib) return false;
        step_a[static_cast<std::size_t>(t)] = *ia;
        step_b[static_cast<std::size_t>(t)] = *ib;
        int nid = static_cast<int>(node_val.size());
        node_val.push_back(steps[static_cast<std::size_t>(t)].val);
        val_to_node.insert_or_assign(steps[static_cast<std::size_t>(t)].val, nid);
        step_node[static_cast<std::size_t>(t)] = nid;
    }

    std::vector<int> last_use(node_val.size(), -1);
    for (int t = 0; t < m; ++t) {
        last_use[static_cast<std::size_t>(step_a[static_cast<std::size_t>(t)])] = t;
        last_use[static_cast<std::size_t>(step_b[static_cast<std::size_t>(t)])] = t;
    }

    std::vector<int> reg_holds(static_cast<std::size_t>(n_regs), -1);
    std::vector<int> node_reg(node_val.size(), -1);
    for (std::size_t i = 0; i < start_reg_node.size(); ++i) {
        int nid = start_reg_node[i];
        if (node_reg[static_cast<std::size_t>(nid)] < 0) {
            reg_holds[i] = nid;
            node_reg[static_cast<std::size_t>(nid)] = static_cast<int>(i);
        }
    }
    for (int r = 0; r < n_regs; ++r) {
        int nid = reg_holds[static_cast<std::size_t>(r)];
        if (nid >= 0 && last_use[static_cast<std::size_t>(nid)] < 0) {
            if (node_reg[static_cast<std::size_t>(nid)] == r) {
                node_reg[static_cast<std::size_t>(nid)] = -1;
            }
            reg_holds[static_cast<std::size_t>(r)] = -1;
        }
    }

    out_prog.reserve(static_cast<std::size_t>(m));
    for (int t = 0; t < m; ++t) {
        int na = step_a[static_cast<std::size_t>(t)];
        int nb = step_b[static_cast<std::size_t>(t)];
        int nd = step_node[static_cast<std::size_t>(t)];
        int ra = node_reg[static_cast<std::size_t>(na)];
        int rb = node_reg[static_cast<std::size_t>(nb)];
        if (ra < 0 || rb < 0) return false;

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
        if (rd < 0) return false;

        out_prog.push_back(reg_sched::Instruction{
            steps[static_cast<std::size_t>(t)].op,
            static_cast<uint8_t>(ra),
            static_cast<uint8_t>(rb),
            static_cast<uint8_t>(rd)
        });

        if (last_use[static_cast<std::size_t>(na)] == t) {
            node_reg[static_cast<std::size_t>(na)] = -1;
            reg_holds[static_cast<std::size_t>(ra)] = -1;
        }
        if (last_use[static_cast<std::size_t>(nb)] == t) {
            node_reg[static_cast<std::size_t>(nb)] = -1;
            reg_holds[static_cast<std::size_t>(rb)] = -1;
        }
        if (last_use[static_cast<std::size_t>(nd)] > t) {
            reg_holds[static_cast<std::size_t>(rd)] = nd;
            node_reg[static_cast<std::size_t>(nd)] = rd;
        } else {
            reg_holds[static_cast<std::size_t>(rd)] = -1;
            node_reg[static_cast<std::size_t>(nd)] = -1;
        }
    }
    return true;
}

// Compute live-in register bitmask before every instruction t in [0..m] of a register program.
inline std::vector<uint64_t> compute_reg_live_in(
    const std::vector<reg_sched::Instruction>& prog) {
    const std::size_t m = prog.size();
    std::vector<uint64_t> live_in(m + 1, 0);
    uint64_t live = 0;
    for (int t = static_cast<int>(m) - 1; t >= 0; --t) {
        const auto& ins = prog[static_cast<std::size_t>(t)];
        uint64_t bi = uint64_t{1} << ins.i;
        uint64_t bj = uint64_t{1} << ins.j;
        uint64_t bd = uint64_t{1} << ins.d;
        live = (live & ~bd) | bi | bj;
        live_in[static_cast<std::size_t>(t)] = live;
    }
    return live_in;
}

// Hardware register file snapshot right before instruction t_pos of rem_prog.
struct RegFileSnapshot {
    std::array<uint64_t, 64> regs{};
    uint64_t defined_mask = 0;
    uint64_t live_mask = 0;
    int num_regs = 48;
};

inline RegFileSnapshot snapshot_reg_file(
    const reg_sched::PuzzleSpec& spec,
    const std::vector<reg_sched::Instruction>& prog,
    const std::vector<uint64_t>& live_in,
    std::size_t t_pos) {
    RegFileSnapshot snap;
    snap.num_regs = spec.num_registers;
    for (std::size_t i = 0; i < spec.starting_values.size(); ++i) {
        snap.regs[i] = spec.starting_values[i];
        snap.defined_mask |= (uint64_t{1} << i);
    }
    const std::size_t stop = std::min(t_pos, prog.size());
    for (std::size_t t = 0; t < stop; ++t) {
        const auto& ins = prog[t];
        uint64_t v = 0;
        eval_op(ins.op, snap.regs[ins.i], snap.regs[ins.j], spec.value_limit, v);
        snap.regs[ins.d] = v;
        snap.defined_mask |= (uint64_t{1} << ins.d);
    }
    snap.live_mask = (stop < live_in.size()) ? live_in[stop] : 0ULL;
    return snap;
}

// Directly splice a chain of RecipeSteps into rem_prog at t_pos without touching any register
// in snap.live_mask! Exploits dead-but-still-present register values for FREE (0 peak overhead).
inline SchedOutcome try_direct_reg_splice(
    const PuzzleRecord& pz,
    const std::vector<reg_sched::Instruction>& rem_prog,
    const RegFileSnapshot& snap,
    std::size_t t_pos,
    const std::vector<RecipeStep>& chain) {
    SchedOutcome out;
    const int n_regs = pz.spec.num_registers;

    std::array<uint64_t, 64> cur_val = snap.regs;
    uint64_t cur_def = snap.defined_mask;
    const uint64_t protected_mask = snap.live_mask;

    // Precompute which values from the initial register file are needed at or after step s of chain
    const int clen = static_cast<int>(chain.size());
    std::vector<reg_sched::Instruction> spliced_chain;
    spliced_chain.reserve(chain.size());

    auto find_reg_holding = [&](uint64_t val) -> int {
        // Prefer a protected register first (never clobbered), else any defined register holding val
        for (int r = 0; r < n_regs; ++r) {
            uint64_t b = uint64_t{1} << r;
            if ((cur_def & b) && (protected_mask & b) && cur_val[static_cast<std::size_t>(r)] == val) {
                return r;
            }
        }
        for (int r = 0; r < n_regs; ++r) {
            uint64_t b = uint64_t{1} << r;
            if ((cur_def & b) && cur_val[static_cast<std::size_t>(r)] == val) {
                return r;
            }
        }
        return -1;
    };

    for (int s = 0; s < clen; ++s) {
        const auto& st = chain[static_cast<std::size_t>(s)];
        // If value already in a register, skip emitting (can save ops if already present)
        if (find_reg_holding(st.val) >= 0) continue;

        int ra = find_reg_holding(st.a);
        int rb = find_reg_holding(st.b);
        if (ra < 0 || rb < 0) {
            out.error = "Direct splice missing operand in register file";
            return out;
        }

        // Compute which values are needed by subsequent chain steps (s+1 .. clen-1)
        auto is_val_needed_later = [&](uint64_t v) -> bool {
            for (int k = s + 1; k < clen; ++k) {
                if (chain[static_cast<std::size_t>(k)].a == v ||
                    chain[static_cast<std::size_t>(k)].b == v) {
                    return true;
                }
            }
            return false;
        };

        // Pick a writable scratch register rd (NOT in protected_mask):
        // Priority 1: Undefined register (never defined yet).
        // Priority 2: Non-protected register whose value is NOT needed later in chain (or duplicated elsewhere).
        int rd = -1;
        for (int r = 0; r < n_regs; ++r) {
            uint64_t b = uint64_t{1} << r;
            if ((protected_mask & b) == 0 && (cur_def & b) == 0) {
                rd = r;
                break;
            }
        }
        if (rd < 0) {
            for (int r = 0; r < n_regs; ++r) {
                uint64_t b = uint64_t{1} << r;
                if ((protected_mask & b) != 0) continue;
                uint64_t rv = cur_val[static_cast<std::size_t>(r)];
                if (!is_val_needed_later(rv)) {
                    rd = r;
                    break;
                }
                // Or if another register also holds rv
                bool dup = false;
                for (int r2 = 0; r2 < n_regs; ++r2) {
                    if (r2 != r && (cur_def & (uint64_t{1} << r2)) &&
                        cur_val[static_cast<std::size_t>(r2)] == rv) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    rd = r;
                    break;
                }
            }
        }
        if (rd < 0) {
            out.error = "Direct splice out of scratch registers";
            return out;
        }

        uint64_t chk = 0;
        if (!eval_op(st.op, cur_val[static_cast<std::size_t>(ra)],
                     cur_val[static_cast<std::size_t>(rb)], pz.spec.value_limit, chk) ||
            chk != st.val) {
            out.error = "Direct splice arithmetic mismatch";
            return out;
        }

        spliced_chain.push_back(reg_sched::Instruction{
            st.op, static_cast<uint8_t>(ra), static_cast<uint8_t>(rb), static_cast<uint8_t>(rd)
        });
        cur_val[static_cast<std::size_t>(rd)] = st.val;
        cur_def |= (uint64_t{1} << rd);
    }

    std::vector<reg_sched::Instruction> full;
    full.reserve(rem_prog.size() + spliced_chain.size());
    const std::size_t cut = std::min(t_pos, rem_prog.size());
    full.insert(full.end(), rem_prog.begin(), rem_prog.begin() + static_cast<std::ptrdiff_t>(cut));
    full.insert(full.end(), spliced_chain.begin(), spliced_chain.end());
    full.insert(full.end(), rem_prog.begin() + static_cast<std::ptrdiff_t>(cut), rem_prog.end());

    DualVerifyOutcome dv = strict_verify_program(pz, full);
    if (!dv.valid) {
        out.error = dv.error;
        return out;
    }
    out.valid = true;
    out.length = dv.length;
    out.peak_live_regs = dv.peak_live_regs;
    out.program = std::move(full);
    return out;
}

// ============================================================================
// RFC-4180 CSV & Lightweight ID / Program Parsers
// ============================================================================

inline std::vector<std::string> parse_csv_line(const std::string& line) {
    std::vector<std::string> cols;
    std::string cur;
    bool in_quotes = false;
    const std::size_t n = line.size();
    for (std::size_t i = 0; i < n; ++i) {
        char c = line[i];
        if (in_quotes) {
            if (c == '"') {
                if (i + 1 < n && line[i + 1] == '"') {
                    cur.push_back('"');
                    ++i;
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push_back(c);
            }
        } else {
            if (c == '"') {
                in_quotes = true;
            } else if (c == ',') {
                cols.push_back(std::move(cur));
                cur.clear();
            } else if (c == '\r') {
                // ignore CR
            } else {
                cur.push_back(c);
            }
        }
    }
    cols.push_back(std::move(cur));
    return cols;
}

inline std::string csv_escape_field(const std::string& s) {
    bool needs_quote = false;
    for (char c : s) {
        if (c == '"' || c == ',' || c == '\n' || c == '\r') {
            needs_quote = true;
            break;
        }
    }
    if (!needs_quote) return s;
    std::string out;
    out.reserve(s.size() + 16);
    out.push_back('"');
    for (char c : s) {
        if (c == '"') out.push_back('"');
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

inline std::vector<uint64_t> parse_u64_list(std::string_view s) {
    std::vector<uint64_t> out;
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        while (i < n && !std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
        if (i >= n) break;
        uint64_t v = 0;
        while (i < n && std::isdigit(static_cast<unsigned char>(s[i]))) {
            v = v * 10ULL + static_cast<uint64_t>(s[i] - '0');
            ++i;
        }
        out.push_back(v);
    }
    return out;
}

inline bool load_puzzles_csv(
    const std::string& path,
    std::vector<PuzzleRecord>& out_records,
    std::unordered_map<std::string, std::size_t>& id_to_idx,
    std::string& err) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        err = "Failed to open puzzles CSV: " + path;
        return false;
    }
    std::string header_line;
    if (!std::getline(ifs, header_line)) {
        err = "Empty puzzles CSV: " + path;
        return false;
    }
    auto header = parse_csv_line(header_line);
    auto find_col = [&](const std::string& name) -> int {
        for (std::size_t i = 0; i < header.size(); ++i) {
            if (header[i] == name) return static_cast<int>(i);
        }
        return -1;
    };
    int c_id = find_col("id");
    int c_starts = find_col("starting_values");
    int c_targets = find_col("targets");
    int c_limit = find_col("value_limit");
    int c_regs = find_col("registers");
    if (c_id < 0 || c_starts < 0 || c_targets < 0 || c_limit < 0 || c_regs < 0) {
        err = "Missing required columns in puzzles CSV: " + path;
        return false;
    }

    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_line(line);
        int req = std::max({c_id, c_starts, c_targets, c_limit, c_regs});
        if (static_cast<int>(cols.size()) <= req) continue;
        PuzzleRecord rec;
        rec.id = cols[static_cast<std::size_t>(c_id)];
        rec.spec.starting_values = parse_u64_list(cols[static_cast<std::size_t>(c_starts)]);
        rec.spec.targets = parse_u64_list(cols[static_cast<std::size_t>(c_targets)]);
        rec.spec.value_limit = std::stoull(cols[static_cast<std::size_t>(c_limit)]);
        rec.spec.num_registers = std::stoi(cols[static_cast<std::size_t>(c_regs)]);

        rec.verifier_puzzle.id = rec.id;
        rec.verifier_puzzle.value_limit = static_cast<int64_t>(rec.spec.value_limit);
        rec.verifier_puzzle.registers = rec.spec.num_registers;
        rec.verifier_puzzle.starting_values.reserve(rec.spec.starting_values.size());
        for (uint64_t v : rec.spec.starting_values) {
            rec.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        }
        rec.verifier_puzzle.targets.reserve(rec.spec.targets.size());
        for (uint64_t t : rec.spec.targets) {
            rec.verifier_puzzle.targets.push_back(static_cast<int64_t>(t));
            int bl = bit_len(t);
            if (bl > rec.max_target_bits) rec.max_target_bits = bl;
            rec.sum_target_bits += bl;
        }
        id_to_idx[rec.id] = out_records.size();
        out_records.push_back(std::move(rec));
    }
    return true;
}

inline bool load_programs_csv(
    const std::string& path,
    std::unordered_map<std::string, std::vector<reg_sched::Instruction>>& out_progs,
    std::string& err) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        err = "Failed to open programs CSV: " + path;
        return false;
    }
    std::string header_line;
    if (!std::getline(ifs, header_line)) {
        err = "Empty programs CSV: " + path;
        return false;
    }
    auto header = parse_csv_line(header_line);
    int c_id = -1, c_prog = -1;
    for (std::size_t i = 0; i < header.size(); ++i) {
        if (header[i] == "id") c_id = static_cast<int>(i);
        if (header[i] == "program") c_prog = static_cast<int>(i);
    }
    if (c_id < 0 || c_prog < 0) {
        err = "Missing id/program columns in CSV: " + path;
        return false;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_line(line);
        if (static_cast<int>(cols.size()) <= std::max(c_id, c_prog)) continue;
        std::string pid = cols[static_cast<std::size_t>(c_id)];
        std::string pjson = cols[static_cast<std::size_t>(c_prog)];
        std::vector<santa2026::Instruction> vprog;
        std::string perr;
        if (!santa2026::parse_program_json(pjson, vprog, perr)) {
            err = "Failed parsing program for " + pid + ": " + perr;
            return false;
        }
        out_progs[pid] = to_sched_program(vprog);
    }
    return true;
}

inline std::vector<std::string> load_ids_arg(const std::string& arg) {
    std::vector<std::string> ids;
    if (arg.empty()) return ids;
    if (std::filesystem::is_regular_file(arg)) {
        std::ifstream ifs(arg);
        std::string line;
        while (std::getline(ifs, line)) {
            std::size_t a = 0, b = line.size();
            while (a < b && std::isspace(static_cast<unsigned char>(line[a]))) ++a;
            while (b > a && std::isspace(static_cast<unsigned char>(line[b - 1]))) --b;
            if (b > a && line[a] != '#') {
                ids.push_back(line.substr(a, b - a));
            }
        }
        return ids;
    }
    std::string cur;
    for (char c : arg) {
        if (c == ',') {
            if (!cur.empty()) {
                ids.push_back(cur);
                cur.clear();
            }
        } else if (!std::isspace(static_cast<unsigned char>(c))) {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) ids.push_back(cur);
    return ids;
}

inline bool write_programs_csv(
    const std::string& path,
    const std::vector<std::pair<std::string, std::vector<reg_sched::Instruction>>>& rows,
    std::string& err) {
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        err = "Failed to open output CSV for write: " + path;
        return false;
    }
    ofs << "id,program\n";
    for (const auto& [pid, prog] : rows) {
        std::string pjson = santa2026::serialize_program(to_verifier_program(prog));
        ofs << csv_escape_field(pid) << "," << csv_escape_field(pjson) << "\n";
    }
    return static_cast<bool>(ofs);
}

}  // namespace horner_mitm
