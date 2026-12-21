#pragma once

#include "types.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace d3rs {

struct VerifyReport {
    bool valid = false;
    int length = 0;
    std::size_t byte_length = 0;
    int error_step = -1;
    std::string error;
    int targets_total = 0;
    int targets_covered = 0;
    int peak_live_regs = 0;
    int distinct_regs_used = 0;
    int dead_non_target_ops = 0;
    uint64_t max_value_seen = 0;
};

inline std::size_t decimal_len(int x) noexcept {
    if (x < 0) return 1 + decimal_len(-x);
    std::size_t d = 1;
    while (x >= 10) {
        ++d;
        x /= 10;
    }
    return d;
}

inline VerifyReport verify_exact(const Puzzle& p, const std::vector<Instruction>& prog) {
    VerifyReport rep;
    rep.length = static_cast<int>(prog.size());
    std::unordered_set<uint64_t> target_set(p.targets.begin(), p.targets.end());
    rep.targets_total = static_cast<int>(target_set.size());

    if (p.registers <= 0 || p.registers > kMaxRegisters) {
        rep.error = "Invalid register count";
        return rep;
    }
    if (static_cast<int>(p.starting_values.size()) > p.registers) {
        rep.error = "starting_values exceed registers";
        return rep;
    }
    if (rep.length > kMaxInstructions) {
        rep.error = "Program exceeds 4096 instructions";
        return rep;
    }

    // Exact serialized JSON byte length: ["+",i,j,d]
    std::size_t bytes = 2;  // []
    for (std::size_t idx = 0; idx < prog.size(); ++idx) {
        if (idx > 0) ++bytes;  // comma
        // ["+",i,j,d] -> 8 punctuation chars + digits(i) + digits(j) + digits(d)
        bytes += 8 + decimal_len(prog[idx].i) + decimal_len(prog[idx].j) + decimal_len(prog[idx].d);
    }
    rep.byte_length = bytes;
    if (bytes > kMaxProgramBytes) {
        rep.error = "Program exceeds 131072 UTF-8 bytes";
        return rep;
    }

    std::array<uint64_t, kMaxRegisters> regs{};
    uint64_t defined_mask = 0;
    std::unordered_set<uint64_t> covered;
    covered.reserve(target_set.size() * 2 + 1);

    for (std::size_t idx = 0; idx < p.starting_values.size(); ++idx) {
        uint64_t v = p.starting_values[idx];
        if (v < 1 || v > p.value_limit) {
            rep.error = "Invalid starting value";
            return rep;
        }
        regs[idx] = v;
        defined_mask |= (1ULL << idx);
        if (v > rep.max_value_seen) rep.max_value_seen = v;
        if (target_set.count(v)) covered.insert(v);
    }

    std::vector<uint8_t> newly_covered(prog.size(), 0);

    for (std::size_t t = 0; t < prog.size(); ++t) {
        const auto& ins = prog[t];
        if (ins.i < 0 || ins.i >= p.registers ||
            ins.j < 0 || ins.j >= p.registers ||
            ins.d < 0 || ins.d >= p.registers) {
            rep.error_step = static_cast<int>(t);
            rep.error = "Register index out of bounds";
            return rep;
        }
        if (((defined_mask >> ins.i) & 1ULL) == 0 ||
            ((defined_mask >> ins.j) & 1ULL) == 0) {
            rep.error_step = static_cast<int>(t);
            rep.error = "Read of undefined register";
            return rep;
        }
        uint64_t out = 0;
        if (!try_apply(ins.op, regs[static_cast<std::size_t>(ins.i)],
                       regs[static_cast<std::size_t>(ins.j)], p.value_limit, out)) {
            rep.error_step = static_cast<int>(t);
            rep.error = "Arithmetic rule violation";
            return rep;
        }
        regs[static_cast<std::size_t>(ins.d)] = out;
        defined_mask |= (1ULL << ins.d);
        if (out > rep.max_value_seen) rep.max_value_seen = out;
        if (target_set.count(out) && !covered.count(out)) {
            covered.insert(out);
            newly_covered[t] = 1;
        }
    }

    rep.targets_covered = static_cast<int>(covered.size());

    // Backward liveness analysis matching src/verifier.py exactly.
    uint64_t live_after = 0;
    uint64_t touched = 0;
    int peak_live = 0;
    int dead_non_target = 0;

    for (int t = rep.length - 1; t >= 0; --t) {
        const auto& ins = prog[static_cast<std::size_t>(t)];
        const uint64_t bi = 1ULL << ins.i;
        const uint64_t bj = 1ULL << ins.j;
        const uint64_t bd = 1ULL << ins.d;
        touched |= bi | bj | bd;

        bool d_read_later = (live_after & bd) != 0;
        if (!d_read_later && !newly_covered[static_cast<std::size_t>(t)]) {
            ++dead_non_target;
        }
        int write_width = std::popcount(live_after | bd);
        if (write_width > peak_live) peak_live = write_width;

        live_after &= ~bd;
        live_after |= bi | bj;
        int before_width = std::popcount(live_after);
        if (before_width > peak_live) peak_live = before_width;
    }

    rep.peak_live_regs = peak_live;
    rep.distinct_regs_used = std::popcount(touched);
    rep.dead_non_target_ops = dead_non_target;

    if (rep.targets_covered < rep.targets_total) {
        rep.error = "Uncovered targets remaining";
        return rep;
    }
    if (rep.peak_live_regs > p.registers) {
        rep.error = "Peak live registers exceed limit";
        return rep;
    }
    rep.valid = true;
    return rep;
}

// Exact backward dead-code elimination preserving full register semantics.
// Iterates to fixed point: removes any step t whose written register d is never
// read before being overwritten AND does not cover any new target.
inline std::vector<Instruction> eliminate_dead_ops(
    const Puzzle& p,
    const std::vector<Instruction>& prog) {
    std::vector<Instruction> cur = prog;
    std::unordered_set<uint64_t> target_set(p.targets.begin(), p.targets.end());

    while (!cur.empty()) {
        std::array<uint64_t, kMaxRegisters> regs{};
        std::unordered_set<uint64_t> covered;
        for (std::size_t idx = 0; idx < p.starting_values.size(); ++idx) {
            regs[idx] = p.starting_values[idx];
            if (target_set.count(regs[idx])) covered.insert(regs[idx]);
        }
        std::vector<uint8_t> covers_new(cur.size(), 0);
        for (std::size_t t = 0; t < cur.size(); ++t) {
            uint64_t out = 0;
            bool ok = try_apply(cur[t].op, regs[static_cast<std::size_t>(cur[t].i)],
                                regs[static_cast<std::size_t>(cur[t].j)], p.value_limit, out);
            if (!ok) return cur;
            regs[static_cast<std::size_t>(cur[t].d)] = out;
            if (target_set.count(out) && !covered.count(out)) {
                covered.insert(out);
                covers_new[t] = 1;
            }
        }

        // Wait: removing a write to reg d could change the value of reg d if an earlier
        // instruction wrote to d and a later instruction reads d. Actually, if d is NOT in
        // live_after at step t, then NO later instruction reads reg d before reg d is
        // overwritten (or program ends)! So removing step t is 100% semantically safe!
        uint64_t live_after = 0;
        std::vector<uint8_t> keep(cur.size(), 1);
        bool removed_any = false;
        for (int t = static_cast<int>(cur.size()) - 1; t >= 0; --t) {
            const auto& ins = cur[static_cast<std::size_t>(t)];
            const uint64_t bi = 1ULL << ins.i;
            const uint64_t bj = 1ULL << ins.j;
            const uint64_t bd = 1ULL << ins.d;
            bool d_read_later = (live_after & bd) != 0;
            if (!d_read_later && !covers_new[static_cast<std::size_t>(t)]) {
                keep[static_cast<std::size_t>(t)] = 0;
                removed_any = true;
            } else {
                live_after &= ~bd;
                live_after |= bi | bj;
            }
        }
        if (!removed_any) break;
        std::vector<Instruction> next;
        next.reserve(cur.size());
        for (std::size_t t = 0; t < cur.size(); ++t) {
            if (keep[t]) next.push_back(cur[t]);
        }
        // Only accept if verified strictly valid.
        if (verify_exact(p, next).valid) {
            cur = std::move(next);
        } else {
            break;
        }
    }
    return cur;
}

}  // namespace d3rs
