#pragma once

#include "io.hpp"
#include "types.hpp"

#include <array>
#include <string>
#include <unordered_set>

namespace elf {

struct VerifyResult {
    bool ok = false;
    std::string error;
    size_t instr_count = 0;
    size_t byte_len = 0;
};

inline VerifyResult verify_program(const Puzzle& p, const Program& prog) {
    VerifyResult res;
    res.instr_count = prog.size();
    if (prog.size() > MAX_INSTRS) {
        res.error = "Too many instructions: " + std::to_string(prog.size());
        return res;
    }
    if (p.registers <= 0 || p.registers > MAX_REGS) {
        res.error = "Unsupported register count: " + std::to_string(p.registers);
        return res;
    }
    if (static_cast<int>(p.starting_values.size()) > p.registers) {
        res.error = "More starting values than registers";
        return res;
    }

    std::array<uint64_t, MAX_REGS> regs{};
    uint64_t defined_mask = 0;

    FlatHashMap<uint8_t> target_seen(p.targets.size() * 2 + 8);
    size_t remaining_targets = 0;
    for (uint64_t t : p.targets) {
        if (target_seen.insert_if_absent(t, 0)) {
            ++remaining_targets;
        }
    }

    for (size_t k = 0; k < p.starting_values.size(); ++k) {
        uint64_t v = p.starting_values[k];
        regs[k] = v;
        defined_mask |= (1ULL << k);
        if (uint8_t* flag = target_seen.find(v); flag && *flag == 0) {
            *flag = 1;
            --remaining_targets;
        }
    }

    for (size_t step = 0; step < prog.size(); ++step) {
        const Instr& ins = prog[step];
        if (ins.op > 3) {
            res.error = "Invalid op at step " + std::to_string(step);
            return res;
        }
        if (ins.i >= p.registers || ins.j >= p.registers || ins.d >= p.registers) {
            res.error = "Register index out of bounds at step " + std::to_string(step);
            return res;
        }
        if (((defined_mask >> ins.i) & 1ULL) == 0 || ((defined_mask >> ins.j) & 1ULL) == 0) {
            res.error = "Reading undefined register at step " + std::to_string(step);
            return res;
        }
        uint64_t a = regs[ins.i];
        uint64_t b = regs[ins.j];
        uint64_t val = 0;
        if (!apply_op(ins.op, a, b, p.value_limit, val)) {
            res.error = "Invalid arithmetic at step " + std::to_string(step) +
                        " (" + std::to_string(a) + " " + op_char(ins.op) + " " + std::to_string(b) + ")";
            return res;
        }
        regs[ins.d] = val;
        defined_mask |= (1ULL << ins.d);
        if (uint8_t* flag = target_seen.find(val); flag && *flag == 0) {
            *flag = 1;
            --remaining_targets;
        }
    }

    if (remaining_targets > 0) {
        res.error = "Uncovered targets remaining: " + std::to_string(remaining_targets);
        return res;
    }

    std::string json = serialize_program_json(prog);
    res.byte_len = json.size();
    if (res.byte_len > MAX_JSON_BYTES) {
        res.error = "Serialized JSON exceeds byte limit: " + std::to_string(res.byte_len);
        return res;
    }

    res.ok = true;
    return res;
}

} // namespace elf
