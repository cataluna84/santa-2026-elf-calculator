#pragma once

// Header-only C++20 exact replay verifier for Santa 2026 - The Elf Calculator.
// Uses __int128 for overflow-safe addition and multiplication checks.

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace santa2026 {

inline constexpr int kMaxInstructions = 4096;
inline constexpr std::size_t kMaxProgramBytes = 131072;
inline constexpr int kDefaultRegisters = 48;
inline constexpr int kMaxRegisters = 64;

__extension__ using int128_t = __int128;

struct Instruction {
    char op = '+';  // '+', '-', '*', '/'
    int i = 0;
    int j = 0;
    int d = 0;
};

struct Puzzle {
    std::string id;
    std::vector<int64_t> starting_values;
    std::vector<int64_t> targets;
    int64_t value_limit = 0;
    int registers = kDefaultRegisters;
};

struct VerifyResult {
    bool valid = false;
    int length = 0;
    std::size_t byte_length = 0;
    int error_step = -1;
    std::string error;
    int targets_total = 0;
    int targets_covered = 0;
    int missing_targets_lb = 0;
    int peak_live_regs = 0;
    int distinct_regs_used = 0;
    int regs_defined_total = 0;
    int max_reg_index = -1;
    int64_t max_value_seen = 0;
    double max_value_ratio = 0.0;
    std::array<int, 4> op_counts{0, 0, 0, 0};  // +, -, *, /
    int dead_non_target_ops = 0;
    bool peak_live_at_cap = false;
    bool regs_defined_at_cap = false;
};

inline constexpr bool is_valid_op(char op) noexcept {
    return op == '+' || op == '-' || op == '*' || op == '/';
}

inline constexpr int op_to_index(char op) noexcept {
    switch (op) {
        case '+': return 0;
        case '-': return 1;
        case '*': return 2;
        case '/': return 3;
        default: return -1;
    }
}

namespace detail {

inline std::size_t decimal_digits(int v) noexcept {
    if (v < 0) {
        std::size_t d = 1;
        int64_t x = -static_cast<int64_t>(v);
        do {
            ++d;
            x /= 10;
        } while (x > 0);
        return d;
    }
    std::size_t d = 1;
    while (v >= 10) {
        ++d;
        v /= 10;
    }
    return d;
}

inline void skip_ws(std::string_view s, std::size_t& pos) noexcept {
    while (pos < s.size() &&
           (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
        ++pos;
    }
}

inline bool parse_json_int(std::string_view s, std::size_t& pos, int& out) noexcept {
    skip_ws(s, pos);
    if (pos >= s.size()) return false;
    bool neg = false;
    if (s[pos] == '-') {
        neg = true;
        ++pos;
    }
    if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) {
        return false;
    }
    // Reject JSON leading zeros like 01
    if (s[pos] == '0' && pos + 1 < s.size() &&
        std::isdigit(static_cast<unsigned char>(s[pos + 1]))) {
        return false;
    }
    int64_t val = 0;
    while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
        val = val * 10 + (s[pos] - '0');
        if (val > 1000000000LL) return false;
        ++pos;
    }
    // Reject floating-point syntax (., e, E)
    if (pos < s.size() && (s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E')) {
        return false;
    }
    out = static_cast<int>(neg ? -val : val);
    return true;
}

inline void compute_liveness(
    const std::vector<Instruction>& program,
    int n_starts,
    int num_regs,
    const std::vector<uint8_t>& newly_covered_step,
    VerifyResult& res) {
    const int n_ops = static_cast<int>(program.size());
    if (n_ops == 0) {
        res.peak_live_regs = 0;
        res.distinct_regs_used = 0;
        res.max_reg_index = n_starts > 0 ? (n_starts - 1) : -1;
        res.dead_non_target_ops = 0;
        res.peak_live_at_cap = false;
        return;
    }

    uint64_t live_after = 0;
    uint64_t touched = 0;
    int peak_live = 0;
    int max_reg_idx = -1;
    int dead_non_target = 0;

    for (int t = n_ops - 1; t >= 0; --t) {
        const auto& inst = program[static_cast<std::size_t>(t)];
        const uint64_t bi = uint64_t{1} << inst.i;
        const uint64_t bj = uint64_t{1} << inst.j;
        const uint64_t bd = uint64_t{1} << inst.d;
        touched |= bi | bj | bd;
        if (inst.i > max_reg_idx) max_reg_idx = inst.i;
        if (inst.j > max_reg_idx) max_reg_idx = inst.j;
        if (inst.d > max_reg_idx) max_reg_idx = inst.d;

        const bool d_read_later = (live_after & bd) != 0;
        if (!d_read_later && !newly_covered_step[static_cast<std::size_t>(t)]) {
            ++dead_non_target;
        }

        const int write_width = std::popcount(live_after | bd);
        if (write_width > peak_live) peak_live = write_width;

        live_after = (live_after & ~bd) | bi | bj;
        const int before_width = std::popcount(live_after);
        if (before_width > peak_live) peak_live = before_width;
    }

    res.peak_live_regs = peak_live;
    res.distinct_regs_used = std::popcount(touched);
    res.max_reg_index = max_reg_idx;
    res.dead_non_target_ops = dead_non_target;
    res.peak_live_at_cap = (peak_live >= num_regs);
}

}  // namespace detail

// Exact byte length of canonical compact JSON serialization: [["+",0,1,2],...]
inline std::size_t serialized_byte_length(const std::vector<Instruction>& program) noexcept {
    if (program.empty()) return 2;  // "[]"
    std::size_t bytes = 2;          // outer '[' and ']'
    for (std::size_t k = 0; k < program.size(); ++k) {
        if (k > 0) ++bytes;  // ','
        // ["+",i,j,d] -> 1('[') + 3('"+"') + 3(',') + 1(']') = 8 + digits(i,j,d)
        const auto& inst = program[k];
        bytes += 8 + detail::decimal_digits(inst.i) + detail::decimal_digits(inst.j) +
                 detail::decimal_digits(inst.d);
    }
    return bytes;
}

inline std::string serialize_program(const std::vector<Instruction>& program) {
    std::string out;
    out.reserve(serialized_byte_length(program));
    out.push_back('[');
    for (std::size_t k = 0; k < program.size(); ++k) {
        if (k > 0) out.push_back(',');
        const auto& inst = program[k];
        out.append("[\"");
        out.push_back(inst.op);
        out.append("\",");
        out.append(std::to_string(inst.i));
        out.push_back(',');
        out.append(std::to_string(inst.j));
        out.push_back(',');
        out.append(std::to_string(inst.d));
        out.push_back(']');
    }
    out.push_back(']');
    return out;
}

// Strict parser for a JSON-encoded program string: [[op, i, j, d], ...]
inline bool parse_program_json(
    std::string_view s,
    std::vector<Instruction>& out,
    std::string& error_out) {
    out.clear();
    if (s.size() > kMaxProgramBytes) {
        error_out = "Program JSON exceeds " + std::to_string(kMaxProgramBytes) +
                    " UTF-8 bytes (" + std::to_string(s.size()) + " bytes)";
        return false;
    }

    std::size_t pos = 0;
    detail::skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') {
        error_out = "Expected '[' at start of program JSON";
        return false;
    }
    ++pos;
    detail::skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') {
        ++pos;
        detail::skip_ws(s, pos);
        if (pos != s.size()) {
            error_out = "Trailing characters after program JSON";
            return false;
        }
        return true;
    }

    int step = 0;
    while (true) {
        detail::skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != '[') {
            error_out = "Step " + std::to_string(step) + ": expected '[' for instruction";
            return false;
        }
        ++pos;
        detail::skip_ws(s, pos);
        if (pos + 2 >= s.size() || s[pos] != '"' || s[pos + 2] != '"') {
            error_out = "Step " + std::to_string(step) + ": expected 1-char quoted op string";
            return false;
        }
        char op = s[pos + 1];
        pos += 3;

        detail::skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != ',') {
            error_out = "Step " + std::to_string(step) + ": expected ',' after op";
            return false;
        }
        ++pos;

        int i = 0, j = 0, d = 0;
        if (!detail::parse_json_int(s, pos, i)) {
            error_out = "Step " + std::to_string(step) + ": invalid integer for register i";
            return false;
        }
        detail::skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != ',') {
            error_out = "Step " + std::to_string(step) + ": expected ',' after i";
            return false;
        }
        ++pos;
        if (!detail::parse_json_int(s, pos, j)) {
            error_out = "Step " + std::to_string(step) + ": invalid integer for register j";
            return false;
        }
        detail::skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != ',') {
            error_out = "Step " + std::to_string(step) + ": expected ',' after j";
            return false;
        }
        ++pos;
        if (!detail::parse_json_int(s, pos, d)) {
            error_out = "Step " + std::to_string(step) + ": invalid integer for register d";
            return false;
        }
        detail::skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != ']') {
            error_out = "Step " + std::to_string(step) + ": expected ']' at end of instruction";
            return false;
        }
        ++pos;

        out.push_back(Instruction{op, i, j, d});
        ++step;
        if (step > kMaxInstructions) {
            error_out = "Program length exceeds limit " + std::to_string(kMaxInstructions);
            return false;
        }

        detail::skip_ws(s, pos);
        if (pos >= s.size()) {
            error_out = "Unexpected end of program JSON";
            return false;
        }
        if (s[pos] == ',') {
            ++pos;
            continue;
        }
        if (s[pos] == ']') {
            ++pos;
            break;
        }
        error_out = "Expected ',' or ']' after instruction at step " + std::to_string(step - 1);
        return false;
    }

    detail::skip_ws(s, pos);
    if (pos != s.size()) {
        error_out = "Trailing characters after program JSON";
        return false;
    }
    return true;
}

inline VerifyResult verify_program(
    const Puzzle& puzzle,
    const std::vector<Instruction>& program,
    bool compute_diagnostics = true,
    std::size_t explicit_byte_length = 0) {
    VerifyResult res;

    // Deduplicate and sort targets for fast binary search
    std::vector<int64_t> unique_targets = puzzle.targets;
    std::sort(unique_targets.begin(), unique_targets.end());
    unique_targets.erase(
        std::unique(unique_targets.begin(), unique_targets.end()),
        unique_targets.end());

    const int n_targets = static_cast<int>(unique_targets.size());
    res.targets_total = n_targets;
    res.length = static_cast<int>(program.size());
    res.byte_length =
        explicit_byte_length > 0 ? explicit_byte_length : serialized_byte_length(program);

    // Validate puzzle invariants
    if (puzzle.registers <= 0 || puzzle.registers > kMaxRegisters) {
        res.error = "Unsupported register count: " + std::to_string(puzzle.registers);
        return res;
    }
    if (puzzle.value_limit < 1) {
        res.error = "Invalid puzzle value_limit: " + std::to_string(puzzle.value_limit);
        return res;
    }
    if (static_cast<int>(puzzle.starting_values.size()) > puzzle.registers) {
        res.error = "starting_values length exceeds register count";
        return res;
    }

    if (res.length > kMaxInstructions) {
        res.error = "Program length " + std::to_string(res.length) + " exceeds limit " +
                    std::to_string(kMaxInstructions);
        return res;
    }
    if (res.byte_length > kMaxProgramBytes) {
        res.error = "Program byte length " + std::to_string(res.byte_length) + " exceeds limit " +
                    std::to_string(kMaxProgramBytes);
        return res;
    }

    std::array<int64_t, kMaxRegisters> regs{};
    uint64_t defined_mask = 0;
    int defined_count = 0;
    int64_t max_val_seen = 0;

    std::vector<uint8_t> covered(unique_targets.size(), 0);
    int covered_count = 0;

    auto mark_if_target = [&](int64_t val) -> bool {
        auto it = std::lower_bound(unique_targets.begin(), unique_targets.end(), val);
        if (it != unique_targets.end() && *it == val) {
            const auto idx = static_cast<std::size_t>(it - unique_targets.begin());
            if (!covered[idx]) {
                covered[idx] = 1;
                ++covered_count;
                return true;
            }
        }
        return false;
    };

    for (std::size_t idx = 0; idx < puzzle.starting_values.size(); ++idx) {
        const int64_t v = puzzle.starting_values[idx];
        if (v < 1 || v > puzzle.value_limit) {
            res.error = "Invalid starting value at register " + std::to_string(idx);
            return res;
        }
        regs[idx] = v;
        defined_mask |= (uint64_t{1} << idx);
        ++defined_count;
        if (v > max_val_seen) max_val_seen = v;
        mark_if_target(v);
    }

    res.missing_targets_lb = n_targets - covered_count;

    std::vector<uint8_t> newly_covered_step;
    if (compute_diagnostics) {
        newly_covered_step.resize(program.size(), 0);
    }

    const int num_regs = puzzle.registers;
    const int128_t limit128 = static_cast<int128_t>(puzzle.value_limit);

    for (int step = 0; step < res.length; ++step) {
        const Instruction& inst = program[static_cast<std::size_t>(step)];
        const int op_idx = op_to_index(inst.op);
        if (op_idx < 0) {
            res.error_step = step;
            res.error = "Step " + std::to_string(step) + ": invalid op";
            return res;
        }
        if (inst.i < 0 || inst.i >= num_regs || inst.j < 0 || inst.j >= num_regs ||
            inst.d < 0 || inst.d >= num_regs) {
            res.error_step = step;
            res.error = "Step " + std::to_string(step) + ": register index out of bounds";
            return res;
        }
        if ((defined_mask & (uint64_t{1} << inst.i)) == 0) {
            res.error_step = step;
            res.error = "Step " + std::to_string(step) + ": source register i=" +
                        std::to_string(inst.i) + " is undefined";
            return res;
        }
        if ((defined_mask & (uint64_t{1} << inst.j)) == 0) {
            res.error_step = step;
            res.error = "Step " + std::to_string(step) + ": source register j=" +
                        std::to_string(inst.j) + " is undefined";
            return res;
        }

        // Read i and j BEFORE writing d
        const int64_t a = regs[static_cast<std::size_t>(inst.i)];
        const int64_t b = regs[static_cast<std::size_t>(inst.j)];
        int64_t val = 0;

        if (inst.op == '+') {
            const int128_t tmp = static_cast<int128_t>(a) + static_cast<int128_t>(b);
            if (tmp < 1 || tmp > limit128) {
                res.error_step = step;
                res.error = "Step " + std::to_string(step) + ": addition overflow > value_limit";
                return res;
            }
            val = static_cast<int64_t>(tmp);
        } else if (inst.op == '-') {
            if (a <= b) {
                res.error_step = step;
                res.error = "Step " + std::to_string(step) + ": subtraction requires reg[i] > reg[j]";
                return res;
            }
            val = a - b;
            if (val < 1 || val > puzzle.value_limit) {
                res.error_step = step;
                res.error = "Step " + std::to_string(step) + ": subtraction out of bounds";
                return res;
            }
        } else if (inst.op == '*') {
            const int128_t tmp = static_cast<int128_t>(a) * static_cast<int128_t>(b);
            if (tmp < 1 || tmp > limit128) {
                res.error_step = step;
                res.error = "Step " + std::to_string(step) + ": multiplication overflow > value_limit";
                return res;
            }
            val = static_cast<int64_t>(tmp);
        } else {  // '/'
            if (b <= 0 || (a % b) != 0) {
                res.error_step = step;
                res.error = "Step " + std::to_string(step) + ": non-exact division";
                return res;
            }
            val = a / b;
            if (val < 1 || val > puzzle.value_limit) {
                res.error_step = step;
                res.error = "Step " + std::to_string(step) + ": division out of bounds";
                return res;
            }
        }

        regs[static_cast<std::size_t>(inst.d)] = val;
        const uint64_t bd = uint64_t{1} << inst.d;
        if ((defined_mask & bd) == 0) {
            defined_mask |= bd;
            ++defined_count;
        }
        if (val > max_val_seen) max_val_seen = val;
        ++res.op_counts[static_cast<std::size_t>(op_idx)];

        const bool is_new = mark_if_target(val);
        if (compute_diagnostics && is_new) {
            newly_covered_step[static_cast<std::size_t>(step)] = 1;
        }
    }

    res.targets_covered = covered_count;
    res.regs_defined_total = defined_count;
    res.regs_defined_at_cap = (defined_count >= num_regs);
    res.max_value_seen = max_val_seen;
    res.max_value_ratio = static_cast<double>(max_val_seen) / static_cast<double>(puzzle.value_limit);

    if (covered_count != n_targets) {
        res.error = "Uncovered targets: " + std::to_string(n_targets - covered_count) + " of " +
                    std::to_string(n_targets) + " missing";
        return res;
    }

    if (compute_diagnostics) {
        detail::compute_liveness(
            program,
            static_cast<int>(puzzle.starting_values.size()),
            num_regs,
            newly_covered_step,
            res);
    }

    res.valid = true;
    return res;
}

inline VerifyResult verify_program_json(
    const Puzzle& puzzle,
    std::string_view json_str,
    bool compute_diagnostics = true) {
    std::vector<Instruction> program;
    std::string parse_err;
    if (!parse_program_json(json_str, program, parse_err)) {
        VerifyResult res;
        res.byte_length = json_str.size();
        res.error = parse_err;
        return res;
    }
    return verify_program(puzzle, program, compute_diagnostics, json_str.size());
}

}  // namespace santa2026
