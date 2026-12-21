#pragma once

// Clean-room CSV I/O and strict dual verification for cpp/dag_sa_lns.

#include "types.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace dag_sa {

inline std::vector<std::string> parse_csv_line(const std::string& line) {
    std::vector<std::string> cols;
    std::string cur;
    bool in_quotes = false;
    const std::size_t n = line.size();
    for (std::size_t i = 0; i < n; ++i) {
        const char c = line[i];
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
            } else if (c != '\r') {
                cur.push_back(c);
            }
        }
    }
    cols.push_back(std::move(cur));
    return cols;
}

inline std::string csv_escape_field(const std::string& s) {
    bool needs = false;
    for (char c : s) {
        if (c == '"' || c == ',' || c == '\n' || c == '\r') {
            needs = true;
            break;
        }
    }
    if (!needs) return s;
    std::string out;
    out.reserve(s.size() + 4);
    out.push_back('"');
    for (char c : s) {
        if (c == '"') out.push_back('"');
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

inline std::vector<uint64_t> parse_u64_list(const std::string& s) {
    std::vector<uint64_t> out;
    uint64_t cur = 0ULL;
    bool in_num = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') {
            cur = cur * 10ULL + static_cast<uint64_t>(c - '0');
            in_num = true;
        } else if (in_num) {
            out.push_back(cur);
            cur = 0ULL;
            in_num = false;
        }
    }
    if (in_num) out.push_back(cur);
    return out;
}

inline PuzzleData make_puzzle_data(
    const std::string& id,
    const std::vector<uint64_t>& starts,
    const std::vector<uint64_t>& targets,
    uint64_t value_limit,
    int registers = 48) {
    PuzzleData pz;
    pz.id = id;
    pz.starting_values = starts;
    pz.unique_targets = targets;
    std::sort(pz.unique_targets.begin(), pz.unique_targets.end());
    pz.unique_targets.erase(
        std::unique(pz.unique_targets.begin(), pz.unique_targets.end()),
        pz.unique_targets.end());
    pz.value_limit = value_limit;
    pz.num_registers = registers;
    pz.max_target_bits = 0;
    for (uint64_t t : pz.unique_targets) {
        pz.max_target_bits = std::max(pz.max_target_bits, bit_len(t));
    }

    pz.verifier_puzzle.id = id;
    pz.verifier_puzzle.value_limit = static_cast<int64_t>(value_limit);
    pz.verifier_puzzle.registers = registers;
    pz.verifier_puzzle.starting_values.clear();
    for (uint64_t v : starts) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
    pz.verifier_puzzle.targets.clear();
    for (uint64_t t : pz.unique_targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(t));

    pz.sched_spec.starting_values = starts;
    pz.sched_spec.targets = pz.unique_targets;
    pz.sched_spec.value_limit = value_limit;
    pz.sched_spec.num_registers = registers;
    return pz;
}

inline std::unordered_map<std::string, PuzzleData> load_puzzles_csv(const std::string& path) {
    std::unordered_map<std::string, PuzzleData> out;
    std::ifstream in(path);
    if (!in) return out;
    std::string header;
    if (!std::getline(in, header)) return out;
    auto hcols = parse_csv_line(header);
    int idx_id = -1, idx_starts = -1, idx_targets = -1, idx_limit = -1, idx_regs = -1;
    for (int i = 0; i < static_cast<int>(hcols.size()); ++i) {
        const std::string& c = hcols[static_cast<std::size_t>(i)];
        if (c == "id") idx_id = i;
        else if (c == "starting_values") idx_starts = i;
        else if (c == "targets") idx_targets = i;
        else if (c == "value_limit") idx_limit = i;
        else if (c == "registers") idx_regs = i;
    }
    if (idx_id < 0 || idx_starts < 0 || idx_targets < 0 || idx_limit < 0) return out;

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_line(line);
        const int req = std::max({idx_id, idx_starts, idx_targets, idx_limit, idx_regs});
        if (static_cast<int>(cols.size()) <= req) continue;
        const std::string id = cols[static_cast<std::size_t>(idx_id)];
        auto starts = parse_u64_list(cols[static_cast<std::size_t>(idx_starts)]);
        auto targets = parse_u64_list(cols[static_cast<std::size_t>(idx_targets)]);
        uint64_t vlim = std::stoull(cols[static_cast<std::size_t>(idx_limit)]);
        int regs = (idx_regs >= 0) ? std::stoi(cols[static_cast<std::size_t>(idx_regs)]) : 48;
        out.emplace(id, make_puzzle_data(id, starts, targets, vlim, regs));
    }
    return out;
}

inline std::unordered_map<std::string, std::string> load_programs_csv(const std::string& path) {
    std::unordered_map<std::string, std::string> out;
    std::ifstream in(path);
    if (!in) return out;
    std::string header;
    if (!std::getline(in, header)) return out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_line(line);
        if (cols.size() >= 2 && !cols[0].empty()) {
            out[cols[0]] = cols[1];
        }
    }
    return out;
}

inline bool write_programs_csv(
    const std::string& path,
    const std::vector<std::string>& ordered_ids,
    const std::unordered_map<std::string, std::string>& prog_map) {
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out << "id,program\n";
    for (const auto& pid : ordered_ids) {
        auto it = prog_map.find(pid);
        if (it == prog_map.end()) continue;
        out << csv_escape_field(pid) << "," << csv_escape_field(it->second) << "\n";
    }
    return out.good();
}

inline std::vector<reg_sched::Instruction> to_rs_program(
    const std::vector<santa2026::Instruction>& prog) {
    std::vector<reg_sched::Instruction> out;
    out.reserve(prog.size());
    for (const auto& ins : prog) {
        out.push_back(reg_sched::Instruction{
            to_rs_op(char_to_op(ins.op)),
            static_cast<uint8_t>(ins.i),
            static_cast<uint8_t>(ins.j),
            static_cast<uint8_t>(ins.d)
        });
    }
    return out;
}

inline std::vector<santa2026::Instruction> from_rs_program(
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

struct VerifiedProgram {
    bool valid = false;
    int ops = 0;
    int peak_live = 0;
    std::string canonical_json;
    std::string error;
    std::vector<santa2026::Instruction> program;
};

inline VerifiedProgram dual_verify(
    const PuzzleData& pz,
    const std::vector<santa2026::Instruction>& prog) {
    VerifiedProgram vp;
    std::string js = santa2026::serialize_program(prog);
    santa2026::VerifyResult sv = santa2026::verify_program_json(pz.verifier_puzzle, js, true);
    if (!sv.valid) {
        vp.error = "verifier.hpp: " + sv.error;
        return vp;
    }
    auto rs_prog = to_rs_program(prog);
    reg_sched::VerifyResult rv = reg_sched::verify_program(pz.sched_spec, rs_prog, pz.num_registers, true);
    if (!rv.ok) {
        vp.error = "reg_sched: " + rv.error;
        return vp;
    }
    vp.valid = true;
    vp.ops = sv.length;
    vp.peak_live = sv.peak_live_regs;
    vp.canonical_json = std::move(js);
    vp.program = prog;
    return vp;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

}  // namespace dag_sa
