#pragma once

// Clean-room I/O, CLI ID loading, and dual verification utilities for cpp/triwalk.
// Zero external dependencies; integrates cpp/include/verifier.hpp and cpp/scheduler/reg_sched.hpp.

#include "../include/verifier.hpp"
#include "../scheduler/reg_sched.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace triwalk {

struct PuzzleRecord {
    std::string id;
    std::string family;
    std::string design_tier;
    reg_sched::PuzzleSpec spec;
    santa2026::Puzzle verifier_puzzle;
};

inline reg_sched::Op char_to_rs_op(char c) {
    switch (c) {
        case '+': return reg_sched::Op::Add;
        case '-': return reg_sched::Op::Sub;
        case '*': return reg_sched::Op::Mul;
        case '/': return reg_sched::Op::Div;
        default:  return reg_sched::Op::Add;
    }
}

inline char rs_op_to_char(reg_sched::Op op) {
    return reg_sched::op_to_char(op);
}

inline std::vector<santa2026::Instruction> to_verifier_program(
    const std::vector<reg_sched::Instruction>& prog) {
    std::vector<santa2026::Instruction> out;
    out.reserve(prog.size());
    for (const auto& ins : prog) {
        out.push_back(santa2026::Instruction{
            rs_op_to_char(ins.op),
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
        out.push_back(reg_sched::Instruction{
            char_to_rs_op(ins.op),
            static_cast<uint8_t>(ins.i),
            static_cast<uint8_t>(ins.j),
            static_cast<uint8_t>(ins.d)
        });
    }
    return out;
}

struct DualVerifyOutcome {
    bool valid = false;
    int length = 0;
    int peak_live_regs = 0;
    int distinct_regs_used = 0;
    int dead_non_target_ops = 0;
    std::size_t byte_length = 0;
    std::string error;
};

inline DualVerifyOutcome strict_verify_program(
    const PuzzleRecord& pz,
    const std::vector<reg_sched::Instruction>& rs_prog) {
    DualVerifyOutcome out;
    // 1. Check with reg_sched verifier
    reg_sched::VerifyResult rv = reg_sched::verify_program(
        pz.spec, rs_prog, pz.spec.num_registers, true);
    if (!rv.ok) {
        out.error = "reg_sched::verify_program failed: " + rv.error;
        return out;
    }
    // 2. Check with exact independent __int128 verifier.hpp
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
// RFC-4180 CSV & Lightweight JSON Parsers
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

inline std::vector<std::string> split_comma_list(const std::string& s) {
    std::vector<std::string> parts;
    std::string cur;
    for (char c : s) {
        if (c == ',') {
            // trim whitespace
            std::size_t a = 0, b = cur.size();
            while (a < b && std::isspace(static_cast<unsigned char>(cur[a]))) ++a;
            while (b > a && std::isspace(static_cast<unsigned char>(cur[b - 1]))) --b;
            if (b > a) parts.push_back(cur.substr(a, b - a));
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    std::size_t a = 0, b = cur.size();
    while (a < b && std::isspace(static_cast<unsigned char>(cur[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(cur[b - 1]))) --b;
    if (b > a) parts.push_back(cur.substr(a, b - a));
    return parts;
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
    int c_fam = find_col("family");
    int c_tier = find_col("design_tier");
    if (c_id < 0 || c_starts < 0 || c_targets < 0 || c_limit < 0 || c_regs < 0) {
        err = "Missing required columns in puzzles CSV: " + path;
        return false;
    }

    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_line(line);
        if (static_cast<int>(cols.size()) <= std::max({c_id, c_starts, c_targets, c_limit, c_regs})) {
            continue;
        }
        PuzzleRecord rec;
        rec.id = cols[static_cast<std::size_t>(c_id)];
        if (rec.id.empty()) continue;
        if (id_to_idx.count(rec.id)) continue;

        rec.spec.starting_values = parse_u64_list(cols[static_cast<std::size_t>(c_starts)]);
        rec.spec.targets = parse_u64_list(cols[static_cast<std::size_t>(c_targets)]);
        rec.spec.value_limit = std::stoull(cols[static_cast<std::size_t>(c_limit)]);
        rec.spec.num_registers = std::stoi(cols[static_cast<std::size_t>(c_regs)]);
        if (c_fam >= 0 && static_cast<int>(cols.size()) > c_fam) {
            rec.family = cols[static_cast<std::size_t>(c_fam)];
        }
        if (c_tier >= 0 && static_cast<int>(cols.size()) > c_tier) {
            rec.design_tier = cols[static_cast<std::size_t>(c_tier)];
        }

        rec.verifier_puzzle.id = rec.id;
        rec.verifier_puzzle.value_limit = static_cast<int64_t>(rec.spec.value_limit);
        rec.verifier_puzzle.registers = rec.spec.num_registers;
        rec.verifier_puzzle.starting_values.reserve(rec.spec.starting_values.size());
        for (uint64_t v : rec.spec.starting_values) {
            rec.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        }
        rec.verifier_puzzle.targets.reserve(rec.spec.targets.size());
        for (uint64_t v : rec.spec.targets) {
            rec.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));
        }

        id_to_idx[rec.id] = out_records.size();
        out_records.push_back(std::move(rec));
    }
    return true;
}

// Parse --ids argument: supports dev40.json (extracting all "id": "..." strings),
// a plain text file with one ID per line, or a comma-separated list of IDs.
inline bool load_id_filter(
    const std::string& ids_arg,
    std::vector<std::string>& out_ids,
    std::unordered_map<std::string, std::string>& out_family_hints,
    std::string& err) {
    out_ids.clear();
    if (ids_arg.empty()) return true;

    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::exists(ids_arg, ec) && !ec && fs::is_regular_file(ids_arg, ec) && !ec) {
        std::ifstream ifs(ids_arg);
        if (!ifs.is_open()) {
            err = "Failed to open --ids file: " + ids_arg;
            return false;
        }
        std::stringstream ss;
        ss << ifs.rdbuf();
        std::string content = ss.str();

        // Check if JSON
        std::size_t first_ns = content.find_first_not_of(" \t\r\n");
        if (first_ns != std::string::npos && (content[first_ns] == '{' || content[first_ns] == '[')) {
            // Extract "id": "..." and nearby "family": "..."
            std::size_t pos = 0;
            std::unordered_set<std::string> seen;
            while (true) {
                pos = content.find("\"id\"", pos);
                if (pos == std::string::npos) break;
                pos += 4;
                while (pos < content.size() && (content[pos] == ' ' || content[pos] == ':' || content[pos] == '\t')) ++pos;
                if (pos >= content.size() || content[pos] != '"') continue;
                ++pos;
                std::size_t endq = content.find('"', pos);
                if (endq == std::string::npos) break;
                std::string pid = content.substr(pos, endq - pos);
                pos = endq + 1;
                if (!pid.empty() && seen.insert(pid).second) {
                    out_ids.push_back(pid);
                    // Look ahead up to 400 chars for "family": "..."
                    std::size_t win_end = std::min(content.size(), pos + 400);
                    std::size_t fpos = content.find("\"family\"", pos);
                    if (fpos != std::string::npos && fpos < win_end) {
                        std::size_t fp = fpos + 8;
                        while (fp < win_end && (content[fp] == ' ' || content[fp] == ':' || content[fp] == '\t')) ++fp;
                        if (fp < win_end && content[fp] == '"') {
                            ++fp;
                            std::size_t fq = content.find('"', fp);
                            if (fq != std::string::npos && fq < win_end) {
                                out_family_hints[pid] = content.substr(fp, fq - fp);
                            }
                        }
                    }
                }
            }
            // Also support JSON string array ["scored_0001", ...]
            if (out_ids.empty() && content[first_ns] == '[') {
                std::size_t p = first_ns + 1;
                while (p < content.size()) {
                    std::size_t q1 = content.find('"', p);
                    if (q1 == std::string::npos) break;
                    std::size_t q2 = content.find('"', q1 + 1);
                    if (q2 == std::string::npos) break;
                    std::string s = content.substr(q1 + 1, q2 - q1 - 1);
                    if (!s.empty()) out_ids.push_back(s);
                    p = q2 + 1;
                }
            }
            return true;
        }

        // Plain text file (one id per line or comma separated)
        std::istringstream iss(content);
        std::string line;
        while (std::getline(iss, line)) {
            for (const auto& tok : split_comma_list(line)) {
                if (!tok.empty()) out_ids.push_back(tok);
            }
        }
        return true;
    }

    // Comma-separated list on command line
    out_ids = split_comma_list(ids_arg);
    return true;
}

// Extract balanced JSON array [...] starting at content[start_bracket]
inline bool extract_json_array_slice(
    const std::string& content,
    std::size_t start_bracket,
    std::string& out_slice) {
    if (start_bracket >= content.size() || content[start_bracket] != '[') return false;
    int depth = 0;
    bool in_str = false;
    for (std::size_t i = start_bracket; i < content.size(); ++i) {
        char c = content[i];
        if (in_str) {
            if (c == '\\' && i + 1 < content.size()) {
                ++i;
            } else if (c == '"') {
                in_str = false;
            }
        } else {
            if (c == '"') {
                in_str = true;
            } else if (c == '[') {
                ++depth;
            } else if (c == ']') {
                --depth;
                if (depth == 0) {
                    out_slice = content.substr(start_bracket, i - start_bracket + 1);
                    return true;
                }
            }
        }
    }
    return false;
}

// Load initial programs from CSV (`id,program`), directory of `<id>.json`, or single JSON file.
inline bool load_init_programs(
    const std::string& init_path,
    std::unordered_map<std::string, std::vector<reg_sched::Instruction>>& out_progs,
    std::string& err) {
    out_progs.clear();
    if (init_path.empty()) return true;

    namespace fs = std::filesystem;
    if (!fs::exists(init_path)) {
        err = "Init path does not exist: " + init_path;
        return false;
    }

    auto parse_and_store = [&](const std::string& pid, std::string_view prog_json) -> bool {
        std::vector<santa2026::Instruction> vp;
        std::string perr;
        if (!santa2026::parse_program_json(prog_json, vp, perr)) {
            err = "Failed to parse init program for " + pid + ": " + perr;
            return false;
        }
        out_progs[pid] = to_sched_program(vp);
        return true;
    };

    if (fs::is_directory(init_path)) {
        for (const auto& entry : fs::directory_iterator(init_path)) {
            if (!entry.is_regular_file()) continue;
            if (entry.path().extension() != ".json") continue;
            std::string stem = entry.path().stem().string();
            if (stem == "summary" || stem == "metrics") continue;

            std::ifstream ifs(entry.path());
            if (!ifs.is_open()) continue;
            std::stringstream ss;
            ss << ifs.rdbuf();
            std::string content = ss.str();

            std::size_t first_ns = content.find_first_not_of(" \t\r\n");
            if (first_ns == std::string::npos) continue;

            if (content[first_ns] == '[') {
                std::string slice;
                if (extract_json_array_slice(content, first_ns, slice)) {
                    if (!parse_and_store(stem, slice)) return false;
                }
            } else if (content[first_ns] == '{') {
                std::string pid = stem;
                std::size_t idp = content.find("\"id\"");
                if (idp != std::string::npos) {
                    std::size_t p = content.find('"', idp + 4);
                    if (p != std::string::npos) {
                        std::size_t q = content.find('"', p + 1);
                        if (q != std::string::npos) pid = content.substr(p + 1, q - p - 1);
                    }
                }
                std::size_t pp = content.find("\"program\"");
                if (pp == std::string::npos) continue;
                std::size_t br = content.find('[', pp + 9);
                if (br == std::string::npos) continue;
                std::string slice;
                if (extract_json_array_slice(content, br, slice)) {
                    if (!parse_and_store(pid, slice)) return false;
                }
            }
        }
        return true;
    }

    std::string ext = fs::path(init_path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });

    if (ext == ".csv") {
        std::ifstream ifs(init_path);
        if (!ifs.is_open()) {
            err = "Failed to open init CSV: " + init_path;
            return false;
        }
        std::string header_line;
        if (!std::getline(ifs, header_line)) {
            err = "Empty init CSV: " + init_path;
            return false;
        }
        auto header = parse_csv_line(header_line);
        if (header.size() < 2 || header[0] != "id" || header[1] != "program") {
            err = "Init CSV header must start with id,program: " + init_path;
            return false;
        }
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            auto cols = parse_csv_line(line);
            if (cols.size() < 2 || cols[0].empty()) continue;
            if (!parse_and_store(cols[0], cols[1])) return false;
        }
        return true;
    }

    if (ext == ".json") {
        std::ifstream ifs(init_path);
        if (!ifs.is_open()) {
            err = "Failed to open init JSON: " + init_path;
            return false;
        }
        std::stringstream ss;
        ss << ifs.rdbuf();
        std::string content = ss.str();

        // Single puzzle object {"id": ..., "program": [...]}
        if (content.find("\"program\"") != std::string::npos &&
            content.find("\"id\"") != std::string::npos) {
            std::size_t idp = content.find("\"id\"");
            std::size_t p = content.find('"', idp + 4);
            std::size_t q = (p != std::string::npos) ? content.find('"', p + 1) : std::string::npos;
            std::size_t pp = content.find("\"program\"");
            std::size_t br = (pp != std::string::npos) ? content.find('[', pp + 9) : std::string::npos;
            if (q != std::string::npos && br != std::string::npos) {
                std::string pid = content.substr(p + 1, q - p - 1);
                std::string slice;
                if (extract_json_array_slice(content, br, slice)) {
                    return parse_and_store(pid, slice);
                }
            }
        }

        // Mapping {"scored_0001": [[...]], ...}
        std::size_t pos = 0;
        while (pos < content.size()) {
            std::size_t q1 = content.find('"', pos);
            if (q1 == std::string::npos) break;
            std::size_t q2 = content.find('"', q1 + 1);
            if (q2 == std::string::npos) break;
            std::string key = content.substr(q1 + 1, q2 - q1 - 1);
            std::size_t colon = q2 + 1;
            while (colon < content.size() && std::isspace(static_cast<unsigned char>(content[colon]))) ++colon;
            if (colon < content.size() && content[colon] == ':') {
                ++colon;
                while (colon < content.size() && std::isspace(static_cast<unsigned char>(content[colon]))) ++colon;
                if (colon < content.size() && content[colon] == '[') {
                    std::string slice;
                    if (extract_json_array_slice(content, colon, slice)) {
                        if (!parse_and_store(key, slice)) return false;
                        pos = colon + slice.size();
                        continue;
                    }
                }
            }
            pos = q2 + 1;
        }
        return true;
    }

    err = "Unsupported init format: " + init_path;
    return false;
}

inline bool write_puzzle_json_file(
    const std::string& path,
    const std::string& puzzle_id,
    const std::vector<reg_sched::Instruction>& program,
    const DualVerifyOutcome& vo,
    int init_len,
    double elapsed_sec,
    uint64_t total_moves) {
    namespace fs = std::filesystem;
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());

    auto vprog = to_verifier_program(program);
    std::string prog_json = santa2026::serialize_program(vprog);

    std::ofstream ofs(path);
    if (!ofs.is_open()) return false;
    ofs << "{\n"
        << "  \"id\": \"" << puzzle_id << "\",\n"
        << "  \"length\": " << vo.length << ",\n"
        << "  \"init_length\": " << init_len << ",\n"
        << "  \"peak_live_regs\": " << vo.peak_live_regs << ",\n"
        << "  \"distinct_regs_used\": " << vo.distinct_regs_used << ",\n"
        << "  \"dead_non_target_ops\": " << vo.dead_non_target_ops << ",\n"
        << "  \"byte_length\": " << vo.byte_length << ",\n"
        << "  \"elapsed_sec\": " << elapsed_sec << ",\n"
        << "  \"moves\": " << total_moves << ",\n"
        << "  \"program\": " << prog_json << "\n"
        << "}\n";
    return ofs.good();
}

inline bool write_submission_csv(
    const std::string& path,
    const std::vector<std::pair<std::string, std::vector<reg_sched::Instruction>>>& rows) {
    namespace fs = std::filesystem;
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());

    std::ofstream ofs(path);
    if (!ofs.is_open()) return false;
    ofs << "id,program\n";
    for (const auto& [pid, prog] : rows) {
        auto vprog = to_verifier_program(prog);
        std::string prog_json = santa2026::serialize_program(vprog);
        ofs << pid << "," << csv_escape_field(prog_json) << "\n";
    }
    return ofs.good();
}

}  // namespace triwalk
