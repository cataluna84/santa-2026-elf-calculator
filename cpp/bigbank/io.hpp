#pragma once

// Clean-room C++20 CSV/JSON puzzle I/O for cpp/bigbank.

#include "../include/verifier.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace bigbank {

inline std::vector<std::string> split_csv_row(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool in_quotes = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (in_quotes) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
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
                fields.push_back(std::move(cur));
                cur.clear();
            } else if (c != '\r') {
                cur.push_back(c);
            }
        }
    }
    fields.push_back(std::move(cur));
    return fields;
}

inline std::vector<int64_t> parse_int64_list(std::string_view s) {
    std::vector<int64_t> out;
    std::size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && !std::isdigit(static_cast<unsigned char>(s[i])) && s[i] != '-') {
            ++i;
        }
        if (i >= s.size()) break;
        bool neg = false;
        if (s[i] == '-') {
            neg = true;
            ++i;
        }
        int64_t val = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            val = val * 10 + (s[i] - '0');
            ++i;
        }
        out.push_back(neg ? -val : val);
    }
    return out;
}

inline std::vector<santa2026::Puzzle> load_puzzles_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open puzzles CSV: " + path);
    }
    std::vector<santa2026::Puzzle> puzzles;
    std::string line;
    if (!std::getline(in, line)) return puzzles;  // skip header
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = split_csv_row(line);
        if (cols.size() < 4) continue;
        santa2026::Puzzle p;
        p.id = cols[0];
        p.starting_values = parse_int64_list(cols[1]);
        p.targets = parse_int64_list(cols[2]);
        p.value_limit = std::stoll(cols[3]);
        p.registers = (cols.size() >= 5 && !cols[4].empty())
                          ? std::stoi(cols[4])
                          : santa2026::kDefaultRegisters;
        puzzles.push_back(std::move(p));
    }
    return puzzles;
}

inline std::vector<santa2026::Puzzle> load_puzzles_multi(const std::string& paths_csv) {
    std::vector<santa2026::Puzzle> out;
    std::unordered_set<std::string> seen;
    std::size_t start = 0;
    while (start <= paths_csv.size()) {
        std::size_t comma = paths_csv.find(',', start);
        std::string p = (comma == std::string::npos)
                            ? paths_csv.substr(start)
                            : paths_csv.substr(start, comma - start);
        if (!p.empty()) {
            for (auto& pz : load_puzzles_csv(p)) {
                if (seen.insert(pz.id).second) {
                    out.push_back(std::move(pz));
                }
            }
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

inline std::vector<std::string> load_id_filter(const std::string& spec, bool scored_only = false) {
    std::vector<std::string> ids;
    if (spec.empty()) return ids;
    std::error_code ec;
    if (std::filesystem::exists(spec, ec) && std::filesystem::is_regular_file(spec, ec)) {
        std::ifstream in(spec);
        std::ostringstream ss;
        ss << in.rdbuf();
        std::string content = ss.str();
        // If JSON (e.g. benchmarks/dev40.json), extract "id": "..." entries
        if (spec.size() >= 5 && spec.substr(spec.size() - 5) == ".json") {
            std::size_t pos = 0;
            while (true) {
                pos = content.find("\"id\"", pos);
                if (pos == std::string::npos) break;
                std::size_t colon = content.find(':', pos + 4);
                if (colon == std::string::npos) break;
                std::size_t q1 = content.find('"', colon + 1);
                if (q1 == std::string::npos) break;
                std::size_t q2 = content.find('"', q1 + 1);
                if (q2 == std::string::npos) break;
                std::string id = content.substr(q1 + 1, q2 - q1 - 1);
                if (!scored_only || id.rfind("scored_", 0) == 0) {
                    ids.push_back(std::move(id));
                }
                pos = q2 + 1;
            }
            return ids;
        }
        // Plain text file: one ID per line or whitespace-separated
        std::istringstream iss(content);
        std::string tok;
        while (iss >> tok) {
            if (!tok.empty() && (!scored_only || tok.rfind("scored_", 0) == 0)) {
                ids.push_back(std::move(tok));
            }
        }
        return ids;
    }
    // Comma-separated list
    std::size_t start = 0;
    while (start <= spec.size()) {
        std::size_t comma = spec.find(',', start);
        std::string tok = (comma == std::string::npos)
                              ? spec.substr(start)
                              : spec.substr(start, comma - start);
        if (!tok.empty() && (!scored_only || tok.rfind("scored_", 0) == 0)) {
            ids.push_back(std::move(tok));
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return ids;
}

inline std::string csv_escape(const std::string& s) {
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

struct SolutionRow {
    std::string id;
    std::vector<santa2026::Instruction> program;
    int length = 0;
    bool valid = false;
};

inline void write_submission_csv(const std::string& path, const std::vector<SolutionRow>& rows) {
    std::filesystem::path fp(path);
    if (fp.has_parent_path()) {
        std::filesystem::create_directories(fp.parent_path());
    }
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Cannot open output CSV: " + path);
    }
    out << "id,program\n";
    for (const auto& r : rows) {
        std::string prog_json = santa2026::serialize_program(r.program);
        out << r.id << "," << csv_escape(prog_json) << "\n";
    }
}

inline void write_per_puzzle_json(
    const std::string& out_dir,
    const SolutionRow& row,
    const santa2026::VerifyResult& vr) {
    std::filesystem::create_directories(out_dir);
    std::string fp = out_dir + "/" + row.id + ".json";
    std::ofstream out(fp);
    if (!out) return;
    std::string prog_json = santa2026::serialize_program(row.program);
    out << "{\n"
        << "  \"id\": \"" << row.id << "\",\n"
        << "  \"length\": " << row.length << ",\n"
        << "  \"valid\": " << (vr.valid ? "true" : "false") << ",\n"
        << "  \"peak_live_regs\": " << vr.peak_live_regs << ",\n"
        << "  \"program\": " << prog_json << "\n"
        << "}\n";
}

}  // namespace bigbank
