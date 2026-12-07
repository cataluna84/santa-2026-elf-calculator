#pragma once

#include "types.hpp"

#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace elf {

inline std::vector<std::string> parse_csv_row(const std::string& line) {
    std::vector<std::string> cols;
    std::string cur;
    bool in_quotes = false;
    size_t n = line.size();
    for (size_t i = 0; i < n; ++i) {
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
            } else if (c != '\r') {
                cur.push_back(c);
            }
        }
    }
    cols.push_back(std::move(cur));
    return cols;
}

inline std::vector<uint64_t> parse_u64_array(const std::string& s) {
    std::vector<uint64_t> out;
    uint64_t cur = 0;
    bool in_num = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') {
            cur = cur * 10ULL + static_cast<uint64_t>(c - '0');
            in_num = true;
        } else {
            if (in_num) {
                out.push_back(cur);
                cur = 0;
                in_num = false;
            }
        }
    }
    if (in_num) out.push_back(cur);
    return out;
}

inline std::vector<Puzzle> load_puzzles_csv(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Failed to open puzzles CSV: " + path);
    std::string header_line;
    if (!std::getline(ifs, header_line)) {
        throw std::runtime_error("Empty puzzles CSV: " + path);
    }
    auto headers = parse_csv_row(header_line);
    std::unordered_map<std::string, int> col_idx;
    for (size_t i = 0; i < headers.size(); ++i) {
        col_idx[headers[i]] = static_cast<int>(i);
    }
    auto req = [&](const std::string& name) -> int {
        auto it = col_idx.find(name);
        if (it == col_idx.end()) throw std::runtime_error("Missing column: " + name);
        return it->second;
    };
    int idx_id = req("id");
    int idx_sv = req("starting_values");
    int idx_tg = req("targets");
    int idx_vl = req("value_limit");
    int idx_reg = req("registers");
    int idx_fam = col_idx.count("family") ? col_idx["family"] : -1;
    int idx_tier = col_idx.count("design_tier") ? col_idx["design_tier"] : -1;
    int idx_lb = col_idx.count("lower_bound") ? col_idx["lower_bound"] : -1;

    std::vector<Puzzle> puzzles;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (static_cast<int>(cols.size()) <= std::max({idx_id, idx_sv, idx_tg, idx_vl, idx_reg})) {
            continue;
        }
        Puzzle p;
        p.id = cols[idx_id];
        p.starting_values = parse_u64_array(cols[idx_sv]);
        p.targets = parse_u64_array(cols[idx_tg]);
        p.value_limit = std::stoull(cols[idx_vl]);
        p.registers = std::stoi(cols[idx_reg]);
        if (idx_fam >= 0 && idx_fam < static_cast<int>(cols.size())) p.family = cols[idx_fam];
        if (idx_tier >= 0 && idx_tier < static_cast<int>(cols.size())) p.design_tier = cols[idx_tier];
        if (idx_lb >= 0 && idx_lb < static_cast<int>(cols.size()) && !cols[idx_lb].empty()) {
            p.lower_bound = std::stoi(cols[idx_lb]);
        }
        puzzles.push_back(std::move(p));
    }
    return puzzles;
}

inline std::string serialize_program_json(const Program& prog) {
    std::string out;
    out.reserve(prog.size() * 14 + 4);
    out.push_back('[');
    for (size_t k = 0; k < prog.size(); ++k) {
        if (k > 0) out.push_back(',');
        const auto& ins = prog[k];
        out.append("[\"");
        out.push_back(op_char(ins.op));
        out.append("\",");
        out.append(std::to_string(ins.i));
        out.push_back(',');
        out.append(std::to_string(ins.j));
        out.push_back(',');
        out.append(std::to_string(ins.d));
        out.push_back(']');
    }
    out.push_back(']');
    return out;
}

inline std::string csv_escape_program(const std::string& json) {
    std::string out;
    out.reserve(json.size() + json.size() / 4 + 4);
    out.push_back('"');
    for (char c : json) {
        if (c == '"') {
            out.push_back('"');
            out.push_back('"');
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
    return out;
}

} // namespace elf
