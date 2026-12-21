#pragma once

#include "types.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace d3wc {

inline std::vector<std::string> parse_csv_row(const std::string& line) {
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
                fields.push_back(cur);
                cur.clear();
            } else if (c != '\r') {
                cur.push_back(c);
            }
        }
    }
    fields.push_back(cur);
    return fields;
}

inline std::vector<uint64_t> parse_uint64_list(const std::string& s) {
    std::vector<uint64_t> out;
    std::size_t i = 0;
    while (i < s.size()) {
        if (std::isdigit(static_cast<unsigned char>(s[i]))) {
            uint64_t v = 0;
            while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
                v = v * 10 + static_cast<uint64_t>(s[i] - '0');
                ++i;
            }
            out.push_back(v);
        } else {
            ++i;
        }
    }
    return out;
}

inline std::vector<Instruction> parse_program_json(const std::string& s) {
    std::vector<Instruction> prog;
    std::size_t pos = 0;
    const std::size_t n = s.size();
    while (pos < n) {
        // Find opening quote of op character.
        while (pos < n && s[pos] != '"') ++pos;
        if (pos + 2 >= n) break;
        Op op = Op::Add;
        if (!char_to_op(s[pos + 1], op) || s[pos + 2] != '"') {
            ++pos;
            continue;
        }
        pos += 3;
        auto read_int = [&]() -> int {
            while (pos < n && !std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
            int val = 0;
            while (pos < n && std::isdigit(static_cast<unsigned char>(s[pos]))) {
                val = val * 10 + static_cast<int>(s[pos] - '0');
                ++pos;
            }
            return val;
        };
        int i = read_int();
        int j = read_int();
        int d = read_int();
        prog.push_back({op, i, j, d});
    }
    return prog;
}

inline std::vector<Puzzle> load_puzzles_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open puzzles CSV: " + path);
    std::string header_line;
    if (!std::getline(f, header_line)) throw std::runtime_error("Empty CSV: " + path);
    auto hdr = parse_csv_row(header_line);
    std::unordered_map<std::string, int> col;
    for (std::size_t i = 0; i < hdr.size(); ++i) col[hdr[i]] = static_cast<int>(i);

    auto get_col = [&](const std::string& name) -> int {
        auto it = col.find(name);
        if (it == col.end()) throw std::runtime_error("Missing column '" + name + "' in " + path);
        return it->second;
    };
    const int c_id = get_col("id");
    const int c_sv = get_col("starting_values");
    const int c_tg = get_col("targets");
    const int c_vl = get_col("value_limit");
    const int c_rg = get_col("registers");

    std::vector<Puzzle> puzzles;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        auto row = parse_csv_row(line);
        if (static_cast<int>(row.size()) <= std::max({c_id, c_sv, c_tg, c_vl, c_rg})) continue;
        Puzzle p;
        p.id = row[static_cast<std::size_t>(c_id)];
        p.starting_values = parse_uint64_list(row[static_cast<std::size_t>(c_sv)]);
        p.targets = parse_uint64_list(row[static_cast<std::size_t>(c_tg)]);
        p.value_limit = std::stoull(row[static_cast<std::size_t>(c_vl)]);
        p.registers = std::stoi(row[static_cast<std::size_t>(c_rg)]);
        puzzles.push_back(std::move(p));
    }
    return puzzles;
}

inline std::unordered_map<std::string, std::vector<Instruction>> load_programs_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open programs CSV: " + path);
    std::string header_line;
    if (!std::getline(f, header_line)) throw std::runtime_error("Empty CSV: " + path);
    auto hdr = parse_csv_row(header_line);
    std::unordered_map<std::string, int> col;
    for (std::size_t i = 0; i < hdr.size(); ++i) col[hdr[i]] = static_cast<int>(i);
    int c_id = col.count("id") ? col["id"] : 0;
    int c_prog = col.count("program") ? col["program"] : 1;

    std::unordered_map<std::string, std::vector<Instruction>> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        auto row = parse_csv_row(line);
        if (static_cast<int>(row.size()) <= std::max(c_id, c_prog)) continue;
        std::string pid = row[static_cast<std::size_t>(c_id)];
        if (!pid.empty()) {
            out[pid] = parse_program_json(row[static_cast<std::size_t>(c_prog)]);
        }
    }
    return out;
}

inline std::string serialize_program_json(const std::vector<Instruction>& prog) {
    std::string s;
    s.reserve(prog.size() * 14 + 4);
    s.push_back('[');
    for (std::size_t i = 0; i < prog.size(); ++i) {
        if (i > 0) s.push_back(',');
        s.append("[\"");
        s.push_back(op_to_char(prog[i].op));
        s.append("\",");
        s.append(std::to_string(prog[i].i));
        s.push_back(',');
        s.append(std::to_string(prog[i].j));
        s.push_back(',');
        s.append(std::to_string(prog[i].d));
        s.push_back(']');
    }
    s.push_back(']');
    return s;
}

inline void write_submission_csv(
    const std::string& path,
    const std::vector<std::pair<std::string, std::vector<Instruction>>>& rows) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("Cannot open output CSV: " + path);
    f << "id,program\n";
    for (const auto& [pid, prog] : rows) {
        std::string js = serialize_program_json(prog);
        f << pid << ",\"";
        for (char c : js) {
            if (c == '"') f << "\"\"";
            else f << c;
        }
        f << "\"\n";
    }
}

}  // namespace d3wc
