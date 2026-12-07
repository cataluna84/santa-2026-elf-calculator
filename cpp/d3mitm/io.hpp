#pragma once

// Clean-room RFC-4180 CSV I/O and ID filtering for Santa 2026 D3-MITM solver.

#include <cctype>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "verifier.hpp"

namespace d3mitm {

inline std::vector<std::string> parse_csv_line(const std::string& line) {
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

inline std::vector<int64_t> parse_int_list(std::string_view s) {
    std::vector<int64_t> out;
    std::size_t pos = 0;
    while (pos < s.size()) {
        while (pos < s.size() && !std::isdigit(static_cast<unsigned char>(s[pos])) && s[pos] != '-') {
            ++pos;
        }
        if (pos >= s.size()) break;
        bool neg = false;
        if (s[pos] == '-') {
            neg = true;
            ++pos;
        }
        int64_t val = 0;
        bool any = false;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
            val = val * 10 + (s[pos] - '0');
            any = true;
            ++pos;
        }
        if (any) out.push_back(neg ? -val : val);
    }
    return out;
}

inline std::vector<santa2026::Puzzle> load_puzzles_csv(
    const std::string& path,
    const std::unordered_set<std::string>* filter_ids = nullptr) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open puzzles CSV: " + path);
    std::string header_line;
    if (!std::getline(in, header_line)) {
        throw std::runtime_error("Empty puzzles CSV: " + path);
    }
    auto header = parse_csv_line(header_line);
    int col_id = -1, col_sv = -1, col_t = -1, col_lim = -1, col_reg = -1;
    for (int i = 0; i < static_cast<int>(header.size()); ++i) {
        if (header[i] == "id") col_id = i;
        else if (header[i] == "starting_values") col_sv = i;
        else if (header[i] == "targets") col_t = i;
        else if (header[i] == "value_limit") col_lim = i;
        else if (header[i] == "registers") col_reg = i;
    }
    if (col_id < 0 || col_sv < 0 || col_t < 0 || col_lim < 0) {
        throw std::runtime_error("Missing required columns in puzzles CSV: " + path);
    }

    std::vector<santa2026::Puzzle> puzzles;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_line(line);
        if (static_cast<int>(cols.size()) <= std::max({col_id, col_sv, col_t, col_lim})) continue;
        const std::string& pid = cols[col_id];
        if (filter_ids && !filter_ids->empty() && !filter_ids->count(pid)) continue;
        santa2026::Puzzle p;
        p.id = pid;
        p.starting_values = parse_int_list(cols[col_sv]);
        p.targets = parse_int_list(cols[col_t]);
        p.value_limit = std::stoll(cols[col_lim]);
        p.registers = (col_reg >= 0 && col_reg < static_cast<int>(cols.size()) && !cols[col_reg].empty())
                          ? std::stoi(cols[col_reg])
                          : santa2026::kDefaultRegisters;
        puzzles.push_back(std::move(p));
    }
    return puzzles;
}

inline std::unordered_set<std::string> parse_ids_arg(const std::string& arg) {
    std::unordered_set<std::string> ids;
    if (arg.empty()) return ids;
    // Check if arg is a JSON file path
    if (arg.size() > 5 && arg.substr(arg.size() - 5) == ".json") {
        std::ifstream in(arg);
        if (!in) throw std::runtime_error("Cannot open IDs JSON: " + arg);
        std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        // Extract every "id": "..." occurrence
        std::size_t pos = 0;
        while ((pos = content.find("\"id\"", pos)) != std::string::npos) {
            pos = content.find(':', pos + 4);
            if (pos == std::string::npos) break;
            pos = content.find('"', pos + 1);
            if (pos == std::string::npos) break;
            std::size_t end = content.find('"', pos + 1);
            if (end == std::string::npos) break;
            ids.insert(content.substr(pos + 1, end - pos - 1));
            pos = end + 1;
        }
        return ids;
    }
    std::stringstream ss(arg);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) ids.insert(tok);
    }
    return ids;
}

inline std::string csv_escape(const std::string& s) {
    bool need_quotes = false;
    for (char c : s) {
        if (c == ',' || c == '"' || c == '\n' || c == '\r') {
            need_quotes = true;
            break;
        }
    }
    if (!need_quotes) return s;
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (char c : s) {
        if (c == '"') out.push_back('"');
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

inline void write_submission_csv(
    const std::string& path,
    const std::vector<std::pair<std::string, std::string>>& rows) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write CSV: " + path);
    out << "id,program\n";
    for (const auto& [id, prog] : rows) {
        out << csv_escape(id) << ',' << csv_escape(prog) << '\n';
    }
}

}  // namespace d3mitm
