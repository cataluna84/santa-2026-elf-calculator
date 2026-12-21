#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "verifier.hpp"

namespace bilinear_mitm {
namespace io {

inline std::vector<std::string> parse_csv_row(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool in_quotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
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
            if (c == '"') in_quotes = true;
            else if (c == ',') { fields.push_back(std::move(cur)); cur.clear(); }
            else if (c != '\r') cur.push_back(c);
        }
    }
    fields.push_back(std::move(cur));
    return fields;
}

inline std::vector<int64_t> parse_int_list(const std::string& s) {
    std::vector<int64_t> vals;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && !std::isdigit(static_cast<unsigned char>(s[i])) && s[i] != '-') ++i;
        if (i >= s.size()) break;
        bool neg = false;
        if (s[i] == '-') { neg = true; ++i; }
        int64_t v = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            v = v * 10 + (s[i] - '0');
            ++i;
        }
        vals.push_back(neg ? -v : v);
    }
    return vals;
}

inline std::unordered_map<std::string, santa2026::Puzzle> load_puzzles_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open puzzles CSV: " + path);
    std::string line;
    if (!std::getline(in, line)) throw std::runtime_error("Empty puzzles CSV: " + path);

    std::unordered_map<std::string, santa2026::Puzzle> out;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (cols.size() < 5) continue;
        santa2026::Puzzle p;
        p.id = cols[0];
        p.starting_values = parse_int_list(cols[1]);
        p.targets = parse_int_list(cols[2]);
        p.value_limit = std::stoll(cols[3]);
        p.registers = std::stoi(cols[4]);
        out[p.id] = std::move(p);
    }
    return out;
}

inline std::string read_file_all(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

inline std::vector<std::string> parse_ids_spec(const std::string& ids_arg) {
    std::vector<std::string> ids;
    if (ids_arg.empty()) return ids;

    namespace fs = std::filesystem;
    std::error_code ec;
    if (ids_arg.find(',') == std::string::npos &&
        fs::exists(ids_arg, ec) && !ec && fs::is_regular_file(ids_arg, ec) && !ec) {
        std::string text = read_file_all(ids_arg);
        if (ids_arg.size() >= 5 && ids_arg.substr(ids_arg.size() - 5) == ".json") {
            size_t pids_pos = text.find("\"puzzle_ids\"");
            if (pids_pos != std::string::npos) {
                size_t lb = text.find('[', pids_pos);
                size_t rb = text.find(']', lb);
                if (lb != std::string::npos && rb != std::string::npos) {
                    size_t pos = lb;
                    while (pos < rb) {
                        size_t q1 = text.find('"', pos);
                        if (q1 == std::string::npos || q1 >= rb) break;
                        size_t q2 = text.find('"', q1 + 1);
                        if (q2 == std::string::npos || q2 >= rb) break;
                        ids.push_back(text.substr(q1 + 1, q2 - q1 - 1));
                        pos = q2 + 1;
                    }
                    return ids;
                }
            }
            size_t pos = 0;
            while (true) {
                size_t k = text.find("\"id\"", pos);
                if (k == std::string::npos) break;
                size_t colon = text.find(':', k + 4);
                if (colon == std::string::npos) break;
                size_t q1 = text.find('"', colon + 1);
                if (q1 == std::string::npos) break;
                size_t q2 = text.find('"', q1 + 1);
                if (q2 == std::string::npos) break;
                ids.push_back(text.substr(q1 + 1, q2 - q1 - 1));
                pos = q2 + 1;
            }
            return ids;
        }
        std::istringstream iss(text);
        std::string tok;
        while (iss >> tok) {
            std::stringstream ss(tok);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) ids.push_back(item);
            }
        }
        return ids;
    }

    std::stringstream ss(ids_arg);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) ids.push_back(item);
    }
    return ids;
}

inline bool extract_program_array_from_json(const std::string& text, std::string& out_arr) {
    size_t pos = text.find("\"program\"");
    size_t start = 0;
    if (pos != std::string::npos) {
        start = text.find('[', pos);
    } else {
        start = text.find('[');
    }
    if (start == std::string::npos) return false;
    int depth = 0;
    bool in_str = false;
    for (size_t i = start; i < text.size(); ++i) {
        char c = text[i];
        if (c == '"' && (i == 0 || text[i - 1] != '\\')) in_str = !in_str;
        if (in_str) continue;
        if (c == '[') ++depth;
        else if (c == ']') {
            --depth;
            if (depth == 0) {
                out_arr = text.substr(start, i - start + 1);
                return true;
            }
        }
    }
    return false;
}

inline std::unordered_map<std::string, std::vector<santa2026::Instruction>> load_init_programs(
    const std::string& path) {
    std::unordered_map<std::string, std::vector<santa2026::Instruction>> out;
    if (path.empty()) return out;

    namespace fs = std::filesystem;
    if (fs::is_directory(path)) {
        for (const auto& entry : fs::directory_iterator(path)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".json") continue;
            std::string id = entry.path().stem().string();
            std::string txt = read_file_all(entry.path().string());
            std::string arr;
            if (!extract_program_array_from_json(txt, arr)) continue;
            std::vector<santa2026::Instruction> prog;
            std::string err;
            if (santa2026::parse_program_json(arr, prog, err)) {
                out[id] = std::move(prog);
            }
        }
        return out;
    }

    // CSV format: id,program
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open warm-start file: " + path);
    std::string line;
    if (!std::getline(in, line)) return out;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (cols.size() < 2) continue;
        std::vector<santa2026::Instruction> prog;
        std::string err;
        if (santa2026::parse_program_json(cols[1], prog, err)) {
            out[cols[0]] = std::move(prog);
        }
    }
    return out;
}

inline void write_program_json_file(
    const std::string& dir,
    const std::string& id,
    const std::vector<santa2026::Instruction>& prog) {
    namespace fs = std::filesystem;
    fs::create_directories(dir);
    fs::path p = fs::path(dir) / (id + ".json");
    std::ofstream out(p);
    if (!out) throw std::runtime_error("Cannot write JSON: " + p.string());
    out << "{\"id\":\"" << id << "\",\"length\":" << prog.size()
        << ",\"program\":" << santa2026::serialize_program(prog) << "}\n";
}

inline void write_submission_csv(
    const std::string& csv_path,
    const std::vector<std::string>& ordered_ids,
    const std::unordered_map<std::string, std::vector<santa2026::Instruction>>& programs) {
    namespace fs = std::filesystem;
    fs::path p(csv_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream out(csv_path);
    if (!out) throw std::runtime_error("Cannot write CSV: " + csv_path);
    out << "id,program\n";
    for (const auto& id : ordered_ids) {
        auto it = programs.find(id);
        if (it == programs.end()) continue;
        std::string s = santa2026::serialize_program(it->second);
        out << id << ",\"";
        for (char c : s) {
            if (c == '"') out << "\"\"";
            else out << c;
        }
        out << "\"\n";
    }
}

}  // namespace io
}  // namespace bilinear_mitm
