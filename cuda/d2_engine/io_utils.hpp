#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "verifier.hpp"

namespace d2_engine {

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
            if (c == '"') {
                in_quotes = true;
            } else if (c == ',') {
                fields.push_back(std::move(cur));
                cur.clear();
            } else if (c == '\r') {
                // ignore CR
            } else {
                cur.push_back(c);
            }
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
        if (s[i] == '-') {
            neg = true;
            ++i;
        }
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

// Parse puzzle IDs from dev40.json, shard_spec.json, comma-separated list, or newline-delimited file
inline std::vector<std::string> parse_ids_spec(const std::string& ids_arg) {
    std::vector<std::string> ids;
    if (ids_arg.empty()) return ids;

    namespace fs = std::filesystem;
    std::error_code ec;
    if (ids_arg.find(',') == std::string::npos &&
        fs::exists(ids_arg, ec) && !ec &&
        fs::is_regular_file(ids_arg, ec) && !ec) {
        std::string text = read_file_all(ids_arg);
        // Check if JSON file (dev40.json has "id": "...", shard_spec.json has "puzzle_ids": [...])
        if (ids_arg.size() >= 5 && ids_arg.substr(ids_arg.size() - 5) == ".json") {
            // Look for "puzzle_ids" array first (shard_spec.json)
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
            // Otherwise extract all "id": "..." occurrences (dev40.json)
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
        // Plain text file: one ID per line or comma-separated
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

    // Comma-separated CLI string
    std::stringstream ss(ids_arg);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) ids.push_back(item);
    }
    return ids;
}

// Extract program array substring [[...]] from a JSON object file {"id":..., "program":[[...]]} or bare [[...]]
inline bool extract_program_array_from_json(const std::string& content, std::string& arr_out) {
    size_t start = content.find("\"program\"");
    if (start != std::string::npos) {
        size_t colon = content.find(':', start + 9);
        if (colon == std::string::npos) return false;
        size_t lb = content.find('[', colon + 1);
        if (lb == std::string::npos) return false;
        int depth = 0;
        bool in_str = false;
        for (size_t i = lb; i < content.size(); ++i) {
            char c = content[i];
            if (c == '"' && (i == 0 || content[i - 1] != '\\')) in_str = !in_str;
            if (!in_str) {
                if (c == '[') ++depth;
                else if (c == ']') {
                    --depth;
                    if (depth == 0) {
                        arr_out = content.substr(lb, i - lb + 1);
                        return true;
                    }
                }
            }
        }
        return false;
    }
    // Bare program array
    size_t lb = content.find('[');
    size_t rb = content.rfind(']');
    if (lb != std::string::npos && rb != std::string::npos && rb > lb) {
        arr_out = content.substr(lb, rb - lb + 1);
        return true;
    }
    return false;
}

// Load initial seed programs from CSV, directory of <id>.json, or single JSON map {id: [[...]]}
inline std::unordered_map<std::string, std::vector<santa2026::Instruction>> load_init_programs(
    const std::string& init_path) {
    std::unordered_map<std::string, std::vector<santa2026::Instruction>> out;
    if (init_path.empty()) return out;

    namespace fs = std::filesystem;
    if (!fs::exists(init_path)) {
        throw std::runtime_error("Init path does not exist: " + init_path);
    }

    if (fs::is_directory(init_path)) {
        for (const auto& entry : fs::directory_iterator(init_path)) {
            if (!entry.is_regular_file()) continue;
            if (entry.path().extension() != ".json") continue;
            std::string pid = entry.path().stem().string();
            std::string body = read_file_all(entry.path().string());
            std::string arr;
            if (!extract_program_array_from_json(body, arr)) continue;
            std::vector<santa2026::Instruction> prog;
            std::string err;
            if (santa2026::parse_program_json(arr, prog, err)) {
                out[pid] = std::move(prog);
            }
        }
        return out;
    }

    std::string ext = fs::path(init_path).extension().string();
    if (ext == ".csv") {
        std::ifstream in(init_path);
        if (!in) throw std::runtime_error("Cannot open init CSV: " + init_path);
        std::string line;
        std::getline(in, line);  // skip header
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

    if (ext == ".json") {
        std::string body = read_file_all(init_path);
        // Simple map parser: {"scored_0001": [[...]], ...}
        size_t pos = 0;
        while (pos < body.size()) {
            size_t q1 = body.find('"', pos);
            if (q1 == std::string::npos) break;
            size_t q2 = body.find('"', q1 + 1);
            if (q2 == std::string::npos) break;
            std::string key = body.substr(q1 + 1, q2 - q1 - 1);
            size_t colon = body.find(':', q2 + 1);
            if (colon == std::string::npos) break;
            size_t next = colon + 1;
            while (next < body.size() && std::isspace(static_cast<unsigned char>(body[next]))) ++next;
            if (next < body.size() && body[next] == '[') {
                int depth = 0;
                bool in_str = false;
                size_t end = next;
                for (; end < body.size(); ++end) {
                    char c = body[end];
                    if (c == '"' && (end == 0 || body[end - 1] != '\\')) in_str = !in_str;
                    if (!in_str) {
                        if (c == '[') ++depth;
                        else if (c == ']') {
                            --depth;
                            if (depth == 0) break;
                        }
                    }
                }
                std::string arr = body.substr(next, end - next + 1);
                std::vector<santa2026::Instruction> prog;
                std::string err;
                if (santa2026::parse_program_json(arr, prog, err)) {
                    out[key] = std::move(prog);
                }
                pos = end + 1;
            } else {
                pos = next;
            }
        }
        return out;
    }

    throw std::runtime_error("Unsupported init path format: " + init_path);
}

inline void write_program_json_file(
    const std::string& out_dir,
    const std::string& pid,
    const std::vector<santa2026::Instruction>& prog) {
    namespace fs = std::filesystem;
    fs::create_directories(out_dir);
    std::string path = (fs::path(out_dir) / (pid + ".json")).string();
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write output JSON: " + path);
    out << "{\"id\":\"" << pid << "\",\"program\":" << santa2026::serialize_program(prog) << "}\n";
}

inline void write_submission_csv(
    const std::string& csv_path,
    const std::vector<std::string>& ordered_ids,
    const std::unordered_map<std::string, std::vector<santa2026::Instruction>>& progs) {
    namespace fs = std::filesystem;
    fs::path p(csv_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream out(csv_path);
    if (!out) throw std::runtime_error("Cannot write output CSV: " + csv_path);
    out << "id,program\n";
    for (const auto& pid : ordered_ids) {
        auto it = progs.find(pid);
        if (it == progs.end()) continue;
        std::string js = santa2026::serialize_program(it->second);
        out << pid << ",\"";
        for (char c : js) {
            if (c == '"') out << "\"\"";
            else out << c;
        }
        out << "\"\n";
    }
}

}  // namespace io
}  // namespace d2_engine
