#pragma once

// Clean-room CSV and lightweight JSON I/O for Struct-LNS v2 (zero external dependencies).

#include "common.hpp"

#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>

namespace struct_lns {

inline std::vector<std::string> parse_csv_line(const std::string& line) {
    std::vector<std::string> cols;
    std::string cur;
    bool in_quotes = false;
    const size_t n = line.size();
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
                cols.push_back(cur);
                cur.clear();
            } else if (c != '\r') {
                cur.push_back(c);
            }
        }
    }
    cols.push_back(cur);
    return cols;
}

inline std::vector<u64> parse_u64_list(const std::string& s) {
    std::vector<u64> out;
    size_t pos = 0;
    while (pos < s.size()) {
        while (pos < s.size() && !std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
        if (pos >= s.size()) break;
        u64 v = 0;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
            v = v * 10ULL + static_cast<u64>(s[pos] - '0');
            ++pos;
        }
        out.push_back(v);
    }
    return out;
}

inline std::vector<PuzzleRecord> load_puzzles_csv(const std::string& csv_path) {
    std::ifstream ifs(csv_path);
    if (!ifs) throw std::runtime_error("Cannot open puzzles CSV: " + csv_path);
    std::string header_line;
    if (!std::getline(ifs, header_line)) throw std::runtime_error("Empty puzzles CSV: " + csv_path);
    auto hdr = parse_csv_line(header_line);
    std::unordered_map<std::string, int> col;
    for (int i = 0; i < static_cast<int>(hdr.size()); ++i) col[hdr[static_cast<size_t>(i)]] = i;

    auto get_col = [&](const std::vector<std::string>& row, const std::string& name) -> std::string {
        auto it = col.find(name);
        if (it == col.end() || it->second >= static_cast<int>(row.size())) return "";
        return row[static_cast<size_t>(it->second)];
    };

    std::vector<PuzzleRecord> out;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto row = parse_csv_line(line);
        std::string id = get_col(row, "id");
        if (id.empty()) continue;
        PuzzleRecord pr;
        pr.id = id;
        pr.family = get_col(row, "family");
        auto starts = parse_u64_list(get_col(row, "starting_values"));
        auto targets = parse_u64_list(get_col(row, "targets"));
        u64 vlim = 1000000000000000000ULL;
        std::string vlim_s = get_col(row, "value_limit");
        if (!vlim_s.empty()) vlim = std::stoull(vlim_s);
        int regs = 48;
        std::string reg_s = get_col(row, "registers");
        if (!reg_s.empty()) regs = std::stoi(reg_s);

        pr.spec.starting_values = starts;
        pr.spec.targets = targets;
        pr.spec.value_limit = vlim;
        pr.spec.num_registers = regs;

        pr.verifier_puzzle.id = id;
        for (u64 s : starts) pr.verifier_puzzle.starting_values.push_back(static_cast<i64>(s));
        for (u64 t : targets) pr.verifier_puzzle.targets.push_back(static_cast<i64>(t));
        pr.verifier_puzzle.value_limit = static_cast<i64>(vlim);
        pr.verifier_puzzle.registers = regs;

        out.push_back(std::move(pr));
    }
    return out;
}

inline std::unordered_map<std::string, std::vector<reg_sched::Instruction>> load_programs_csv(
    const std::string& csv_path) {
    std::ifstream ifs(csv_path);
    if (!ifs) throw std::runtime_error("Cannot open init CSV: " + csv_path);
    std::string line;
    if (!std::getline(ifs, line)) return {};
    std::unordered_map<std::string, std::vector<reg_sched::Instruction>> out;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto row = parse_csv_line(line);
        if (row.size() < 2 || row[0].empty()) continue;
        std::vector<santa2026::Instruction> vp;
        std::string err;
        if (santa2026::parse_program_json(row[1], vp, err)) {
            out[row[0]] = to_sched_program(vp);
        }
    }
    return out;
}

inline std::vector<std::string> load_id_filter(const std::string& arg) {
    std::vector<std::string> ids;
    if (arg.empty()) return ids;
    if (std::filesystem::is_regular_file(arg)) {
        std::ifstream ifs(arg);
        std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        // Check if JSON or plain line-separated text
        size_t p = 0;
        while (p < content.size() && std::isspace(static_cast<unsigned char>(content[p]))) ++p;
        if (p < content.size() && (content[p] == '{' || content[p] == '[')) {
            // Extract all quoted tokens starting with "scored_" or "practice_"
            size_t pos = 0;
            std::unordered_set<std::string> seen;
            while ((pos = content.find('"', pos)) != std::string::npos) {
                size_t end = content.find('"', pos + 1);
                if (end == std::string::npos) break;
                std::string tok = content.substr(pos + 1, end - pos - 1);
                if ((tok.rfind("scored_", 0) == 0 || tok.rfind("practice_", 0) == 0) &&
                    seen.insert(tok).second) {
                    ids.push_back(tok);
                }
                pos = end + 1;
            }
        } else {
            std::istringstream iss(content);
            std::string ln;
            while (std::getline(iss, ln)) {
                while (!ln.empty() && std::isspace(static_cast<unsigned char>(ln.back()))) ln.pop_back();
                size_t s = 0;
                while (s < ln.size() && std::isspace(static_cast<unsigned char>(ln[s]))) ++s;
                if (s < ln.size()) ids.push_back(ln.substr(s));
            }
        }
    } else {
        std::istringstream iss(arg);
        std::string tok;
        while (std::getline(iss, tok, ',')) {
            if (!tok.empty()) ids.push_back(tok);
        }
    }
    return ids;
}

// Lightweight recursive-descent parser for pilot60_hints.json
namespace json_mini {

inline void skip_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
}

inline bool parse_string(const std::string& s, size_t& pos, std::string& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size() && s[pos] != '"') {
        if (s[pos] == '\\' && pos + 1 < s.size()) {
            ++pos;
            out.push_back(s[pos++]);
        } else {
            out.push_back(s[pos++]);
        }
    }
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    return true;
}

inline bool parse_u64(const std::string& s, size_t& pos, u64& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) return false;
    u64 v = 0;
    while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
        v = v * 10ULL + static_cast<u64>(s[pos++] - '0');
    }
    out = v;
    return true;
}

inline bool parse_double(const std::string& s, size_t& pos, double& out) {
    skip_ws(s, pos);
    size_t start = pos;
    if (pos < s.size() && (s[pos] == '-' || s[pos] == '+')) ++pos;
    while (pos < s.size() && (std::isdigit(static_cast<unsigned char>(s[pos])) ||
                              s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E' ||
                              s[pos] == '+' || s[pos] == '-')) {
        ++pos;
    }
    if (pos == start) return false;
    out = std::stod(s.substr(start, pos - start));
    return true;
}

inline void skip_value(const std::string& s, size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size()) return;
    char c = s[pos];
    if (c == '"') {
        std::string tmp;
        parse_string(s, pos, tmp);
    } else if (c == '{') {
        ++pos;
        skip_ws(s, pos);
        while (pos < s.size() && s[pos] != '}') {
            std::string k;
            parse_string(s, pos, k);
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == ':') ++pos;
            skip_value(s, pos);
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == ',') ++pos;
            skip_ws(s, pos);
        }
        if (pos < s.size() && s[pos] == '}') ++pos;
    } else if (c == '[') {
        ++pos;
        skip_ws(s, pos);
        while (pos < s.size() && s[pos] != ']') {
            skip_value(s, pos);
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == ',') ++pos;
            skip_ws(s, pos);
        }
        if (pos < s.size() && s[pos] == ']') ++pos;
    } else {
        while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
               !std::isspace(static_cast<unsigned char>(s[pos]))) {
            ++pos;
        }
    }
}

inline bool parse_u64_array(const std::string& s, size_t& pos, std::vector<u64>& out) {
    out.clear();
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') return false;
    ++pos;
    skip_ws(s, pos);
    while (pos < s.size() && s[pos] != ']') {
        u64 v = 0;
        if (!parse_u64(s, pos, v)) return false;
        out.push_back(v);
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') ++pos;
        skip_ws(s, pos);
    }
    if (pos < s.size() && s[pos] == ']') ++pos;
    return true;
}

inline bool parse_int_array(const std::string& s, size_t& pos, std::vector<int>& out) {
    std::vector<u64> tmp;
    if (!parse_u64_array(s, pos, tmp)) return false;
    out.clear();
    for (u64 v : tmp) out.push_back(static_cast<int>(v));
    return true;
}

}  // namespace json_mini

inline std::unordered_map<std::string, PuzzleHints> load_hints_json(const std::string& path) {
    std::unordered_map<std::string, PuzzleHints> out;
    if (path.empty()) return out;
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open hints JSON: " + path);
    std::string s((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    size_t pos = 0;
    json_mini::skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '{') return out;
    ++pos;
    json_mini::skip_ws(s, pos);
    while (pos < s.size() && s[pos] != '}') {
        std::string pid;
        if (!json_mini::parse_string(s, pos, pid)) break;
        json_mini::skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ':') ++pos;
        json_mini::skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != '{') {
            json_mini::skip_value(s, pos);
        } else {
            ++pos;
            PuzzleHints ph;
            ph.id = pid;
            json_mini::skip_ws(s, pos);
            while (pos < s.size() && s[pos] != '}') {
                std::string k;
                if (!json_mini::parse_string(s, pos, k)) break;
                json_mini::skip_ws(s, pos);
                if (pos < s.size() && s[pos] == ':') ++pos;
                if (k == "atoms") {
                    json_mini::parse_u64_array(s, pos, ph.atoms);
                } else if (k == "basis_primes") {
                    json_mini::parse_u64_array(s, pos, ph.basis_primes);
                } else if (k == "hubs") {
                    json_mini::skip_ws(s, pos);
                    if (pos < s.size() && s[pos] == '[') {
                        ++pos;
                        json_mini::skip_ws(s, pos);
                        while (pos < s.size() && s[pos] != ']') {
                            if (s[pos] == '{') {
                                ++pos;
                                HubHint hh;
                                json_mini::skip_ws(s, pos);
                                while (pos < s.size() && s[pos] != '}') {
                                    std::string hk;
                                    if (!json_mini::parse_string(s, pos, hk)) break;
                                    json_mini::skip_ws(s, pos);
                                    if (pos < s.size() && s[pos] == ':') ++pos;
                                    if (hk == "d") json_mini::parse_u64(s, pos, hh.d);
                                    else if (hk == "mdl") json_mini::parse_double(s, pos, hh.mdl);
                                    else if (hk == "status") json_mini::parse_string(s, pos, hh.status);
                                    else if (hk == "targets") json_mini::parse_int_array(s, pos, hh.targets);
                                    else json_mini::skip_value(s, pos);
                                    json_mini::skip_ws(s, pos);
                                    if (pos < s.size() && s[pos] == ',') ++pos;
                                    json_mini::skip_ws(s, pos);
                                }
                                if (pos < s.size() && s[pos] == '}') ++pos;
                                if (hh.d >= 16) ph.hubs.push_back(std::move(hh));
                            } else {
                                json_mini::skip_value(s, pos);
                            }
                            json_mini::skip_ws(s, pos);
                            if (pos < s.size() && s[pos] == ',') ++pos;
                            json_mini::skip_ws(s, pos);
                        }
                        if (pos < s.size() && s[pos] == ']') ++pos;
                    }
                } else {
                    json_mini::skip_value(s, pos);
                }
                json_mini::skip_ws(s, pos);
                if (pos < s.size() && s[pos] == ',') ++pos;
                json_mini::skip_ws(s, pos);
            }
            if (pos < s.size() && s[pos] == '}') ++pos;
            out[pid] = std::move(ph);
        }
        json_mini::skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') ++pos;
        json_mini::skip_ws(s, pos);
    }
    return out;
}

inline void write_programs_csv(
    const std::string& csv_path,
    const std::vector<std::string>& ordered_ids,
    const std::unordered_map<std::string, std::vector<reg_sched::Instruction>>& progs) {
    std::filesystem::path p(csv_path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream ofs(csv_path);
    if (!ofs) throw std::runtime_error("Cannot write CSV: " + csv_path);
    ofs << "id,program\n";
    for (const auto& pid : ordered_ids) {
        auto it = progs.find(pid);
        if (it == progs.end()) continue;
        std::string s = santa2026::serialize_program(to_verifier_program(it->second));
        ofs << pid << ",\"";
        for (char c : s) {
            if (c == '"') ofs << "\"\"";
            else ofs << c;
        }
        ofs << "\"\n";
    }
}

}  // namespace struct_lns
