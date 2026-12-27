#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../include/verifier.hpp"
#include "../scheduler/reg_sched.hpp"

namespace lab_rad {

__extension__ using u128 = unsigned __int128;

struct PuzzleData {
    std::string id;
    std::vector<uint64_t> sv;
    std::vector<uint64_t> tg;
    uint64_t vl = 0;
    int registers = 48;
};

inline std::vector<uint64_t> parse_u64_array(const std::string& s) {
    std::vector<uint64_t> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] < '0' || s[i] > '9')) ++i;
        if (i >= s.size()) break;
        uint64_t v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            v = v * 10ULL + static_cast<uint64_t>(s[i] - '0');
            ++i;
        }
        out.push_back(v);
    }
    return out;
}

inline std::vector<std::string> parse_csv_row(const std::string& line) {
    std::vector<std::string> cols;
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

inline std::unordered_map<std::string, PuzzleData> load_puzzles_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open puzzles CSV: " + path);
    std::string line;
    if (!std::getline(f, line)) throw std::runtime_error("Empty puzzles CSV: " + path);
    auto hdr = parse_csv_row(line);
    int c_id = -1, c_sv = -1, c_tg = -1, c_vl = -1, c_reg = -1;
    for (int i = 0; i < static_cast<int>(hdr.size()); ++i) {
        if (hdr[i] == "id") c_id = i;
        else if (hdr[i] == "starting_values") c_sv = i;
        else if (hdr[i] == "targets") c_tg = i;
        else if (hdr[i] == "value_limit") c_vl = i;
        else if (hdr[i] == "registers") c_reg = i;
    }
    if (c_id < 0 || c_sv < 0 || c_tg < 0 || c_vl < 0 || c_reg < 0) {
        throw std::runtime_error("Missing required columns in " + path);
    }
    std::unordered_map<std::string, PuzzleData> mp;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (static_cast<int>(cols.size()) <= std::max({c_id, c_sv, c_tg, c_vl, c_reg})) continue;
        PuzzleData p;
        p.id = cols[c_id];
        p.sv = parse_u64_array(cols[c_sv]);
        p.tg = parse_u64_array(cols[c_tg]);
        p.vl = std::stoull(cols[c_vl]);
        p.registers = std::stoi(cols[c_reg]);
        mp[p.id] = std::move(p);
    }
    return mp;
}

inline std::unordered_map<std::string, std::string> load_head_csv(const std::string& path) {
    std::unordered_map<std::string, std::string> mp;
    if (path.empty()) return mp;
    std::ifstream f(path);
    if (!f) return mp;
    std::string line;
    if (!std::getline(f, line)) return mp;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (cols.size() >= 2 && !cols[0].empty()) {
            mp[cols[0]] = cols[1];
        }
    }
    return mp;
}

inline santa2026::Puzzle to_verifier_puzzle(const PuzzleData& p) {
    santa2026::Puzzle vp;
    vp.id = p.id;
    vp.value_limit = static_cast<int64_t>(p.vl);
    vp.registers = p.registers;
    for (uint64_t v : p.sv) vp.starting_values.push_back(static_cast<int64_t>(v));
    for (uint64_t v : p.tg) vp.targets.push_back(static_cast<int64_t>(v));
    return vp;
}

inline reg_sched::PuzzleSpec to_sched_spec(const PuzzleData& p) {
    reg_sched::PuzzleSpec sp;
    sp.starting_values = p.sv;
    sp.targets = p.tg;
    sp.value_limit = p.vl;
    sp.num_registers = p.registers;
    return sp;
}

inline std::vector<santa2026::Instruction> convert_sched_prog(const std::vector<reg_sched::Instruction>& in) {
    std::vector<santa2026::Instruction> out;
    out.reserve(in.size());
    for (const auto& ins : in) {
        out.push_back(santa2026::Instruction{
            reg_sched::op_to_char(ins.op),
            static_cast<int>(ins.i),
            static_cast<int>(ins.j),
            static_cast<int>(ins.d),
        });
    }
    return out;
}

inline std::string program_to_json(const std::vector<santa2026::Instruction>& prog) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < prog.size(); ++i) {
        if (i) oss << ",";
        oss << "[\"" << prog[i].op << "\"," << prog[i].i << "," << prog[i].j << "," << prog[i].d << "]";
    }
    oss << "]";
    return oss.str();
}

inline void write_program_csv(const std::string& path,
                              const std::vector<std::string>& ordered_ids,
                              const std::unordered_map<std::string, std::string>& progs) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("Cannot write CSV: " + path);
    f << "id,program\n";
    for (const auto& pid : ordered_ids) {
        auto it = progs.find(pid);
        if (it == progs.end()) continue;
        f << pid << ",\"";
        for (char c : it->second) {
            if (c == '"') f << "\"\"";
            else f << c;
        }
        f << "\"\n";
    }
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline bool eval_op_u64(char op, uint64_t a, uint64_t b, uint64_t vl, uint64_t& out) noexcept {
    if (a == 0 || b == 0) return false;
    switch (op) {
        case '+': {
            u128 s = static_cast<u128>(a) + static_cast<u128>(b);
            if (s == 0 || s > vl) return false;
            out = static_cast<uint64_t>(s);
            return true;
        }
        case '-': {
            if (a <= b) return false;
            out = a - b;
            return out <= vl;
        }
        case '*': {
            u128 p = static_cast<u128>(a) * static_cast<u128>(b);
            if (p == 0 || p > vl) return false;
            out = static_cast<uint64_t>(p);
            return true;
        }
        case '/': {
            if (a % b != 0) return false;
            out = a / b;
            return out >= 1 && out <= vl;
        }
    }
    return false;
}

// Convert a valid value sequence (starting from p.sv, each value in seq derivable in 1 op from previous)
// into a verified register program using reg_sched (and verifying with santa2026::verify_program).
inline bool schedule_and_verify_value_seq(
    const PuzzleData& p,
    const std::vector<uint64_t>& seq_non_start,
    std::vector<santa2026::Instruction>& prog_out,
    int& peak_out,
    int& remat_out,
    int max_remat = 0,
    bool thorough = false) {
    // Fast direct check if |sv| + |seq_non_start| <= registers: assign 1 reg per value directly!
    // Otherwise use reg_sched::schedule_value_set.
    std::vector<uint64_t> all_vals = p.sv;
    all_vals.insert(all_vals.end(), seq_non_start.begin(), seq_non_start.end());

    // Try reg_sched first (also prunes any dead non-target ops and minimizes peak!)
    reg_sched::ScheduleOptions opts;
    opts.mode = thorough ? reg_sched::Mode::Thorough : reg_sched::Mode::Fast;
    opts.target_registers = p.registers;
    opts.allow_cross_recipes = true;
    opts.prune_dead_nodes = true;
    opts.max_recomputations = max_remat;
    opts.verify = true;

    auto sp = to_sched_spec(p);
    auto sr = reg_sched::schedule_value_set(sp, all_vals, opts);
    if (sr.feasible && sr.verified) {
        auto vprog = convert_sched_prog(sr.program);
        auto vp = to_verifier_puzzle(p);
        auto vr = santa2026::verify_program(vp, vprog, true);
        if (vr.valid) {
            prog_out = std::move(vprog);
            peak_out = vr.peak_live_regs;
            remat_out = sr.num_recomputations;
            return true;
        }
    }
    return false;
}

inline std::vector<std::string> split_comma(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(tok);
    }
    return out;
}

inline std::string trace_program(const PuzzleData& p, const std::vector<santa2026::Instruction>& prog) {
    std::ostringstream oss;
    std::vector<uint64_t> regs(p.registers, 0);
    for (size_t i = 0; i < p.sv.size(); ++i) regs[i] = p.sv[i];
    std::unordered_set<uint64_t> tset(p.tg.begin(), p.tg.end());
    for (size_t step = 0; step < prog.size(); ++step) {
        const auto& ins = prog[step];
        uint64_t a = regs[ins.i], b = regs[ins.j], v = 0;
        eval_op_u64(ins.op, a, b, p.vl, v);
        regs[ins.d] = v;
        oss << "  " << (step + 1) << ". r" << ins.d << " = r" << ins.i << "(" << a << ") "
            << ins.op << " r" << ins.j << "(" << b << ") = " << v
            << (tset.count(v) ? " [TARGET]" : "") << "\n";
    }
    return oss.str();
}

}  // namespace lab_rad
