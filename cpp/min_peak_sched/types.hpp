#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mps {

__extension__ using u128 = unsigned __int128;

constexpr int kMaxInstructions = 4096;
constexpr size_t kMaxProgramBytes = 131072;

enum class Op : uint8_t { Add = 0, Sub = 1, Mul = 2, Div = 3 };

inline char op_to_char(Op op) {
    switch (op) {
        case Op::Add: return '+';
        case Op::Sub: return '-';
        case Op::Mul: return '*';
        case Op::Div: return '/';
    }
    return '?';
}

inline bool char_to_op(char c, Op& out) {
    switch (c) {
        case '+': out = Op::Add; return true;
        case '-': out = Op::Sub; return true;
        case '*': out = Op::Mul; return true;
        case '/': out = Op::Div; return true;
        default: return false;
    }
}

inline bool eval_op(Op op, uint64_t a, uint64_t b, uint64_t value_limit, uint64_t& out) {
    if (a == 0 || b == 0) return false;
    switch (op) {
        case Op::Add: {
            u128 v = static_cast<u128>(a) + static_cast<u128>(b);
            if (v < 1 || v > static_cast<u128>(value_limit)) return false;
            out = static_cast<uint64_t>(v);
            return true;
        }
        case Op::Sub: {
            if (a <= b) return false;
            uint64_t v = a - b;
            if (v < 1 || v > value_limit) return false;
            out = v;
            return true;
        }
        case Op::Mul: {
            u128 v = static_cast<u128>(a) * static_cast<u128>(b);
            if (v < 1 || v > static_cast<u128>(value_limit)) return false;
            out = static_cast<uint64_t>(v);
            return true;
        }
        case Op::Div: {
            if (b == 0 || (a % b) != 0) return false;
            uint64_t v = a / b;
            if (v < 1 || v > value_limit) return false;
            out = v;
            return true;
        }
    }
    return false;
}

struct Instr {
    Op op = Op::Add;
    int i = 0;
    int j = 0;
    int d = 0;
};

using Program = std::vector<Instr>;

struct Puzzle {
    std::string id;
    std::vector<uint64_t> starting_values;
    std::vector<uint64_t> targets;
    uint64_t value_limit = 1000000000000000000ULL;
    int registers = 48;
};

struct Rng {
    uint64_t s[4]{};

    explicit Rng(uint64_t seed = 0x9e3779b97f4a7c15ULL) { reseed(seed); }

    static uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    void reseed(uint64_t seed) {
        uint64_t x = seed ^ 0x243f6a8885a308d3ULL;
        for (int k = 0; k < 4; ++k) s[k] = splitmix64(x);
    }

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next_u64() {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    inline int next_int(int bound) {
        return static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
    }

    inline double next_f64() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

inline std::string serialize_program(const Program& prog) {
    std::string out;
    out.reserve(prog.size() * 18 + 2);
    out.push_back('[');
    for (size_t idx = 0; idx < prog.size(); ++idx) {
        if (idx > 0) out.push_back(',');
        const auto& ins = prog[idx];
        out.push_back('[');
        out.push_back('"');
        out.push_back(op_to_char(ins.op));
        out.push_back('"');
        out.push_back(',');
        out += std::to_string(ins.i);
        out.push_back(',');
        out += std::to_string(ins.j);
        out.push_back(',');
        out += std::to_string(ins.d);
        out.push_back(']');
    }
    out.push_back(']');
    return out;
}

inline Program parse_program_json(const std::string& s) {
    Program prog;
    size_t pos = 0;
    const size_t n = s.size();
    auto skip_ws = [&]() {
        while (pos < n && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
    };
    auto parse_int = [&]() -> int {
        skip_ws();
        if (pos >= n || s[pos] < '0' || s[pos] > '9') {
            throw std::runtime_error("Expected integer in program JSON");
        }
        int v = 0;
        while (pos < n && s[pos] >= '0' && s[pos] <= '9') {
            v = v * 10 + (s[pos] - '0');
            ++pos;
        }
        return v;
    };
    skip_ws();
    if (pos >= n || s[pos] != '[') throw std::runtime_error("Program JSON must start with '['");
    ++pos;
    skip_ws();
    while (pos < n && s[pos] != ']') {
        if (s[pos] != '[') throw std::runtime_error("Expected '[' for instruction");
        ++pos;
        skip_ws();
        if (pos >= n || s[pos] != '"') throw std::runtime_error("Expected '\"' for op");
        ++pos;
        if (pos >= n) throw std::runtime_error("Truncated op");
        Op op = Op::Add;
        if (!char_to_op(s[pos], op)) throw std::runtime_error("Invalid op char");
        ++pos;
        if (pos >= n || s[pos] != '"') throw std::runtime_error("Expected closing '\"' for op");
        ++pos;
        skip_ws();
        if (pos >= n || s[pos] != ',') throw std::runtime_error("Expected ',' after op");
        ++pos;
        int i = parse_int();
        skip_ws();
        if (pos >= n || s[pos] != ',') throw std::runtime_error("Expected ',' after i");
        ++pos;
        int j = parse_int();
        skip_ws();
        if (pos >= n || s[pos] != ',') throw std::runtime_error("Expected ',' after j");
        ++pos;
        int d = parse_int();
        skip_ws();
        if (pos >= n || s[pos] != ']') throw std::runtime_error("Expected ']' after instruction");
        ++pos;
        prog.push_back(Instr{op, i, j, d});
        skip_ws();
        if (pos < n && s[pos] == ',') {
            ++pos;
            skip_ws();
        }
    }
    return prog;
}

inline std::vector<uint64_t> parse_u64_list(const std::string& s) {
    std::vector<uint64_t> out;
    size_t pos = 0;
    const size_t n = s.size();
    while (pos < n) {
        while (pos < n && (s[pos] < '0' || s[pos] > '9')) ++pos;
        if (pos >= n) break;
        uint64_t v = 0;
        while (pos < n && s[pos] >= '0' && s[pos] <= '9') {
            v = v * 10ULL + static_cast<uint64_t>(s[pos] - '0');
            ++pos;
        }
        out.push_back(v);
    }
    return out;
}

inline std::vector<std::string> parse_csv_line(const std::string& line) {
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
            } else if (c != '\r') {
                cur.push_back(c);
            }
        }
    }
    fields.push_back(std::move(cur));
    return fields;
}

inline std::unordered_map<std::string, Puzzle> load_puzzles_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open puzzles CSV: " + path);
    std::string header_line;
    if (!std::getline(f, header_line)) throw std::runtime_error("Empty puzzles CSV: " + path);
    auto hdr = parse_csv_line(header_line);
    std::unordered_map<std::string, int> col;
    for (int i = 0; i < static_cast<int>(hdr.size()); ++i) col[hdr[i]] = i;

    const int c_id = col.at("id");
    const int c_sv = col.at("starting_values");
    const int c_tg = col.at("targets");
    const int c_vl = col.at("value_limit");
    const int c_rg = col.at("registers");

    std::unordered_map<std::string, Puzzle> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        auto fields = parse_csv_line(line);
        if (static_cast<int>(fields.size()) <= std::max({c_id, c_sv, c_tg, c_vl, c_rg})) continue;
        Puzzle p;
        p.id = fields[c_id];
        p.starting_values = parse_u64_list(fields[c_sv]);
        p.targets = parse_u64_list(fields[c_tg]);
        p.value_limit = std::stoull(fields[c_vl]);
        p.registers = std::stoi(fields[c_rg]);
        out.emplace(p.id, std::move(p));
    }
    return out;
}

inline std::unordered_map<std::string, Program> load_programs_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open programs CSV: " + path);
    std::string header_line;
    if (!std::getline(f, header_line)) throw std::runtime_error("Empty programs CSV: " + path);
    auto hdr = parse_csv_line(header_line);
    if (hdr.size() < 2 || hdr[0] != "id" || hdr[1] != "program") {
        throw std::runtime_error("Invalid programs CSV header in: " + path);
    }
    std::unordered_map<std::string, Program> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        auto fields = parse_csv_line(line);
        if (fields.size() < 2) continue;
        out.emplace(fields[0], parse_program_json(fields[1]));
    }
    return out;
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

struct VerifyReport {
    bool valid = false;
    std::string error;
    int length = 0;
    size_t byte_length = 0;
    int peak_live_regs = 0;
    int steps_at_peak = 0;
    int64_t sum_live = 0;
    int targets_covered = 0;
    int targets_total = 0;
    int dead_non_target_ops = 0;
};

// Independent strict replay + exact backward liveness verifier matching src/verifier.py 1-for-1.
inline VerifyReport verify_program_exact(const Puzzle& puzzle, const Program& prog) {
    VerifyReport rep;
    const int n_ops = static_cast<int>(prog.size());
    rep.length = n_ops;
    std::unordered_set<uint64_t> target_set(puzzle.targets.begin(), puzzle.targets.end());
    rep.targets_total = static_cast<int>(target_set.size());

    if (puzzle.registers <= 0 || static_cast<int>(puzzle.starting_values.size()) > puzzle.registers) {
        rep.error = "Invalid puzzle register spec";
        return rep;
    }
    if (n_ops > kMaxInstructions) {
        rep.error = "Program exceeds 4096 instructions";
        return rep;
    }
    std::string serialized = serialize_program(prog);
    rep.byte_length = serialized.size();
    if (rep.byte_length > kMaxProgramBytes) {
        rep.error = "Program exceeds 131072 bytes";
        return rep;
    }

    std::vector<uint64_t> regs(static_cast<size_t>(puzzle.registers), 0);
    std::vector<uint8_t> defined(static_cast<size_t>(puzzle.registers), 0);
    std::unordered_set<uint64_t> covered;

    for (size_t k = 0; k < puzzle.starting_values.size(); ++k) {
        uint64_t v = puzzle.starting_values[k];
        if (v < 1 || v > puzzle.value_limit) {
            rep.error = "Invalid starting value";
            return rep;
        }
        regs[k] = v;
        defined[k] = 1;
        if (target_set.count(v)) covered.insert(v);
    }

    std::vector<uint8_t> newly_covered(static_cast<size_t>(n_ops), 0);
    for (int t = 0; t < n_ops; ++t) {
        const auto& ins = prog[static_cast<size_t>(t)];
        if (ins.i < 0 || ins.i >= puzzle.registers ||
            ins.j < 0 || ins.j >= puzzle.registers ||
            ins.d < 0 || ins.d >= puzzle.registers) {
            rep.error = "Register index out of bounds at step " + std::to_string(t);
            return rep;
        }
        if (!defined[static_cast<size_t>(ins.i)] || !defined[static_cast<size_t>(ins.j)]) {
            rep.error = "Read undefined register at step " + std::to_string(t);
            return rep;
        }
        uint64_t val = 0;
        if (!eval_op(ins.op, regs[static_cast<size_t>(ins.i)], regs[static_cast<size_t>(ins.j)],
                     puzzle.value_limit, val)) {
            rep.error = "Invalid arithmetic operation at step " + std::to_string(t);
            return rep;
        }
        regs[static_cast<size_t>(ins.d)] = val;
        defined[static_cast<size_t>(ins.d)] = 1;
        if (target_set.count(val) && !covered.count(val)) {
            covered.insert(val);
            newly_covered[static_cast<size_t>(t)] = 1;
        }
    }

    rep.targets_covered = static_cast<int>(covered.size());
    if (rep.targets_covered != rep.targets_total) {
        rep.error = "Missing targets: covered " + std::to_string(rep.targets_covered) +
                    " / " + std::to_string(rep.targets_total);
        return rep;
    }

    // Exact backward liveness analysis matching src/verifier.py::_compute_liveness_diagnostics
    if (n_ops > 0) {
        std::vector<uint8_t> live(static_cast<size_t>(puzzle.registers), 0);
        int live_cnt = 0;
        std::vector<int> step_lv(static_cast<size_t>(n_ops), 0);
        int peak = 0;
        int64_t sum_lv = 0;
        int dead = 0;

        for (int t = n_ops - 1; t >= 0; --t) {
            const auto& ins = prog[static_cast<size_t>(t)];
            const bool d_read_later = (live[static_cast<size_t>(ins.d)] != 0);
            if (!d_read_later && !newly_covered[static_cast<size_t>(t)]) {
                ++dead;
            }
            const int write_width = d_read_later ? live_cnt : (live_cnt + 1);
            if (d_read_later) {
                live[static_cast<size_t>(ins.d)] = 0;
                --live_cnt;
            }
            if (!live[static_cast<size_t>(ins.i)]) {
                live[static_cast<size_t>(ins.i)] = 1;
                ++live_cnt;
            }
            if (!live[static_cast<size_t>(ins.j)]) {
                live[static_cast<size_t>(ins.j)] = 1;
                ++live_cnt;
            }
            const int sl = std::max(write_width, live_cnt);
            step_lv[static_cast<size_t>(t)] = sl;
            if (sl > peak) peak = sl;
            sum_lv += sl;
        }
        int at_peak = 0;
        for (int sl : step_lv) {
            if (sl == peak) ++at_peak;
        }
        rep.peak_live_regs = peak;
        rep.steps_at_peak = at_peak;
        rep.sum_live = sum_lv;
        rep.dead_non_target_ops = dead;
    }

    rep.valid = true;
    return rep;
}

}  // namespace mps
