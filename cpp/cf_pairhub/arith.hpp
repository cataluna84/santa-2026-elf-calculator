#pragma once

// Clean-room 64-bit / __uint128_t arithmetic, flat hash map, CSV/JSON I/O,
// and dual verification utilities for cpp/cf_pairhub.

#include "../include/verifier.hpp"
#include "../scheduler/reg_sched.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cf_pairhub {

__extension__ using u128 = unsigned __int128;
__extension__ using i128 = __int128;

using Op = reg_sched::Op;

inline constexpr int bit_len(uint64_t x) noexcept {
    return x == 0 ? 0 : (64 - std::countl_zero(x));
}

inline uint64_t isqrt64(uint64_t x) noexcept {
    if (x < 2) return x;
    uint64_t r = uint64_t{1} << ((bit_len(x) + 1) / 2);
    while (true) {
        uint64_t nr = (r + x / r) >> 1;
        if (nr >= r) return r;
        r = nr;
    }
}

using reg_sched::eval_op;

inline constexpr bool mul_fits(uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) noexcept {
    if (a == 0 || b == 0) return false;
    u128 p = static_cast<u128>(a) * static_cast<u128>(b);
    if (p == 0 || p > limit) return false;
    out = static_cast<uint64_t>(p);
    return true;
}

inline constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Compact open-addressing flat hash map for positive uint64_t keys (0 = empty sentinel).
template <typename V>
class FlatU64Map {
public:
    FlatU64Map() = default;

    void reserve(std::size_t expected) {
        std::size_t cap = 64;
        while (cap < expected * 2) cap <<= 1;
        if (cap <= keys_.size()) return;
        rehash(cap);
    }

    void clear() {
        std::fill(keys_.begin(), keys_.end(), uint64_t{0});
        size_ = 0;
    }

    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }

    V* find(uint64_t key) noexcept {
        if (key == 0 || keys_.empty()) return nullptr;
        std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == key) return &vals_[idx];
            if (k == 0) return nullptr;
            idx = (idx + 1) & mask_;
        }
    }

    const V* find(uint64_t key) const noexcept {
        if (key == 0 || keys_.empty()) return nullptr;
        std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == key) return &vals_[idx];
            if (k == 0) return nullptr;
            idx = (idx + 1) & mask_;
        }
    }

    bool contains(uint64_t key) const noexcept { return find(key) != nullptr; }

    // Insert if absent; returns true if inserted.
    bool emplace_if_absent(uint64_t key, const V& val) {
        if (key == 0) return false;
        if (keys_.empty()) {
            rehash(1024);
        } else if ((size_ + 1) * 10 >= keys_.size() * 7) {
            rehash(keys_.size() << 1);
        }
        std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == key) return false;
            if (k == 0) {
                keys_[idx] = key;
                vals_[idx] = val;
                ++size_;
                return true;
            }
            idx = (idx + 1) & mask_;
        }
    }

    void insert_or_assign(uint64_t key, const V& val) {
        if (key == 0) return;
        if (keys_.empty()) {
            rehash(1024);
        } else if ((size_ + 1) * 10 >= keys_.size() * 7) {
            rehash(keys_.size() << 1);
        }
        std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == key) {
                vals_[idx] = val;
                return;
            }
            if (k == 0) {
                keys_[idx] = key;
                vals_[idx] = val;
                ++size_;
                return;
            }
            idx = (idx + 1) & mask_;
        }
    }

    template <typename Fn>
    void for_each(Fn&& fn) const {
        for (std::size_t i = 0; i < keys_.size(); ++i) {
            if (keys_[i] != 0) fn(keys_[i], vals_[i]);
        }
    }

private:
    void rehash(std::size_t new_cap) {
        std::vector<uint64_t> old_k = std::move(keys_);
        std::vector<V> old_v = std::move(vals_);
        keys_.assign(new_cap, uint64_t{0});
        vals_.resize(new_cap);
        mask_ = new_cap - 1;
        size_ = 0;
        for (std::size_t i = 0; i < old_k.size(); ++i) {
            if (old_k[i] != 0) {
                std::size_t idx = static_cast<std::size_t>(splitmix64(old_k[i])) & mask_;
                while (keys_[idx] != 0) idx = (idx + 1) & mask_;
                keys_[idx] = old_k[i];
                vals_[idx] = std::move(old_v[i]);
                ++size_;
            }
        }
    }

    std::vector<uint64_t> keys_;
    std::vector<V> vals_;
    std::size_t mask_ = 0;
    std::size_t size_ = 0;
};

struct RecipeStep {
    uint64_t val = 0;
    uint64_t a = 0;
    uint64_t b = 0;
    Op op = Op::Add;
};

struct PuzzleRecord {
    std::string id;
    reg_sched::PuzzleSpec spec;
    santa2026::Puzzle verifier_puzzle;
    int max_target_bits = 0;
    int sum_target_bits = 0;
};

struct DualVerifyOutcome {
    bool valid = false;
    int length = 0;
    int peak_live_regs = 0;
    int distinct_regs_used = 0;
    int dead_non_target_ops = 0;
    std::size_t byte_length = 0;
    std::string error;
};

inline std::vector<santa2026::Instruction> to_verifier_program(
    const std::vector<reg_sched::Instruction>& prog) {
    std::vector<santa2026::Instruction> out;
    out.reserve(prog.size());
    for (const auto& ins : prog) {
        out.push_back(santa2026::Instruction{
            reg_sched::op_to_char(ins.op),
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
        Op op = Op::Add;
        reg_sched::char_to_op(ins.op, op);
        out.push_back(reg_sched::Instruction{
            op,
            static_cast<uint8_t>(ins.i),
            static_cast<uint8_t>(ins.j),
            static_cast<uint8_t>(ins.d)
        });
    }
    return out;
}

inline DualVerifyOutcome strict_verify_program(
    const PuzzleRecord& pz,
    const std::vector<reg_sched::Instruction>& rs_prog) {
    DualVerifyOutcome out;
    reg_sched::VerifyResult rv = reg_sched::verify_program(
        pz.spec, rs_prog, pz.spec.num_registers, true);
    if (!rv.ok) {
        out.error = "reg_sched::verify_program failed: " + rv.error;
        return out;
    }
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
// RFC-4180 CSV & Lightweight ID / Program Parsers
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
    if (c_id < 0 || c_starts < 0 || c_targets < 0 || c_limit < 0 || c_regs < 0) {
        err = "Missing required columns in puzzles CSV: " + path;
        return false;
    }

    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_line(line);
        int req = std::max({c_id, c_starts, c_targets, c_limit, c_regs});
        if (static_cast<int>(cols.size()) <= req) continue;
        PuzzleRecord rec;
        rec.id = cols[static_cast<std::size_t>(c_id)];
        rec.spec.starting_values = parse_u64_list(cols[static_cast<std::size_t>(c_starts)]);
        rec.spec.targets = parse_u64_list(cols[static_cast<std::size_t>(c_targets)]);
        rec.spec.value_limit = std::stoull(cols[static_cast<std::size_t>(c_limit)]);
        rec.spec.num_registers = std::stoi(cols[static_cast<std::size_t>(c_regs)]);

        rec.verifier_puzzle.id = rec.id;
        rec.verifier_puzzle.value_limit = static_cast<int64_t>(rec.spec.value_limit);
        rec.verifier_puzzle.registers = rec.spec.num_registers;
        rec.verifier_puzzle.starting_values.reserve(rec.spec.starting_values.size());
        for (uint64_t v : rec.spec.starting_values) {
            rec.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        }
        rec.verifier_puzzle.targets.reserve(rec.spec.targets.size());
        for (uint64_t t : rec.spec.targets) {
            rec.verifier_puzzle.targets.push_back(static_cast<int64_t>(t));
            int bl = bit_len(t);
            if (bl > rec.max_target_bits) rec.max_target_bits = bl;
            rec.sum_target_bits += bl;
        }
        id_to_idx[rec.id] = out_records.size();
        out_records.push_back(std::move(rec));
    }
    return true;
}

inline bool load_programs_csv(
    const std::string& path,
    std::unordered_map<std::string, std::vector<reg_sched::Instruction>>& out_progs,
    std::string& err) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        err = "Failed to open programs CSV: " + path;
        return false;
    }
    std::string header_line;
    if (!std::getline(ifs, header_line)) {
        err = "Empty programs CSV: " + path;
        return false;
    }
    auto header = parse_csv_line(header_line);
    int c_id = -1, c_prog = -1;
    for (std::size_t i = 0; i < header.size(); ++i) {
        if (header[i] == "id") c_id = static_cast<int>(i);
        if (header[i] == "program") c_prog = static_cast<int>(i);
    }
    if (c_id < 0 || c_prog < 0) {
        err = "Missing id/program columns in CSV: " + path;
        return false;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_line(line);
        if (static_cast<int>(cols.size()) <= std::max(c_id, c_prog)) continue;
        std::string pid = cols[static_cast<std::size_t>(c_id)];
        std::string pjson = cols[static_cast<std::size_t>(c_prog)];
        std::vector<santa2026::Instruction> vprog;
        std::string perr;
        if (!santa2026::parse_program_json(pjson, vprog, perr)) {
            err = "Failed parsing program for " + pid + ": " + perr;
            return false;
        }
        out_progs[pid] = to_sched_program(vprog);
    }
    return true;
}

inline std::vector<std::string> load_ids_arg(const std::string& arg) {
    std::vector<std::string> ids;
    if (arg.empty()) return ids;
    if (std::filesystem::is_regular_file(arg)) {
        std::ifstream ifs(arg);
        std::string line;
        while (std::getline(ifs, line)) {
            std::size_t a = 0, b = line.size();
            while (a < b && std::isspace(static_cast<unsigned char>(line[a]))) ++a;
            while (b > a && std::isspace(static_cast<unsigned char>(line[b - 1]))) --b;
            if (b > a && line[a] != '#') {
                ids.push_back(line.substr(a, b - a));
            }
        }
        return ids;
    }
    std::string cur;
    for (char c : arg) {
        if (c == ',') {
            if (!cur.empty()) {
                ids.push_back(cur);
                cur.clear();
            }
        } else if (!std::isspace(static_cast<unsigned char>(c))) {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) ids.push_back(cur);
    return ids;
}

inline bool write_programs_csv(
    const std::string& path,
    const std::vector<std::pair<std::string, std::vector<reg_sched::Instruction>>>& rows,
    std::string& err) {
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        err = "Failed to open output CSV for write: " + path;
        return false;
    }
    ofs << "id,program\n";
    for (const auto& [pid, prog] : rows) {
        std::string pjson = santa2026::serialize_program(to_verifier_program(prog));
        ofs << csv_escape_field(pid) << "," << csv_escape_field(pjson) << "\n";
    }
    return static_cast<bool>(ofs);
}

}  // namespace cf_pairhub
