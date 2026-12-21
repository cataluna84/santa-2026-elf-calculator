#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace jbs {

__extension__ using u128 = unsigned __int128;

constexpr uint8_t OP_ADD = 0;
constexpr uint8_t OP_SUB = 1;
constexpr uint8_t OP_MUL = 2;
constexpr uint8_t OP_DIV = 3;

inline char op_to_char(uint8_t op) noexcept {
    switch (op) {
        case OP_ADD: return '+';
        case OP_SUB: return '-';
        case OP_MUL: return '*';
        case OP_DIV: return '/';
        default: return '?';
    }
}

struct Instr {
    uint8_t op = 0;
    uint8_t i = 0;
    uint8_t j = 0;
    uint8_t d = 0;
};

struct Puzzle {
    std::string id;
    std::vector<uint64_t> starting_values;
    std::vector<uint64_t> targets; // unique targets in original order
    uint64_t value_limit = 0;
    int registers = 48;
};

struct VerifyReport {
    bool valid = false;
    std::string error;
    int error_step = -1;
    int length = 0;
    int targets_total = 0;
    int targets_covered = 0;
    int peak_live_regs = 0;
    int dead_non_target_ops = 0;
};

struct DagMetrics {
    int ops = 0;
    int max_depth = 0;
    double avg_depth = 0.0;
    int shared_computed_nodes = 0;
    double shared_computed_pct = 0.0;
    int shared_all_nodes = 0;
    double shared_all_pct = 0.0;
    double bits_per_op = 0.0;
    double ops_per_target = 0.0;
};

inline int bit_length_u64(uint64_t x) noexcept {
    return x == 0 ? 0 : (64 - std::countl_zero(x));
}

inline bool eval_op(uint8_t op, uint64_t a, uint64_t b, uint64_t value_limit, uint64_t& out) noexcept {
    if (a == 0 || b == 0) return false;
    switch (op) {
        case OP_ADD: {
            u128 v = static_cast<u128>(a) + static_cast<u128>(b);
            if (v < 1 || v > value_limit) return false;
            out = static_cast<uint64_t>(v);
            return true;
        }
        case OP_SUB: {
            if (a <= b) return false;
            uint64_t v = a - b;
            if (v < 1 || v > value_limit) return false;
            out = v;
            return true;
        }
        case OP_MUL: {
            u128 v = static_cast<u128>(a) * static_cast<u128>(b);
            if (v < 1 || v > value_limit) return false;
            out = static_cast<uint64_t>(v);
            return true;
        }
        case OP_DIV: {
            if (b == 0 || (a % b) != 0) return false;
            uint64_t v = a / b;
            if (v < 1 || v > value_limit) return false;
            out = v;
            return true;
        }
        default:
            return false;
    }
}

inline VerifyReport verify_program_strict(const Puzzle& pz, const std::vector<Instr>& prog) {
    VerifyReport rep;
    rep.length = static_cast<int>(prog.size());
    std::unordered_set<uint64_t> target_set(pz.targets.begin(), pz.targets.end());
    rep.targets_total = static_cast<int>(target_set.size());

    if (pz.registers <= 0 || pz.registers > 64) {
        rep.error = "unsupported register count";
        return rep;
    }
    if (static_cast<int>(pz.starting_values.size()) > pz.registers) {
        rep.error = "starting_values exceed registers";
        return rep;
    }
    if (static_cast<int>(prog.size()) > 4096) {
        rep.error = "program exceeds 4096 instructions";
        return rep;
    }

    std::array<uint64_t, 64> regs{};
    std::array<bool, 64> defined{};
    std::unordered_set<uint64_t> covered;

    for (size_t idx = 0; idx < pz.starting_values.size(); ++idx) {
        regs[idx] = pz.starting_values[idx];
        defined[idx] = true;
        if (target_set.count(regs[idx])) {
            covered.insert(regs[idx]);
        }
    }

    std::vector<uint8_t> newly_covered(prog.size(), 0);
    for (size_t step = 0; step < prog.size(); ++step) {
        const auto& ins = prog[step];
        if (ins.op > OP_DIV) {
            rep.error = "invalid op";
            rep.error_step = static_cast<int>(step);
            return rep;
        }
        if (ins.i >= pz.registers || ins.j >= pz.registers || ins.d >= pz.registers) {
            rep.error = "register index out of bounds";
            rep.error_step = static_cast<int>(step);
            return rep;
        }
        if (!defined[ins.i] || !defined[ins.j]) {
            rep.error = "undefined source register";
            rep.error_step = static_cast<int>(step);
            return rep;
        }
        uint64_t val = 0;
        if (!eval_op(ins.op, regs[ins.i], regs[ins.j], pz.value_limit, val)) {
            rep.error = "invalid arithmetic or out of bounds value";
            rep.error_step = static_cast<int>(step);
            return rep;
        }
        regs[ins.d] = val;
        defined[ins.d] = true;
        if (target_set.count(val) && !covered.count(val)) {
            covered.insert(val);
            newly_covered[step] = 1;
        }
    }

    rep.targets_covered = static_cast<int>(covered.size());
    if (rep.targets_covered != rep.targets_total) {
        rep.error = "uncovered targets remain";
        return rep;
    }

    // Exact backward liveness matching src/verifier.py
    uint64_t live_mask = 0;
    int peak_live = 0;
    int dead_non_target = 0;
    for (int t = static_cast<int>(prog.size()) - 1; t >= 0; --t) {
        const auto& ins = prog[static_cast<size_t>(t)];
        uint64_t d_bit = uint64_t{1} << ins.d;
        bool is_d_read_later = (live_mask & d_bit) != 0;
        if (!is_d_read_later && !newly_covered[static_cast<size_t>(t)]) {
            ++dead_non_target;
        }
        int cur_pop = std::popcount(live_mask);
        int write_width = is_d_read_later ? cur_pop : (cur_pop + 1);
        if (write_width > peak_live) peak_live = write_width;

        live_mask &= ~d_bit;
        live_mask |= (uint64_t{1} << ins.i);
        live_mask |= (uint64_t{1} << ins.j);
        int before_pop = std::popcount(live_mask);
        if (before_pop > peak_live) peak_live = before_pop;
    }

    rep.peak_live_regs = peak_live;
    rep.dead_non_target_ops = dead_non_target;
    rep.valid = true;
    return rep;
}

inline std::vector<Instr> eliminate_dead_code(const Puzzle& pz, const std::vector<Instr>& prog) {
    if (prog.empty()) return prog;

    std::unordered_set<uint64_t> target_set(pz.targets.begin(), pz.targets.end());
    std::unordered_set<uint64_t> covered;

    const int n_starts = static_cast<int>(pz.starting_values.size());
    std::array<uint64_t, 64> regs{};
    std::array<int, 64> reg_producer{};
    reg_producer.fill(-1);

    for (int idx = 0; idx < n_starts; ++idx) {
        regs[static_cast<size_t>(idx)] = pz.starting_values[static_cast<size_t>(idx)];
        reg_producer[static_cast<size_t>(idx)] = -1; // starting value
        if (target_set.count(regs[static_cast<size_t>(idx)])) {
            covered.insert(regs[static_cast<size_t>(idx)]);
        }
    }

    const int n_ops = static_cast<int>(prog.size());
    std::vector<int> prod_i(static_cast<size_t>(n_ops), -1);
    std::vector<int> prod_j(static_cast<size_t>(n_ops), -1);
    std::vector<uint8_t> needed(static_cast<size_t>(n_ops), 0);

    for (int t = 0; t < n_ops; ++t) {
        const auto& ins = prog[static_cast<size_t>(t)];
        prod_i[static_cast<size_t>(t)] = reg_producer[ins.i];
        prod_j[static_cast<size_t>(t)] = reg_producer[ins.j];
        uint64_t val = 0;
        if (!eval_op(ins.op, regs[ins.i], regs[ins.j], pz.value_limit, val)) {
            return prog; // should never happen on valid prog
        }
        regs[ins.d] = val;
        reg_producer[ins.d] = t;
        if (target_set.count(val) && !covered.count(val)) {
            covered.insert(val);
            needed[static_cast<size_t>(t)] = 1;
        }
    }

    for (int t = n_ops - 1; t >= 0; --t) {
        if (!needed[static_cast<size_t>(t)]) continue;
        int pi = prod_i[static_cast<size_t>(t)];
        int pj = prod_j[static_cast<size_t>(t)];
        if (pi >= 0) needed[static_cast<size_t>(pi)] = 1;
        if (pj >= 0) needed[static_cast<size_t>(pj)] = 1;
    }

    std::vector<Instr> out;
    out.reserve(prog.size());
    for (int t = 0; t < n_ops; ++t) {
        if (needed[static_cast<size_t>(t)]) {
            out.push_back(prog[static_cast<size_t>(t)]);
        }
    }
    return out;
}

inline DagMetrics compute_dag_metrics(const Puzzle& pz, const std::vector<Instr>& prog) {
    DagMetrics m;
    const int n_starts = static_cast<int>(pz.starting_values.size());
    const int n_ops = static_cast<int>(prog.size());
    m.ops = n_ops;
    const int n_targets = static_cast<int>(pz.targets.size());
    m.ops_per_target = n_targets > 0 ? static_cast<double>(n_ops) / static_cast<double>(n_targets) : 0.0;

    int total_bits = 0;
    for (uint64_t t : pz.targets) total_bits += bit_length_u64(t);
    m.bits_per_op = n_ops > 0 ? static_cast<double>(total_bits) / static_cast<double>(n_ops) : 0.0;

    if (n_ops == 0) return m;

    const int total_nodes = n_starts + n_ops;
    std::array<int, 64> reg_node{};
    reg_node.fill(-1);
    for (int i = 0; i < n_starts; ++i) {
        reg_node[static_cast<size_t>(i)] = i;
    }

    std::vector<int> depth(static_cast<size_t>(total_nodes), 0);
    std::vector<int> distinct_consumers(static_cast<size_t>(total_nodes), 0);

    for (int t = 0; t < n_ops; ++t) {
        const auto& ins = prog[static_cast<size_t>(t)];
        int ni = reg_node[ins.i];
        int nj = reg_node[ins.j];
        int cur = n_starts + t;
        int d = std::max(ni >= 0 ? depth[static_cast<size_t>(ni)] : 0,
                         nj >= 0 ? depth[static_cast<size_t>(nj)] : 0) + 1;
        depth[static_cast<size_t>(cur)] = d;
        if (d > m.max_depth) m.max_depth = d;
        if (ni >= 0) ++distinct_consumers[static_cast<size_t>(ni)];
        if (nj >= 0 && nj != ni) ++distinct_consumers[static_cast<size_t>(nj)];
        reg_node[ins.d] = cur;
    }

    long long depth_sum = 0;
    for (int nid = n_starts; nid < total_nodes; ++nid) {
        depth_sum += depth[static_cast<size_t>(nid)];
        if (distinct_consumers[static_cast<size_t>(nid)] >= 2) {
            ++m.shared_computed_nodes;
        }
    }
    for (int nid = 0; nid < total_nodes; ++nid) {
        if (distinct_consumers[static_cast<size_t>(nid)] >= 2) {
            ++m.shared_all_nodes;
        }
    }
    m.avg_depth = static_cast<double>(depth_sum) / static_cast<double>(n_ops);
    m.shared_computed_pct = 100.0 * static_cast<double>(m.shared_computed_nodes) / static_cast<double>(n_ops);
    m.shared_all_pct = 100.0 * static_cast<double>(m.shared_all_nodes) / static_cast<double>(total_nodes);
    return m;
}

inline std::string format_program_json(const std::vector<Instr>& prog) {
    std::string s;
    s.reserve(prog.size() * 14 + 4);
    s.push_back('[');
    for (size_t k = 0; k < prog.size(); ++k) {
        if (k > 0) s.push_back(',');
        s.append("[\"");
        s.push_back(op_to_char(prog[k].op));
        s.append("\",");
        s.append(std::to_string(prog[k].i));
        s.push_back(',');
        s.append(std::to_string(prog[k].j));
        s.push_back(',');
        s.append(std::to_string(prog[k].d));
        s.push_back(']');
    }
    s.push_back(']');
    return s;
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

inline std::vector<uint64_t> parse_u64_list(const std::string& s) {
    std::vector<uint64_t> out;
    uint64_t cur = 0;
    bool in_num = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') {
            cur = cur * 10ULL + static_cast<uint64_t>(c - '0');
            in_num = true;
        } else if (in_num) {
            out.push_back(cur);
            cur = 0;
            in_num = false;
        }
    }
    if (in_num) out.push_back(cur);
    return out;
}

inline std::unordered_map<std::string, Puzzle> load_puzzles_csv(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Failed to open puzzles CSV: " + path);
    }
    std::string header_line;
    if (!std::getline(ifs, header_line)) {
        throw std::runtime_error("Empty puzzles CSV: " + path);
    }
    auto hdr = parse_csv_line(header_line);
    int idx_id = -1, idx_sv = -1, idx_tg = -1, idx_vl = -1, idx_rg = -1;
    for (int i = 0; i < static_cast<int>(hdr.size()); ++i) {
        if (hdr[static_cast<size_t>(i)] == "id") idx_id = i;
        else if (hdr[static_cast<size_t>(i)] == "starting_values") idx_sv = i;
        else if (hdr[static_cast<size_t>(i)] == "targets") idx_tg = i;
        else if (hdr[static_cast<size_t>(i)] == "value_limit") idx_vl = i;
        else if (hdr[static_cast<size_t>(i)] == "registers") idx_rg = i;
    }
    if (idx_id < 0 || idx_sv < 0 || idx_tg < 0 || idx_vl < 0 || idx_rg < 0) {
        throw std::runtime_error("Missing required columns in puzzles CSV: " + path);
    }

    std::unordered_map<std::string, Puzzle> out;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto f = parse_csv_line(line);
        if (static_cast<int>(f.size()) <= std::max({idx_id, idx_sv, idx_tg, idx_vl, idx_rg})) continue;
        Puzzle pz;
        pz.id = f[static_cast<size_t>(idx_id)];
        pz.starting_values = parse_u64_list(f[static_cast<size_t>(idx_sv)]);
        auto raw_tg = parse_u64_list(f[static_cast<size_t>(idx_tg)]);
        std::unordered_set<uint64_t> seen;
        for (uint64_t t : raw_tg) {
            if (seen.insert(t).second) pz.targets.push_back(t);
        }
        pz.value_limit = std::stoull(f[static_cast<size_t>(idx_vl)]);
        pz.registers = std::stoi(f[static_cast<size_t>(idx_rg)]);
        out.emplace(pz.id, std::move(pz));
    }
    return out;
}

} // namespace jbs
