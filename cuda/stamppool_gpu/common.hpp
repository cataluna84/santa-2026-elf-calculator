#pragma once

// Clean-room shared arithmetic, exact __int128 verifier, SSA DAG with DCE +
// backward-liveness register allocator, and CSV/JSON I/O for cuda/stamppool_gpu.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stamppool {

inline constexpr int kMaxInstructions = 4096;
inline constexpr std::size_t kMaxProgramBytes = 131072;
inline constexpr int kMaxRegisters = 64;
inline constexpr int kDefaultRegisters = 48;

enum Op : uint8_t {
    OP_ADD = 0,
    OP_SUB = 1,
    OP_MUL = 2,
    OP_DIV = 3
};

#ifdef __CUDACC__
__host__ __device__
#endif
inline char op_to_char(uint8_t op) {
    switch (op) {
        case OP_ADD: return '+';
        case OP_SUB: return '-';
        case OP_MUL: return '*';
        case OP_DIV: return '/';
        default: return '?';
    }
}

inline int char_to_op(char c) {
    switch (c) {
        case '+': return OP_ADD;
        case '-': return OP_SUB;
        case '*': return OP_MUL;
        case '/': return OP_DIV;
        default: return -1;
    }
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline int bit_len64(uint64_t x) {
    if (x == 0ULL) return 0;
#ifdef __CUDA_ARCH__
    return 64 - __clzll(x);
#else
    return 64 - __builtin_clzll(x);
#endif
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool safe_add(uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) {
    if (a == 0ULL || b == 0ULL) return false;
    if (a > limit || b > limit - a) return false;
    out = a + b;
    return out >= 1ULL && out <= limit;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool safe_sub(uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) {
    if (a <= b) return false;
    uint64_t d = a - b;
    if (d < 1ULL || d > limit) return false;
    out = d;
    return true;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool safe_mul(uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) {
    if (a == 0ULL || b == 0ULL) return false;
#ifdef __CUDA_ARCH__
    if (__umul64hi(a, b) != 0ULL) return false;
    uint64_t p = a * b;
#else
    __extension__ unsigned __int128 prod =
        static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    if (prod > static_cast<unsigned __int128>(limit)) return false;
    uint64_t p = static_cast<uint64_t>(prod);
#endif
    if (p < 1ULL || p > limit) return false;
    out = p;
    return true;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool safe_div(uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) {
    if (b == 0ULL || a == 0ULL) return false;
    if ((a % b) != 0ULL) return false;
    uint64_t q = a / b;
    if (q < 1ULL || q > limit) return false;
    out = q;
    return true;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool safe_apply(uint8_t op, uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) {
    switch (op) {
        case OP_ADD: return safe_add(a, b, limit, out);
        case OP_SUB: return safe_sub(a, b, limit, out);
        case OP_MUL: return safe_mul(a, b, limit, out);
        case OP_DIV: return safe_div(a, b, limit, out);
        default: return false;
    }
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Instruction {
    uint8_t op = OP_ADD;
    int i = 0;
    int j = 0;
    int d = 0;
};

struct Puzzle {
    std::string id;
    std::vector<uint64_t> starting_values;
    std::vector<uint64_t> targets;
    uint64_t value_limit = 0ULL;
    int registers = kDefaultRegisters;
};

struct VerifyResult {
    bool valid = false;
    int length = 0;
    std::size_t byte_length = 0;
    int error_step = -1;
    std::string error;
    int targets_total = 0;
    int targets_covered = 0;
    int peak_live_regs = 0;
    int distinct_regs_used = 0;
    int max_reg_index = -1;
    int dead_non_target_ops = 0;
    uint64_t max_value_seen = 0ULL;
};

inline std::string serialize_program(const std::vector<Instruction>& prog) {
    std::ostringstream oss;
    oss << '[';
    for (std::size_t idx = 0; idx < prog.size(); ++idx) {
        if (idx > 0) oss << ',';
        oss << "[\"" << op_to_char(prog[idx].op) << "\","
            << prog[idx].i << ',' << prog[idx].j << ',' << prog[idx].d << ']';
    }
    oss << ']';
    return oss.str();
}

// Exact replay verifier matching src/verifier.py (including exact backward liveness).
inline VerifyResult verify_program(const Puzzle& puz, const std::vector<Instruction>& prog) {
    VerifyResult res{};
    res.length = static_cast<int>(prog.size());
    std::string ser = serialize_program(prog);
    res.byte_length = ser.size();

    std::unordered_set<uint64_t> target_set(puz.targets.begin(), puz.targets.end());
    res.targets_total = static_cast<int>(target_set.size());

    if (res.length > kMaxInstructions) {
        res.error = "Exceeds max instructions";
        return res;
    }
    if (res.byte_length > kMaxProgramBytes) {
        res.error = "Exceeds max program bytes";
        return res;
    }
    if (puz.registers <= 0 || puz.registers > kMaxRegisters) {
        res.error = "Unsupported register count";
        return res;
    }

    std::vector<uint64_t> regs(static_cast<std::size_t>(puz.registers), 0ULL);
    std::vector<uint8_t> defined(static_cast<std::size_t>(puz.registers), 0U);
    std::unordered_set<uint64_t> covered;

    for (std::size_t k = 0; k < puz.starting_values.size(); ++k) {
        if (static_cast<int>(k) >= puz.registers) {
            res.error = "Too many starting values for registers";
            return res;
        }
        regs[k] = puz.starting_values[k];
        defined[k] = 1U;
        if (regs[k] > res.max_value_seen) res.max_value_seen = regs[k];
        if (target_set.count(regs[k])) covered.insert(regs[k]);
    }

    std::vector<uint8_t> newly_covered(prog.size(), 0U);
    for (std::size_t t = 0; t < prog.size(); ++t) {
        const Instruction& ins = prog[t];
        if (ins.op > OP_DIV) {
            res.error_step = static_cast<int>(t);
            res.error = "Invalid op";
            return res;
        }
        if (ins.i < 0 || ins.i >= puz.registers ||
            ins.j < 0 || ins.j >= puz.registers ||
            ins.d < 0 || ins.d >= puz.registers) {
            res.error_step = static_cast<int>(t);
            res.error = "Register index out of bounds";
            return res;
        }
        if (!defined[static_cast<std::size_t>(ins.i)] ||
            !defined[static_cast<std::size_t>(ins.j)]) {
            res.error_step = static_cast<int>(t);
            res.error = "Reading undefined register";
            return res;
        }
        uint64_t a = regs[static_cast<std::size_t>(ins.i)];
        uint64_t b = regs[static_cast<std::size_t>(ins.j)];
        uint64_t val = 0ULL;
        if (!safe_apply(ins.op, a, b, puz.value_limit, val)) {
            res.error_step = static_cast<int>(t);
            res.error = "Arithmetic violation (overflow/non-positive/non-exact-div/limit)";
            return res;
        }
        regs[static_cast<std::size_t>(ins.d)] = val;
        defined[static_cast<std::size_t>(ins.d)] = 1U;
        if (val > res.max_value_seen) res.max_value_seen = val;
        if (target_set.count(val) && !covered.count(val)) {
            covered.insert(val);
            newly_covered[t] = 1U;
        }
    }

    res.targets_covered = static_cast<int>(covered.size());

    // Exact backward liveness matching src/verifier.py:_compute_liveness_diagnostics
    uint64_t live_after = 0ULL;
    uint64_t touched = 0ULL;
    int peak_live = 0;
    int max_reg_idx = prog.empty() ? (static_cast<int>(puz.starting_values.size()) - 1) : -1;
    int dead_non_target = 0;

    for (int t = static_cast<int>(prog.size()) - 1; t >= 0; --t) {
        const Instruction& ins = prog[static_cast<std::size_t>(t)];
        touched |= (1ULL << ins.i) | (1ULL << ins.j) | (1ULL << ins.d);
        if (ins.i > max_reg_idx) max_reg_idx = ins.i;
        if (ins.j > max_reg_idx) max_reg_idx = ins.j;
        if (ins.d > max_reg_idx) max_reg_idx = ins.d;

        const bool d_live = ((live_after >> ins.d) & 1ULL) != 0ULL;
        if (!d_live && !newly_covered[static_cast<std::size_t>(t)]) {
            ++dead_non_target;
        }
        uint64_t after_with_d = live_after | (1ULL << ins.d);
        uint64_t live_before = (live_after & ~(1ULL << ins.d)) | (1ULL << ins.i) | (1ULL << ins.j);
        int cnt_after = __builtin_popcountll(after_with_d);
        int cnt_before = __builtin_popcountll(live_before);
        if (cnt_after > peak_live) peak_live = cnt_after;
        if (cnt_before > peak_live) peak_live = cnt_before;
        live_after = live_before;
    }

    res.peak_live_regs = peak_live;
    res.distinct_regs_used = __builtin_popcountll(touched);
    res.max_reg_index = max_reg_idx;
    res.dead_non_target_ops = dead_non_target;

    if (res.targets_covered < res.targets_total) {
        res.error = "Uncovered targets";
        return res;
    }
    res.valid = true;
    return res;
}

// ============================================================================
// SSA DAG + Exact Dead-Code Elimination + Backward-Liveness Register Allocator
// ============================================================================

struct SSANode {
    uint64_t val = 0ULL;
    int32_t a = -1;       // -1 for starting_values
    int32_t b = -1;
    uint8_t op = OP_ADD;
    uint8_t is_start = 0U;
};

struct SSADag {
    std::vector<SSANode> nodes;
    int n_starts = 0;

    void init_from_puzzle(const Puzzle& puz) {
        nodes.clear();
        n_starts = static_cast<int>(puz.starting_values.size());
        nodes.reserve(512);
        for (uint64_t v : puz.starting_values) {
            SSANode nd{};
            nd.val = v;
            nd.a = -1;
            nd.b = -1;
            nd.op = OP_ADD;
            nd.is_start = 1U;
            nodes.push_back(nd);
        }
    }

    int32_t add_op(uint8_t op, int32_t a, int32_t b, uint64_t value_limit) {
        if (a < 0 || a >= static_cast<int32_t>(nodes.size()) ||
            b < 0 || b >= static_cast<int32_t>(nodes.size())) {
            return -1;
        }
        uint64_t out = 0ULL;
        if (!safe_apply(op, nodes[static_cast<std::size_t>(a)].val,
                        nodes[static_cast<std::size_t>(b)].val, value_limit, out)) {
            return -1;
        }
        SSANode nd{};
        nd.val = out;
        nd.a = a;
        nd.b = b;
        nd.op = op;
        nd.is_start = 0U;
        nodes.push_back(nd);
        return static_cast<int32_t>(nodes.size()) - 1;
    }
};

struct AllocResult {
    bool ok = false;
    int peak_live_regs = 0;
    int pruned_ops = 0;
    std::vector<Instruction> program;
};

// Prunes dead non-target SSA nodes, then performs exact linear-scan register
// allocation honoring read-before-write self-overwrite on dying operands.
inline AllocResult dce_and_allocate_regs(const Puzzle& puz, const SSADag& dag) {
    AllocResult res{};
    const int N = static_cast<int>(dag.nodes.size());
    if (N < dag.n_starts) return res;

    std::unordered_set<uint64_t> target_set(puz.targets.begin(), puz.targets.end());
    std::unordered_set<uint64_t> covered;

    std::vector<uint8_t> needed(static_cast<std::size_t>(N), 0U);
    for (int k = 0; k < dag.n_starts; ++k) {
        needed[static_cast<std::size_t>(k)] = 1U;
        if (target_set.count(dag.nodes[static_cast<std::size_t>(k)].val)) {
            covered.insert(dag.nodes[static_cast<std::size_t>(k)].val);
        }
    }

    // Mark first occurrence of each uncovered target
    for (int id = dag.n_starts; id < N; ++id) {
        uint64_t v = dag.nodes[static_cast<std::size_t>(id)].val;
        if (target_set.count(v) && !covered.count(v)) {
            covered.insert(v);
            needed[static_cast<std::size_t>(id)] = 1U;
        }
    }
    if (covered.size() < target_set.size()) {
        return res;
    }

    // Propagate dependencies backward
    for (int id = N - 1; id >= dag.n_starts; --id) {
        if (!needed[static_cast<std::size_t>(id)]) continue;
        const SSANode& nd = dag.nodes[static_cast<std::size_t>(id)];
        if (nd.a >= 0) needed[static_cast<std::size_t>(nd.a)] = 1U;
        if (nd.b >= 0) needed[static_cast<std::size_t>(nd.b)] = 1U;
    }

    // Compact needed nodes
    std::vector<int> old_to_new(static_cast<std::size_t>(N), -1);
    std::vector<SSANode> compact;
    compact.reserve(static_cast<std::size_t>(N));
    for (int id = 0; id < N; ++id) {
        if (!needed[static_cast<std::size_t>(id)]) continue;
        old_to_new[static_cast<std::size_t>(id)] = static_cast<int>(compact.size());
        SSANode nd = dag.nodes[static_cast<std::size_t>(id)];
        if (!nd.is_start) {
            nd.a = old_to_new[static_cast<std::size_t>(nd.a)];
            nd.b = old_to_new[static_cast<std::size_t>(nd.b)];
        }
        compact.push_back(nd);
    }

    const int M = static_cast<int>(compact.size());
    const int n_ops = M - dag.n_starts;
    res.pruned_ops = (N - dag.n_starts) - n_ops;

    // Compute exact last_use step t in [0..n_ops-1] for every node in compact
    std::vector<int> last_use(static_cast<std::size_t>(M), -1);
    for (int t = 0; t < n_ops; ++t) {
        const SSANode& nd = compact[static_cast<std::size_t>(dag.n_starts + t)];
        if (nd.a >= 0) last_use[static_cast<std::size_t>(nd.a)] = t;
        if (nd.b >= 0) last_use[static_cast<std::size_t>(nd.b)] = t;
    }

    // Allocate registers with read-before-write reuse of dying inputs
    const int max_regs = puz.registers;
    const uint64_t all_regs_mask = (max_regs >= 64) ? ~0ULL : ((1ULL << max_regs) - 1ULL);
    uint64_t used_mask = 0ULL;
    std::vector<int> reg_of(static_cast<std::size_t>(M), -1);

    for (int k = 0; k < dag.n_starts; ++k) {
        reg_of[static_cast<std::size_t>(k)] = k;
        if (last_use[static_cast<std::size_t>(k)] >= 0) {
            used_mask |= (1ULL << k);
        }
    }

    res.program.clear();
    res.program.reserve(static_cast<std::size_t>(n_ops));

    for (int t = 0; t < n_ops; ++t) {
        const int node_id = dag.n_starts + t;
        const SSANode& nd = compact[static_cast<std::size_t>(node_id)];
        int ri = reg_of[static_cast<std::size_t>(nd.a)];
        int rj = reg_of[static_cast<std::size_t>(nd.b)];
        if (ri < 0 || rj < 0) return res;

        // Free any operand whose last use is this step (read happens before write)
        if (last_use[static_cast<std::size_t>(nd.a)] == t) {
            used_mask &= ~(1ULL << ri);
        }
        if (last_use[static_cast<std::size_t>(nd.b)] == t) {
            used_mask &= ~(1ULL << rj);
        }

        uint64_t avail = all_regs_mask & ~used_mask;
        if (avail == 0ULL) {
            // Exceeded register capacity
            return res;
        }
        int rd = __builtin_ctzll(avail);
        reg_of[static_cast<std::size_t>(node_id)] = rd;
        if (last_use[static_cast<std::size_t>(node_id)] > t) {
            used_mask |= (1ULL << rd);
        }

        Instruction ins{};
        ins.op = nd.op;
        ins.i = ri;
        ins.j = rj;
        ins.d = rd;
        res.program.push_back(ins);
    }

    VerifyResult vr = verify_program(puz, res.program);
    res.ok = vr.valid;
    res.peak_live_regs = vr.peak_live_regs;
    return res;
}

// ============================================================================
// CSV Puzzle Loader & Writer
// ============================================================================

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

inline std::vector<uint64_t> parse_uint64_json_array(const std::string& s) {
    std::vector<uint64_t> out;
    std::size_t i = 0;
    while (i < s.size()) {
        if (std::isdigit(static_cast<unsigned char>(s[i]))) {
            uint64_t v = 0ULL;
            while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
                v = v * 10ULL + static_cast<uint64_t>(s[i] - '0');
                ++i;
            }
            out.push_back(v);
        } else {
            ++i;
        }
    }
    return out;
}

inline std::unordered_map<std::string, Puzzle> load_puzzles_csv(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open puzzles CSV: " + path);
    }
    std::string header_line;
    if (!std::getline(ifs, header_line)) {
        throw std::runtime_error("Empty puzzles CSV: " + path);
    }
    auto headers = parse_csv_line(header_line);
    int col_id = -1, col_sv = -1, col_tg = -1, col_vl = -1, col_rg = -1;
    for (int i = 0; i < static_cast<int>(headers.size()); ++i) {
        if (headers[static_cast<std::size_t>(i)] == "id") col_id = i;
        else if (headers[static_cast<std::size_t>(i)] == "starting_values") col_sv = i;
        else if (headers[static_cast<std::size_t>(i)] == "targets") col_tg = i;
        else if (headers[static_cast<std::size_t>(i)] == "value_limit") col_vl = i;
        else if (headers[static_cast<std::size_t>(i)] == "registers") col_rg = i;
    }
    if (col_id < 0 || col_sv < 0 || col_tg < 0 || col_vl < 0 || col_rg < 0) {
        throw std::runtime_error("Missing required columns in puzzles CSV: " + path);
    }

    std::unordered_map<std::string, Puzzle> puzzles;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_line(line);
        int max_col = std::max({col_id, col_sv, col_tg, col_vl, col_rg});
        if (static_cast<int>(cols.size()) <= max_col) continue;
        Puzzle p{};
        p.id = cols[static_cast<std::size_t>(col_id)];
        p.starting_values = parse_uint64_json_array(cols[static_cast<std::size_t>(col_sv)]);
        p.targets = parse_uint64_json_array(cols[static_cast<std::size_t>(col_tg)]);
        p.value_limit = std::stoull(cols[static_cast<std::size_t>(col_vl)]);
        p.registers = std::stoi(cols[static_cast<std::size_t>(col_rg)]);
        puzzles[p.id] = std::move(p);
    }
    return puzzles;
}

inline void write_solutions_csv(
    const std::string& path,
    const std::vector<std::pair<std::string, std::vector<Instruction>>>& rows) {
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        throw std::runtime_error("Cannot open output CSV: " + path);
    }
    ofs << "id,program\n";
    for (const auto& kv : rows) {
        std::string prog_json = serialize_program(kv.second);
        ofs << kv.first << ",\"";
        for (char c : prog_json) {
            if (c == '"') ofs << "\"\"";
            else ofs << c;
        }
        ofs << "\"\n";
    }
}

}  // namespace stamppool
