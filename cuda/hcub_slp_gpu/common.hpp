#pragma once

// Clean-room C++17 / CUDA shared arithmetic, exact verifier, liveness diagnostics,
// and CSV/JSON I/O for cuda/hcub_slp_gpu (Santa 2026 - The Elf Calculator).

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace hcub_slp {

static constexpr int kMaxInstructions = 4096;
static constexpr size_t kMaxProgramBytes = 131072;
static constexpr int kDefaultRegisters = 48;

enum Op : uint8_t {
    OP_ADD = 0,
    OP_SUB = 1,
    OP_MUL = 2,
    OP_DIV = 3
};

#ifdef __CUDACC__
__host__ __device__
#endif
inline char op_to_char(Op op) {
    switch (op) {
        case OP_ADD: return '+';
        case OP_SUB: return '-';
        case OP_MUL: return '*';
        case OP_DIV: return '/';
    }
    return '+';
}

inline bool char_to_op(char c, Op& out) {
    switch (c) {
        case '+': out = OP_ADD; return true;
        case '-': out = OP_SUB; return true;
        case '*': out = OP_MUL; return true;
        case '/': out = OP_DIV; return true;
        default: return false;
    }
}

struct Instruction {
    Op op = OP_ADD;
    int i = 0;
    int j = 0;
    int d = 0;
};

struct Puzzle {
    std::string id;
    std::vector<uint64_t> starting_values;
    std::vector<uint64_t> targets;
    uint64_t value_limit = 1000000000000000000ULL;
    int registers = kDefaultRegisters;
};

// 2-adic exact unsigned 64-bit divisibility test without hardware division.
struct FastDiv64 {
    uint64_t d;
    uint64_t inv;
    uint64_t max_q;
    uint64_t mask_tz;
    uint64_t mul_lim;
    uint32_t tz;
    uint32_t pad;

#ifdef __CUDACC__
    __host__ __device__
#endif
    inline bool try_div(uint64_t x, uint64_t& q) const {
        if ((x & mask_tz) != 0ULL) return false;
        q = (x >> tz) * inv;
        return q <= max_q;
    }
};

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint64_t modinv64_odd(uint64_t odd) {
    uint64_t x = 1ULL;
    for (int i = 0; i < 6; ++i) {
        x *= (2ULL - odd * x);
    }
    return x;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline FastDiv64 make_fast_div64(uint64_t d, uint64_t value_limit) {
    FastDiv64 fd{};
    fd.d = d;
    uint32_t tz = 0U;
    uint64_t tmp = d;
    while (tmp > 0ULL && (tmp & 1ULL) == 0ULL && tz < 63U) {
        tmp >>= 1;
        ++tz;
    }
    fd.tz = tz;
    fd.mask_tz = (tz == 0U) ? 0ULL : ((1ULL << tz) - 1ULL);
    fd.inv = (tmp > 0ULL) ? modinv64_odd(tmp) : 0ULL;
    fd.max_q = (tmp > 0ULL) ? ((~0ULL) / tmp) : 0ULL;
    fd.mul_lim = (d > 0ULL) ? (value_limit / d) : 0ULL;
    fd.pad = 0U;
    return fd;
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

// 128-bit Blocked Bloom hash: k = 8 bits per 128-bit block (4 lo + 4 hi).
#ifdef __CUDACC__
__host__ __device__
#endif
inline void bloom_hash128(
    uint64_t v,
    uint64_t num_blocks,
    uint64_t& block_idx,
    uint64_t& mask_lo,
    uint64_t& mask_hi) {
    uint64_t h1 = splitmix64(v ^ 0x243f6a8885a308d3ULL);
    uint64_t h2 = splitmix64(h1 ^ 0x13198a2e03707344ULL);
    if (num_blocks == 0ULL) {
        block_idx = 0ULL;
    } else {
#ifdef __CUDA_ARCH__
        block_idx = __umul64hi(h1, num_blocks);
#else
        __extension__ unsigned __int128 prod =
            static_cast<unsigned __int128>(h1) * static_cast<unsigned __int128>(num_blocks);
        block_idx = static_cast<uint64_t>(prod >> 64);
#endif
    }
    mask_lo = (1ULL << (h2 & 63U))
            | (1ULL << ((h2 >> 6) & 63U))
            | (1ULL << ((h2 >> 12) & 63U))
            | (1ULL << ((h2 >> 18) & 63U));
    mask_hi = (1ULL << ((h2 >> 24) & 63U))
            | (1ULL << ((h2 >> 30) & 63U))
            | (1ULL << ((h2 >> 36) & 63U))
            | (1ULL << ((h2 >> 42) & 63U));
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool mul_le_limit(uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) {
    if (a == 0ULL || b == 0ULL) return false;
#ifdef __CUDA_ARCH__
    if (__umul64hi(a, b) != 0ULL) return false;
    uint64_t p = a * b;
    if (p == 0ULL || p > limit) return false;
    out = p;
    return true;
#else
    __extension__ unsigned __int128 p =
        static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    if (p == 0 || p > static_cast<unsigned __int128>(limit)) return false;
    out = static_cast<uint64_t>(p);
    return true;
#endif
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool eval_op(Op op, uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) {
    if (a == 0ULL || b == 0ULL || a > limit || b > limit) return false;
    switch (op) {
        case OP_ADD:
            if (a > limit - b) return false;
            out = a + b;
            return out >= 1ULL && out <= limit;
        case OP_SUB:
            if (a <= b) return false;
            out = a - b;
            return out <= limit;
        case OP_MUL:
            return mul_le_limit(a, b, limit, out);
        case OP_DIV:
            if ((a % b) != 0ULL) return false;
            out = a / b;
            return out >= 1ULL && out <= limit;
    }
    return false;
}

inline int bit_len64(uint64_t x) {
    return x == 0ULL ? 0 : (64 - __builtin_clzll(x));
}

// Forward SSA synthesis step (value-based).
struct StepOp {
    Op op = OP_ADD;
    uint64_t a = 0;
    uint64_t b = 0;
    uint64_t out = 0;
};

struct VerifyDiag {
    bool valid = false;
    int length = 0;
    int peak_live_regs = 0;
    int peak_steps = 0;
    int64_t sum_live = 0;
    int targets_covered = 0;
    int targets_total = 0;
    std::string error;
    std::vector<int> live_at_step;  // exact max(live_before, write_width) per step
};

inline std::string serialize_program(const std::vector<Instruction>& prog) {
    std::string s;
    s.reserve(prog.size() * 14 + 2);
    s.push_back('[');
    for (size_t k = 0; k < prog.size(); ++k) {
        if (k > 0) s.push_back(',');
        s.push_back('[');
        s.push_back('"');
        s.push_back(op_to_char(prog[k].op));
        s.push_back('"');
        s.push_back(',');
        s += std::to_string(prog[k].i);
        s.push_back(',');
        s += std::to_string(prog[k].j);
        s.push_back(',');
        s += std::to_string(prog[k].d);
        s.push_back(']');
    }
    s.push_back(']');
    return s;
}

// Exact C++17 replay verifier + backward liveness analyzer matching src/verifier.py.
inline VerifyDiag verify_program_exact(
    const Puzzle& p,
    const std::vector<Instruction>& prog) {
    VerifyDiag diag;
    diag.length = static_cast<int>(prog.size());

    std::unordered_set<uint64_t> target_set(p.targets.begin(), p.targets.end());
    diag.targets_total = static_cast<int>(target_set.size());

    if (p.registers <= 0 || p.registers > 64) {
        diag.error = "invalid register count";
        return diag;
    }
    if (static_cast<int>(p.starting_values.size()) > p.registers) {
        diag.error = "starting_values exceed registers";
        return diag;
    }
    if (diag.length > kMaxInstructions) {
        diag.error = "program exceeds 4096 instructions";
        return diag;
    }
    std::string enc = serialize_program(prog);
    if (enc.size() > kMaxProgramBytes) {
        diag.error = "program JSON exceeds 131072 bytes";
        return diag;
    }

    std::array<uint64_t, 64> regs{};
    std::array<uint8_t, 64> defined{};
    std::unordered_set<uint64_t> covered;

    for (size_t idx = 0; idx < p.starting_values.size(); ++idx) {
        uint64_t v = p.starting_values[idx];
        if (v < 1ULL || v > p.value_limit) {
            diag.error = "invalid starting value";
            return diag;
        }
        regs[idx] = v;
        defined[idx] = 1U;
        if (target_set.count(v)) covered.insert(v);
    }

    for (int step = 0; step < diag.length; ++step) {
        const auto& ins = prog[static_cast<size_t>(step)];
        if (ins.i < 0 || ins.i >= p.registers ||
            ins.j < 0 || ins.j >= p.registers ||
            ins.d < 0 || ins.d >= p.registers) {
            diag.error = "register index out of bounds at step " + std::to_string(step);
            return diag;
        }
        if (!defined[ins.i] || !defined[ins.j]) {
            diag.error = "undefined source register at step " + std::to_string(step);
            return diag;
        }
        uint64_t a = regs[ins.i];
        uint64_t b = regs[ins.j];
        uint64_t val = 0;
        if (!eval_op(ins.op, a, b, p.value_limit, val)) {
            diag.error = "illegal arithmetic op at step " + std::to_string(step);
            return diag;
        }
        regs[ins.d] = val;
        defined[ins.d] = 1U;
        if (target_set.count(val)) covered.insert(val);
    }

    diag.targets_covered = static_cast<int>(covered.size());
    if (diag.targets_covered != diag.targets_total) {
        diag.error = "uncovered targets: " + std::to_string(diag.targets_total - diag.targets_covered);
        return diag;
    }

    // Exact backward liveness matching src/verifier.py:_compute_liveness_diagnostics
    diag.live_at_step.assign(static_cast<size_t>(diag.length), 0);
    uint64_t live_after = 0ULL;
    int peak = 0;
    for (int t = diag.length - 1; t >= 0; --t) {
        const auto& ins = prog[static_cast<size_t>(t)];
        uint64_t d_bit = (1ULL << ins.d);
        bool d_read_later = (live_after & d_bit) != 0ULL;
        int after_cnt = __builtin_popcountll(live_after);
        int write_width = d_read_later ? after_cnt : (after_cnt + 1);
        if (d_read_later) live_after &= ~d_bit;
        live_after |= (1ULL << ins.i) | (1ULL << ins.j);
        int before_cnt = __builtin_popcountll(live_after);
        int step_width = (write_width > before_cnt) ? write_width : before_cnt;
        diag.live_at_step[static_cast<size_t>(t)] = step_width;
        diag.sum_live += step_width;
        if (step_width > peak) peak = step_width;
    }
    diag.peak_live_regs = peak;
    int psteps = 0;
    for (int w : diag.live_at_step) {
        if (w == peak) ++psteps;
    }
    diag.peak_steps = psteps;
    diag.valid = true;
    return diag;
}

// Verify that a sequence of StepOp validly executes from sorted base pool K.
inline bool verify_steps_from_pool(
    const std::vector<StepOp>& steps,
    const std::unordered_set<uint64_t>& base_set,
    uint64_t value_limit,
    int& out_net_ops) {
    std::unordered_set<uint64_t> avail = base_set;
    int net = 0;
    for (const auto& st : steps) {
        if (!avail.count(st.a) || !avail.count(st.b)) return false;
        uint64_t v = 0;
        if (!eval_op(st.op, st.a, st.b, value_limit, v)) return false;
        if (v != st.out) return false;
        if (!avail.count(v)) {
            avail.insert(v);
            ++net;
        }
    }
    out_net_ops = net;
    return true;
}

inline bool verify_steps_from_pool(
    const std::vector<StepOp>& steps,
    const std::vector<uint64_t>& sorted_K,
    uint64_t value_limit,
    int& out_net_ops) {
    std::unordered_set<uint64_t> avail(sorted_K.begin(), sorted_K.end());
    int net = 0;
    for (const auto& st : steps) {
        if (!avail.count(st.a) || !avail.count(st.b)) return false;
        uint64_t v = 0;
        if (!eval_op(st.op, st.a, st.b, value_limit, v)) return false;
        if (v != st.out) return false;
        if (!avail.count(v)) {
            avail.insert(v);
            ++net;
        }
    }
    out_net_ops = net;
    return true;
}

// ---------------- Clean-room CSV / JSON I/O ----------------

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

inline std::vector<uint64_t> parse_u64_list(const std::string& s) {
    std::vector<uint64_t> vals;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && !std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
        if (i >= s.size()) break;
        uint64_t v = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            v = v * 10ULL + static_cast<uint64_t>(s[i] - '0');
            ++i;
        }
        vals.push_back(v);
    }
    return vals;
}

inline bool parse_program_json(const std::string& s, std::vector<Instruction>& out) {
    out.clear();
    size_t pos = 0;
    auto skip_ws = [&]() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    };
    auto parse_int = [&](int& val) -> bool {
        skip_ws();
        if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) return false;
        int x = 0;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
            x = x * 10 + (s[pos] - '0');
            ++pos;
        }
        val = x;
        return true;
    };

    skip_ws();
    if (pos >= s.size() || s[pos] != '[') return false;
    ++pos;
    skip_ws();
    if (pos < s.size() && s[pos] == ']') return true;

    while (pos < s.size()) {
        skip_ws();
        if (pos >= s.size() || s[pos] != '[') return false;
        ++pos;
        skip_ws();
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        if (pos >= s.size()) return false;
        Op op = OP_ADD;
        if (!char_to_op(s[pos], op)) return false;
        ++pos;
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        skip_ws();
        if (pos >= s.size() || s[pos] != ',') return false;
        ++pos;
        int ri = 0, rj = 0, rd = 0;
        if (!parse_int(ri)) return false;
        skip_ws();
        if (pos >= s.size() || s[pos] != ',') return false;
        ++pos;
        if (!parse_int(rj)) return false;
        skip_ws();
        if (pos >= s.size() || s[pos] != ',') return false;
        ++pos;
        if (!parse_int(rd)) return false;
        skip_ws();
        if (pos >= s.size() || s[pos] != ']') return false;
        ++pos;
        out.push_back(Instruction{op, ri, rj, rd});
        skip_ws();
        if (pos < s.size() && s[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < s.size() && s[pos] == ']') {
            ++pos;
            return true;
        }
        return false;
    }
    return false;
}

inline std::unordered_map<std::string, Puzzle> load_puzzles_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open puzzles CSV: " + path);
    std::string line;
    if (!std::getline(in, line)) throw std::runtime_error("Empty puzzles CSV: " + path);
    std::unordered_map<std::string, Puzzle> out;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (cols.size() < 5) continue;
        Puzzle p;
        p.id = cols[0];
        p.starting_values = parse_u64_list(cols[1]);
        p.targets = parse_u64_list(cols[2]);
        p.value_limit = std::stoull(cols[3]);
        p.registers = std::stoi(cols[4]);
        out[p.id] = std::move(p);
    }
    return out;
}

inline std::unordered_map<std::string, std::vector<Instruction>> load_programs_csv(
    const std::string& path) {
    std::unordered_map<std::string, std::vector<Instruction>> out;
    if (path.empty()) return out;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open init CSV: " + path);
    std::string line;
    if (!std::getline(in, line)) return out;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (cols.size() < 2) continue;
        std::vector<Instruction> prog;
        if (parse_program_json(cols[1], prog)) {
            out[cols[0]] = std::move(prog);
        }
    }
    return out;
}

inline std::vector<std::string> split_ids(const std::string& spec) {
    std::vector<std::string> ids;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t a = item.find_first_not_of(" \t\r\n");
        size_t b = item.find_last_not_of(" \t\r\n");
        if (a != std::string::npos) ids.push_back(item.substr(a, b - a + 1));
    }
    return ids;
}

inline void write_submission_csv(
    const std::string& csv_path,
    const std::vector<std::string>& ordered_ids,
    const std::unordered_map<std::string, std::vector<Instruction>>& programs) {
    namespace fs = std::filesystem;
    fs::path p(csv_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream out(csv_path);
    if (!out) throw std::runtime_error("Cannot write CSV: " + csv_path);
    out << "id,program\n";
    for (const auto& id : ordered_ids) {
        auto it = programs.find(id);
        if (it == programs.end()) continue;
        std::string s = serialize_program(it->second);
        out << id << ",\"";
        for (char c : s) {
            if (c == '"') out << "\"\"";
            else out << c;
        }
        out << "\"\n";
    }
}

}  // namespace io
}  // namespace hcub_slp
