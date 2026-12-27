#pragma once

// Clean-room shared arithmetic, flat open-addressed hash map, chain structures,
// and CSV/JSON I/O for cuda/regbeam_v5_gpu (Santa 2026 - The Elf Calculator).

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "verifier.hpp"

namespace regbeam_v5 {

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

inline Op char_to_op(char c) {
    switch (c) {
        case '+': return OP_ADD;
        case '-': return OP_SUB;
        case '*': return OP_MUL;
        case '/': return OP_DIV;
        default: return OP_ADD;
    }
}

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

// Fast open-addressed uint64_t -> uint32_t hash table (key == 0 is empty sentinel).
// Eliminates hundreds of thousands of heap allocations during D2/D3 index builds.
class FlatU64Map {
public:
    void clear() {
        keys_.clear();
        vals_.clear();
        mask_ = 0U;
        size_ = 0U;
    }

    void reset_for_count(size_t expected_items) {
        size_t cap = 64U;
        size_t need = expected_items * 2U + 16U;
        while (cap < need) cap <<= 1U;
        keys_.assign(cap, 0ULL);
        vals_.assign(cap, 0U);
        mask_ = cap - 1U;
        size_ = 0U;
    }

    inline void insert_unique(uint64_t key, uint32_t val) {
        if (key == 0ULL || mask_ == 0U) return;
        size_t slot = static_cast<size_t>(splitmix64(key)) & mask_;
        while (keys_[slot] != 0ULL) {
            if (keys_[slot] == key) return;
            slot = (slot + 1U) & mask_;
        }
        keys_[slot] = key;
        vals_[slot] = val;
        ++size_;
    }

    inline bool find(uint64_t key, uint32_t& out_val) const {
        if (key == 0ULL || mask_ == 0U) return false;
        size_t slot = static_cast<size_t>(splitmix64(key)) & mask_;
        while (true) {
            uint64_t k = keys_[slot];
            if (k == key) {
                out_val = vals_[slot];
                return true;
            }
            if (k == 0ULL) return false;
            slot = (slot + 1U) & mask_;
        }
    }

    inline bool contains(uint64_t key) const {
        uint32_t dummy = 0U;
        return find(key, dummy);
    }

    size_t size() const { return size_; }

private:
    std::vector<uint64_t> keys_;
    std::vector<uint32_t> vals_;
    size_t mask_ = 0U;
    size_t size_ = 0U;
};

// 128-bit Blocked Bloom hash: k = 8 bits per 128-bit block (4 lo + 4 hi),
// Lemire mulhi block indexing for arbitrary non-power-of-two VRAM sizes.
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
    if (p == 0 || p > limit) return false;
    out = static_cast<uint64_t>(p);
    return true;
#endif
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint64_t isqrt64(uint64_t n) {
    if (n <= 1ULL) return n;
    uint64_t x = static_cast<uint64_t>(sqrt(static_cast<double>(n)));
    if (x == 0ULL) x = 1ULL;
    while (x > 0ULL && x > n / x) --x;
    while ((x + 1ULL) <= n / (x + 1ULL)) ++x;
    return x;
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

inline int bit_len(uint64_t x) {
    return x == 0ULL ? 0 : (64 - __builtin_clzll(x));
}

// Forward SSA synthesis step (value-based).
struct StepOp {
    Op op = OP_ADD;
    uint64_t a = 0;
    uint64_t b = 0;
    uint64_t out = 0;
};

enum SourceModule : uint8_t {
    MOD_NONE = 0,
    MOD_BEAM_K_D1 = 1,
    MOD_BEAM_D2 = 2,
    MOD_BEAM_D3 = 3,
    MOD_BEAM_EXACT_DIV = 4,
    MOD_STREAM_D2_ADDSUB = 5,
    MOD_STREAM_D2_SHIFT = 6,
    MOD_STREAM_D2_EXACT_DIV = 7,
    MOD_STREAM_D2_MULK = 8,
    MOD_PAIR_RIPOUT = 9,
    MOD_BATCH_D2_D3_ADDSUB = 10,
    MOD_BATCH_D2_D3_MULK = 11,
    MOD_BATCH_D2_D3_EXACT_DIV = 12,
    MOD_JOINT_PAIR_ANCHOR = 13,
    MOD_JOINT_PAIR_TDIFF = 14,
    MOD_COLD_QSPLIT = 15,
    MOD_COLD_FALLBACK = 16,
    MOD_STREAM_QR_D1 = 17,
    MOD_STREAM_QR_D2 = 18,
    MOD_OVERSHOOT_QR = 19,
    MOD_FACTOR_DOWN = 20,
    MOD_ANCHOR_SHIFT = 21
};

inline const char* source_module_name(SourceModule m) {
    switch (m) {
        case MOD_NONE: return "none";
        case MOD_BEAM_K_D1: return "mod2_beam_k_d1";
        case MOD_BEAM_D2: return "mod2_beam_d2";
        case MOD_BEAM_D3: return "mod2_beam_d3";
        case MOD_BEAM_EXACT_DIV: return "mod2_beam_exact_div";
        case MOD_STREAM_D2_ADDSUB: return "mod3_stream_d2_addsub";
        case MOD_STREAM_D2_SHIFT: return "mod3_stream_d2_shift";
        case MOD_STREAM_D2_EXACT_DIV: return "mod3_stream_d2_exact_div";
        case MOD_STREAM_D2_MULK: return "mod3_stream_d2_mulk";
        case MOD_PAIR_RIPOUT: return "pair_ripout";
        case MOD_BATCH_D2_D3_ADDSUB: return "batch_d2_d3_addsub";
        case MOD_BATCH_D2_D3_MULK: return "batch_d2_d3_mulk";
        case MOD_BATCH_D2_D3_EXACT_DIV: return "batch_d2_d3_exact_div";
        case MOD_JOINT_PAIR_ANCHOR: return "joint_pair_anchor";
        case MOD_JOINT_PAIR_TDIFF: return "joint_pair_tdiff";
        case MOD_COLD_QSPLIT: return "cold_qsplit";
        case MOD_COLD_FALLBACK: return "cold_fallback";
        case MOD_STREAM_QR_D1: return "mod3_stream_qr_d1";
        case MOD_STREAM_QR_D2: return "mod3_stream_qr_d2";
        case MOD_OVERSHOOT_QR: return "v64_overshoot_qr";
        case MOD_FACTOR_DOWN: return "v64_factor_down";
        case MOD_ANCHOR_SHIFT: return "v64_anchor_shift";
    }
    return "unknown";
}

struct CandidateChain {
    uint64_t target = 0;
    uint64_t target2 = 0;  // non-zero for 2-target joint step proposals
    std::vector<StepOp> steps;
    int net_ops = 0;
    SourceModule source = MOD_NONE;
    bool uses_exact_div = false;
    bool uses_large_div_d10 = false;
    bool is_qr = false;
    uint8_t qr_u_tier = 0;  // 0:K, 1:D1, 2:D2
    uint8_t qr_q_tier = 0;  // 0:K, 1:D1, 2:D2/D3
    uint8_t qr_r_tier = 0;  // 0:K or r==0, 1:D1, 2:D2/D3
    bool is_overshoot_qr = false;
    bool is_factor_down = false;
    bool is_anchor_shift = false;
};

// Verify that a CandidateChain validly computes target (and optional target2) from sorted_K.
inline bool chain_has_large_div_d10(const CandidateChain& chain) {
    for (const auto& st : chain.steps) {
        if (st.op == OP_DIV && st.b > 10ULL) return true;
    }
    return false;
}

inline void count_program_divs(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    int& out_total_divs,
    int& out_large_divs_d10,
    int& out_target_large_divs_d10) {
    out_total_divs = 0;
    out_large_divs_d10 = 0;
    out_target_large_divs_d10 = 0;
    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    std::vector<uint64_t> regs(static_cast<size_t>(R), 0ULL);
    std::vector<uint8_t> def(static_cast<size_t>(R), 0U);
    for (size_t i = 0; i < puzzle.starting_values.size() && static_cast<int>(i) < R; ++i) {
        regs[i] = static_cast<uint64_t>(puzzle.starting_values[i]);
        def[i] = 1U;
    }
    std::vector<uint64_t> tsorted;
    tsorted.reserve(puzzle.targets.size());
    for (int64_t t : puzzle.targets) tsorted.push_back(static_cast<uint64_t>(t));
    std::sort(tsorted.begin(), tsorted.end());
    tsorted.erase(std::unique(tsorted.begin(), tsorted.end()), tsorted.end());

    for (const auto& ins : prog) {
        if (ins.i < 0 || ins.i >= R || ins.j < 0 || ins.j >= R || ins.d < 0 || ins.d >= R) break;
        if (!def[ins.i] || !def[ins.j]) break;
        uint64_t a = regs[ins.i];
        uint64_t b = regs[ins.j];
        Op op = char_to_op(ins.op);
        uint64_t out = 0ULL;
        if (!eval_op(op, a, b, L, out)) break;
        regs[ins.d] = out;
        def[ins.d] = 1U;
        if (op == OP_DIV) {
            ++out_total_divs;
            if (b > 10ULL) {
                ++out_large_divs_d10;
                if (std::binary_search(tsorted.begin(), tsorted.end(), out)) {
                    ++out_target_large_divs_d10;
                }
            }
        }
    }
}

inline bool verify_chain_against_K(
    const CandidateChain& chain,
    const std::vector<uint64_t>& sorted_K,
    uint64_t value_limit,
    int& out_net_ops) {
    auto in_K = [&](uint64_t v) {
        return std::binary_search(sorted_K.begin(), sorted_K.end(), v);
    };
    if (in_K(chain.target) && (chain.target2 == 0ULL || in_K(chain.target2))) {
        out_net_ops = 0;
        return true;
    }
    std::vector<uint64_t> avail;
    avail.reserve(chain.steps.size());
    auto is_avail = [&](uint64_t v) {
        if (in_K(v)) return true;
        for (uint64_t x : avail) if (x == v) return true;
        return false;
    };
    int net = 0;
    for (const auto& st : chain.steps) {
        if (!is_avail(st.a) || !is_avail(st.b)) return false;
        uint64_t v = 0;
        if (!eval_op(st.op, st.a, st.b, value_limit, v)) return false;
        if (v != st.out) return false;
        if (!is_avail(v)) {
            avail.push_back(v);
            ++net;
        }
    }
    if (!is_avail(chain.target)) return false;
    if (chain.target2 != 0ULL && !is_avail(chain.target2)) return false;
    out_net_ops = net;
    return true;
}

// ---------------- Clean-room CSV/JSON I/O helpers ----------------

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

inline std::unordered_map<std::string, std::vector<santa2026::Instruction>> load_programs_csv(
    const std::string& path) {
    std::unordered_map<std::string, std::vector<santa2026::Instruction>> out;
    if (path.empty()) return out;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open init CSV: " + path);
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
}  // namespace regbeam_v5
