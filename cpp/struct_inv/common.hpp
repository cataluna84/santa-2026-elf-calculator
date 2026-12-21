#pragma once

// Clean-room common utilities, overflow-safe arithmetic, CSV I/O, and verifier/scheduler glue
// for cpp/struct_inv (Exact Generator-Inversion & Structural Compiler).

#include "../include/verifier.hpp"
#include "../scheduler/reg_sched.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace struct_inv {

__extension__ using u128 = unsigned __int128;
__extension__ using i128 = __int128;

inline constexpr int kDefaultMaxRegs = 48;

inline int bit_len(uint64_t x) noexcept {
    return x == 0 ? 0 : static_cast<int>(std::bit_width(x));
}

inline uint64_t gcd_u64(uint64_t a, uint64_t b) noexcept {
    while (b != 0) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline uint64_t isqrt_u64(uint64_t n) noexcept {
    if (n == 0) return 0;
    uint64_t x = static_cast<uint64_t>(std::sqrt(static_cast<long double>(n)));
    while ((x + 1) <= n / (x + 1)) ++x;
    while (x > n / x) --x;
    return x;
}

inline uint64_t abs_diff_u64(uint64_t a, uint64_t b) noexcept {
    return a >= b ? (a - b) : (b - a);
}

inline bool safe_add(uint64_t a, uint64_t b, uint64_t lim, uint64_t& out) noexcept {
    u128 s = static_cast<u128>(a) + static_cast<u128>(b);
    if (s == 0 || s > static_cast<u128>(lim)) return false;
    out = static_cast<uint64_t>(s);
    return true;
}

inline bool safe_sub(uint64_t a, uint64_t b, uint64_t lim, uint64_t& out) noexcept {
    if (a <= b) return false;
    uint64_t d = a - b;
    if (d == 0 || d > lim) return false;
    out = d;
    return true;
}

inline bool safe_mul(uint64_t a, uint64_t b, uint64_t lim, uint64_t& out) noexcept {
    if (a == 0 || b == 0) return false;
    u128 p = static_cast<u128>(a) * static_cast<u128>(b);
    if (p == 0 || p > static_cast<u128>(lim)) return false;
    out = static_cast<uint64_t>(p);
    return true;
}

inline bool safe_div_exact(uint64_t a, uint64_t b, uint64_t lim, uint64_t& out) noexcept {
    if (b == 0 || a == 0 || (a % b) != 0) return false;
    uint64_t q = a / b;
    if (q == 0 || q > lim) return false;
    out = q;
    return true;
}

inline bool eval_op(char op, uint64_t a, uint64_t b, uint64_t lim, uint64_t& out) noexcept {
    switch (op) {
        case '+': return safe_add(a, b, lim, out);
        case '-': return safe_sub(a, b, lim, out);
        case '*': return safe_mul(a, b, lim, out);
        case '/': return safe_div_exact(a, b, lim, out);
        default: return false;
    }
}

inline std::pair<uint64_t, int64_t> signed_divmod(uint64_t t, uint64_t d) noexcept {
    if (d == 0) return {0, 0};
    uint64_t q = t / d;
    uint64_t rem = t % d;
    if (rem * 2 > d) {
        ++q;
        int64_t r = -static_cast<int64_t>(d - rem);
        return {q, r};
    }
    return {q, static_cast<int64_t>(rem)};
}

struct PuzzleData {
    std::string id;
    std::vector<uint64_t> starts;
    std::vector<uint64_t> targets;       // deduplicated, sorted ascending
    std::vector<uint64_t> raw_targets;   // original order
    uint64_t value_limit = 0;
    int registers = kDefaultMaxRegs;

    santa2026::Puzzle to_verifier_puzzle() const {
        santa2026::Puzzle p;
        p.id = id;
        p.value_limit = static_cast<int64_t>(value_limit);
        p.registers = registers;
        p.starting_values.reserve(starts.size());
        for (uint64_t v : starts) p.starting_values.push_back(static_cast<int64_t>(v));
        p.targets.reserve(raw_targets.size());
        for (uint64_t v : raw_targets) p.targets.push_back(static_cast<int64_t>(v));
        return p;
    }

    reg_sched::PuzzleSpec to_sched_spec() const {
        reg_sched::PuzzleSpec s;
        s.starting_values = starts;
        s.targets = targets;
        s.value_limit = value_limit;
        s.num_registers = registers;
        return s;
    }
};

inline std::vector<santa2026::Instruction> to_verifier_prog(
    const std::vector<reg_sched::Instruction>& in) {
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

inline std::vector<reg_sched::Instruction> to_sched_prog(
    const std::vector<santa2026::Instruction>& in) {
    std::vector<reg_sched::Instruction> out;
    out.reserve(in.size());
    for (const auto& ins : in) {
        reg_sched::Op op = reg_sched::Op::Add;
        reg_sched::char_to_op(ins.op, op);
        out.push_back(reg_sched::Instruction{
            op,
            static_cast<uint8_t>(ins.i),
            static_cast<uint8_t>(ins.j),
            static_cast<uint8_t>(ins.d),
        });
    }
    return out;
}

struct CompileOutcome {
    bool valid = false;
    int ops = std::numeric_limits<int>::max();
    int peak_regs = std::numeric_limits<int>::max();
    int div_ops = 0;
    int target_reuses = 0;
    std::vector<santa2026::Instruction> program;
    std::vector<uint64_t> value_set;
    std::string strategy;
};

inline CompileOutcome verify_and_wrap(
    const PuzzleData& pz,
    const std::vector<santa2026::Instruction>& prog,
    const std::string& strategy) {
    CompileOutcome co;
    co.strategy = strategy;
    auto vp = pz.to_verifier_puzzle();
    auto vr = santa2026::verify_program(vp, prog, true);
    if (!vr.valid) return co;
    co.valid = true;
    co.ops = vr.length;
    co.peak_regs = vr.peak_live_regs;
    co.div_ops = vr.op_counts[3];
    co.program = prog;

    // Replay to capture exact value_set and target reuse count
    std::vector<uint64_t> regs(static_cast<std::size_t>(pz.registers), 0);
    std::unordered_set<uint64_t> seen;
    std::unordered_set<uint64_t> tset(pz.targets.begin(), pz.targets.end());
    std::unordered_set<uint64_t> reused_t;
    for (std::size_t k = 0; k < pz.starts.size(); ++k) {
        regs[k] = pz.starts[k];
        if (seen.insert(pz.starts[k]).second) co.value_set.push_back(pz.starts[k]);
    }
    for (const auto& ins : prog) {
        uint64_t a = regs[static_cast<std::size_t>(ins.i)];
        uint64_t b = regs[static_cast<std::size_t>(ins.j)];
        if (tset.count(a)) reused_t.insert(a);
        if (tset.count(b)) reused_t.insert(b);
        uint64_t v = 0;
        eval_op(ins.op, a, b, pz.value_limit, v);
        regs[static_cast<std::size_t>(ins.d)] = v;
        if (seen.insert(v).second) co.value_set.push_back(v);
    }
    co.target_reuses = static_cast<int>(reused_t.size());
    return co;
}

inline bool is_better(const CompileOutcome& a, const CompileOutcome& b) noexcept {
    if (!a.valid) return false;
    if (!b.valid) return true;
    if (a.ops != b.ops) return a.ops < b.ops;
    return a.peak_regs < b.peak_regs;
}

// Replay program into an explicit node DAG (node 0..m-1 = starts, m..m+L-1 = steps)
struct ReplayedDag {
    std::vector<uint64_t> val;
    std::vector<int> pred_a;
    std::vector<int> pred_b;
    std::vector<char> op;
    std::vector<bool> is_start;
    std::vector<int> target_node;  // index into pz.targets -> first node producing it (-1 if none)
    std::unordered_map<uint64_t, int> first_node;
};

inline bool replay_program_dag(
    const PuzzleData& pz,
    const std::vector<santa2026::Instruction>& prog,
    ReplayedDag& dag) {
    dag = ReplayedDag{};
    const int nregs = pz.registers;
    std::vector<int> reg_node(static_cast<std::size_t>(nregs), -1);
    for (std::size_t k = 0; k < pz.starts.size(); ++k) {
        int id = static_cast<int>(dag.val.size());
        dag.val.push_back(pz.starts[k]);
        dag.pred_a.push_back(-1);
        dag.pred_b.push_back(-1);
        dag.op.push_back('S');
        dag.is_start.push_back(true);
        reg_node[k] = id;
        if (!dag.first_node.count(pz.starts[k])) dag.first_node[pz.starts[k]] = id;
    }
    for (const auto& ins : prog) {
        if (ins.i < 0 || ins.i >= nregs || ins.j < 0 || ins.j >= nregs ||
            ins.d < 0 || ins.d >= nregs) return false;
        int na = reg_node[static_cast<std::size_t>(ins.i)];
        int nb = reg_node[static_cast<std::size_t>(ins.j)];
        if (na < 0 || nb < 0) return false;
        uint64_t v = 0;
        if (!eval_op(ins.op, dag.val[static_cast<std::size_t>(na)],
                     dag.val[static_cast<std::size_t>(nb)], pz.value_limit, v)) {
            return false;
        }
        int id = static_cast<int>(dag.val.size());
        dag.val.push_back(v);
        dag.pred_a.push_back(na);
        dag.pred_b.push_back(nb);
        dag.op.push_back(ins.op);
        dag.is_start.push_back(false);
        reg_node[static_cast<std::size_t>(ins.d)] = id;
        if (!dag.first_node.count(v)) dag.first_node[v] = id;
    }
    dag.target_node.assign(pz.targets.size(), -1);
    for (std::size_t ti = 0; ti < pz.targets.size(); ++ti) {
        auto it = dag.first_node.find(pz.targets[ti]);
        if (it != dag.first_node.end()) dag.target_node[ti] = it->second;
    }
    return true;
}

// Compute values strictly required to produce a kept subset of target indices
inline std::vector<uint64_t> keep_values_for_targets(
    const ReplayedDag& dag,
    const std::vector<bool>& keep_target) {
    const int N = static_cast<int>(dag.val.size());
    std::vector<uint8_t> needed(static_cast<std::size_t>(N), 0);
    for (int u = 0; u < N; ++u) {
        if (dag.is_start[static_cast<std::size_t>(u)]) needed[static_cast<std::size_t>(u)] = 1;
    }
    for (std::size_t ti = 0; ti < keep_target.size(); ++ti) {
        if (keep_target[ti] && dag.target_node[ti] >= 0) {
            needed[static_cast<std::size_t>(dag.target_node[ti])] = 1;
        }
    }
    for (int u = N - 1; u >= 0; --u) {
        if (!needed[static_cast<std::size_t>(u)]) continue;
        int pa = dag.pred_a[static_cast<std::size_t>(u)];
        int pb = dag.pred_b[static_cast<std::size_t>(u)];
        if (pa >= 0) needed[static_cast<std::size_t>(pa)] = 1;
        if (pb >= 0) needed[static_cast<std::size_t>(pb)] = 1;
    }
    std::vector<uint64_t> out;
    std::unordered_set<uint64_t> seen;
    for (int u = 0; u < N; ++u) {
        if (needed[static_cast<std::size_t>(u)]) {
            uint64_t v = dag.val[static_cast<std::size_t>(u)];
            if (seen.insert(v).second) out.push_back(v);
        }
    }
    return out;
}

// -------------------- CSV & JSON Parsing Helpers --------------------

inline std::vector<std::string> split_csv_row(const std::string& line) {
    std::vector<std::string> cols;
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
                cols.push_back(std::move(cur));
                cur.clear();
            } else if (c != '\r') {
                cur.push_back(c);
            }
        }
    }
    cols.push_back(std::move(cur));
    return cols;
}

inline std::vector<uint64_t> parse_u64_list(std::string_view s) {
    std::vector<uint64_t> out;
    std::size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && !std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
        if (i >= s.size()) break;
        uint64_t v = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            v = v * 10ULL + static_cast<uint64_t>(s[i] - '0');
            ++i;
        }
        out.push_back(v);
    }
    return out;
}

inline std::vector<PuzzleData> load_puzzles_csv(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open puzzles CSV: " + path);
    std::string header_line;
    if (!std::getline(ifs, header_line)) return {};
    auto hdr = split_csv_row(header_line);
    auto col_idx = [&](const std::string& name) -> int {
        for (std::size_t i = 0; i < hdr.size(); ++i) {
            if (hdr[i] == name) return static_cast<int>(i);
        }
        return -1;
    };
    int ci_id = col_idx("id");
    int ci_starts = col_idx("starting_values");
    int ci_targets = col_idx("targets");
    int ci_lim = col_idx("value_limit");
    int ci_regs = col_idx("registers");
    if (ci_id < 0 || ci_starts < 0 || ci_targets < 0 || ci_lim < 0) {
        throw std::runtime_error("Missing required columns in puzzles CSV: " + path);
    }

    std::vector<PuzzleData> out;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto cols = split_csv_row(line);
        if (static_cast<int>(cols.size()) <= std::max({ci_id, ci_starts, ci_targets, ci_lim})) {
            continue;
        }
        PuzzleData pz;
        pz.id = cols[static_cast<std::size_t>(ci_id)];
        pz.starts = parse_u64_list(cols[static_cast<std::size_t>(ci_starts)]);
        pz.raw_targets = parse_u64_list(cols[static_cast<std::size_t>(ci_targets)]);
        pz.targets = pz.raw_targets;
        std::sort(pz.targets.begin(), pz.targets.end());
        pz.targets.erase(std::unique(pz.targets.begin(), pz.targets.end()), pz.targets.end());
        pz.value_limit = std::stoull(cols[static_cast<std::size_t>(ci_lim)]);
        pz.registers = (ci_regs >= 0 && ci_regs < static_cast<int>(cols.size()) &&
                        !cols[static_cast<std::size_t>(ci_regs)].empty())
                           ? std::stoi(cols[static_cast<std::size_t>(ci_regs)])
                           : kDefaultMaxRegs;
        out.push_back(std::move(pz));
    }
    return out;
}

inline std::unordered_map<std::string, std::vector<santa2026::Instruction>> load_programs_csv(
    const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open programs CSV: " + path);
    std::string line;
    std::getline(ifs, line);  // header
    std::unordered_map<std::string, std::vector<santa2026::Instruction>> out;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto cols = split_csv_row(line);
        if (cols.size() < 2 || cols[0].empty()) continue;
        std::vector<santa2026::Instruction> prog;
        std::string err;
        if (santa2026::parse_program_json(cols[1], prog, err)) {
            out[cols[0]] = std::move(prog);
        }
    }
    return out;
}

inline void write_programs_csv(
    const std::string& path,
    const std::vector<std::pair<std::string, std::vector<santa2026::Instruction>>>& rows) {
    std::ofstream ofs(path);
    if (!ofs) throw std::runtime_error("Cannot write programs CSV: " + path);
    ofs << "id,program\n";
    for (const auto& [id, prog] : rows) {
        std::string js = santa2026::serialize_program(prog);
        ofs << id << ",\"";
        for (char c : js) {
            if (c == '"') ofs << "\"\"";
            else ofs << c;
        }
        ofs << "\"\n";
    }
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

}  // namespace struct_inv
