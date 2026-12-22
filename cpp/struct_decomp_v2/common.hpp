#pragma once

// Clean-room common arithmetic, number theory, JSON/CSV I/O, and verifier/scheduler
// wrappers for cpp/struct_decomp_v2 (Wave 24 Rank 3 Struct-Decompose-v2).

#include "../include/verifier.hpp"
#include "../scheduler/reg_sched.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sd2 {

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

inline uint64_t abs_diff_u64(uint64_t a, uint64_t b) noexcept {
    return a >= b ? (a - b) : (b - a);
}

inline uint64_t isqrt_u64(uint64_t n) noexcept {
    if (n == 0) return 0;
    uint64_t x = static_cast<uint64_t>(std::sqrt(static_cast<long double>(n)));
    while ((x + 1) <= n / (x + 1)) ++x;
    while (x > n / x) --x;
    return x;
}

inline uint64_t icbrt_u64(uint64_t n) noexcept {
    if (n == 0) return 0;
    uint64_t x = static_cast<uint64_t>(std::cbrt(static_cast<long double>(n)));
    auto cube_le = [&](uint64_t v) noexcept -> bool {
        u128 c = static_cast<u128>(v) * v * v;
        return c <= static_cast<u128>(n);
    };
    while (x < 2642245ULL && cube_le(x + 1)) ++x;
    while (x > 0 && !cube_le(x)) --x;
    return x;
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

// Signed nearest-integer quotient/remainder: t = q * d + r with |r| <= d/2
inline std::pair<uint64_t, int64_t> signed_divmod(uint64_t t, uint64_t d) noexcept {
    if (d == 0) return {0, 0};
    uint64_t q = t / d;
    uint64_t rem = t % d;
    if (rem * 2ULL > d) {
        ++q;
        int64_t r = -static_cast<int64_t>(d - rem);
        return {q, r};
    }
    return {q, static_cast<int64_t>(rem)};
}

// -------------------- 64-bit Deterministic Primality & Factorization --------------------

inline uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t m) noexcept {
    return static_cast<uint64_t>((static_cast<u128>(a) * static_cast<u128>(b)) % m);
}

inline uint64_t pow_mod_u64(uint64_t base, uint64_t exp, uint64_t mod) noexcept {
    uint64_t res = 1 % mod;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) res = mul_mod_u64(res, base, mod);
        base = mul_mod_u64(base, base, mod);
        exp >>= 1;
    }
    return res;
}

inline bool is_prime_u64(uint64_t n) noexcept {
    if (n < 2) return false;
    static constexpr uint64_t small_p[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : small_p) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1ULL) == 0) {
        d >>= 1;
        ++s;
    }
    static constexpr uint64_t bases[] = {
        2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL};
    for (uint64_t a : bases) {
        if (a % n == 0) continue;
        uint64_t x = pow_mod_u64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = mul_mod_u64(x, x, n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

inline uint64_t pollard_rho_brent(uint64_t n, uint64_t seed_c = 1) noexcept {
    if ((n & 1ULL) == 0) return 2;
    if (n % 3ULL == 0) return 3;
    for (uint64_t c = seed_c; c < seed_c + 48; ++c) {
        uint64_t y = 2 + (c % (n - 2));
        uint64_t m = 128;
        uint64_t g = 1, r = 1, q = 1;
        uint64_t x = 0, ys = 0;
        auto f = [&](uint64_t v) noexcept { return (mul_mod_u64(v, v, n) + c) % n; };
        while (g == 1) {
            x = y;
            for (uint64_t i = 0; i < r; ++i) y = f(y);
            uint64_t k = 0;
            while (k < r && g == 1) {
                ys = y;
                uint64_t lim = std::min(m, r - k);
                for (uint64_t i = 0; i < lim; ++i) {
                    y = f(y);
                    uint64_t diff = x > y ? (x - y) : (y - x);
                    q = mul_mod_u64(q, diff, n);
                }
                g = gcd_u64(q, n);
                k += lim;
            }
            r <<= 1;
            if (r > (1ULL << 18)) break;
        }
        if (g == n) {
            do {
                ys = f(ys);
                uint64_t diff = x > ys ? (x - ys) : (ys - x);
                g = gcd_u64(diff, n);
            } while (g == 1);
        }
        if (g > 1 && g < n) return g;
    }
    return n;
}

inline const std::vector<uint32_t>& primes_up_to_4096() {
    static const std::vector<uint32_t> primes = [] {
        std::vector<uint8_t> comp(4097, 0);
        std::vector<uint32_t> ps;
        for (uint32_t i = 2; i <= 4096; ++i) {
            if (!comp[i]) {
                ps.push_back(i);
                for (uint32_t j = i * i; j <= 4096; j += i) comp[j] = 1;
            }
        }
        return ps;
    }();
    return primes;
}

inline std::pair<std::vector<std::pair<uint64_t, int>>, uint64_t> smooth_trial(
    uint64_t n, uint32_t B_smooth = 4096) {
    std::vector<std::pair<uint64_t, int>> facs;
    if (n <= 1) return {facs, n};
    const auto& ps = primes_up_to_4096();
    for (uint32_t p : ps) {
        if (p > B_smooth) break;
        if (static_cast<uint64_t>(p) * p > n) break;
        if (n % p == 0) {
            int e = 0;
            while (n % p == 0) {
                n /= p;
                ++e;
            }
            facs.push_back({p, e});
        }
    }
    if (n > 1 && n <= B_smooth) {
        facs.push_back({n, 1});
        n = 1;
    }
    return {facs, n};
}

inline void factor_recursive(uint64_t n, std::vector<uint64_t>& out) {
    if (n <= 1) return;
    if (is_prime_u64(n)) {
        out.push_back(n);
        return;
    }
    uint64_t d = pollard_rho_brent(n, 1);
    if (d == n) d = pollard_rho_brent(n, 59);
    if (d == n || d == 1) {
        out.push_back(n);
        return;
    }
    factor_recursive(d, out);
    factor_recursive(n / d, out);
}

inline std::vector<std::pair<uint64_t, int>> factorize_u64(uint64_t n) {
    auto [facs, cof] = smooth_trial(n, 4096);
    if (cof > 1) {
        std::vector<uint64_t> large;
        factor_recursive(cof, large);
        std::sort(large.begin(), large.end());
        for (uint64_t p : large) {
            if (!facs.empty() && facs.back().first == p) facs.back().second++;
            else facs.push_back({p, 1});
        }
    }
    return facs;
}

// -------------------- Puzzle & Program Data Structures --------------------

struct PuzzleData {
    std::string id;
    std::vector<uint64_t> starts;
    std::vector<uint64_t> targets;       // unique sorted ascending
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

struct CompileOutcome {
    bool valid = false;
    int ops = std::numeric_limits<int>::max();
    int peak_regs = std::numeric_limits<int>::max();
    int div_ops = 0;
    int excl_ge3_cnt = 0;
    int excl_ge3_ops = 0;
    std::vector<santa2026::Instruction> program;
    std::vector<uint64_t> value_set;
    std::string tag;
};

struct ReplayedDag {
    std::vector<uint64_t> val;
    std::vector<int> pred_a;
    std::vector<int> pred_b;
    std::vector<char> op;
    std::vector<bool> is_start;
    std::vector<int> target_node;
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

inline void compute_excl_stats(
    const ReplayedDag& dag,
    std::vector<int>& excl_per_target,
    int& ge3_cnt,
    int& ge3_ops) {
    const int N = static_cast<int>(dag.val.size());
    const int nT = static_cast<int>(dag.target_node.size());
    std::vector<int> rc(static_cast<std::size_t>(N), 0);
    std::vector<std::vector<int>> anc(static_cast<std::size_t>(nT));
    std::vector<int> mark(static_cast<std::size_t>(N), -1);
    std::vector<int> stack;
    stack.reserve(64);
    for (int ti = 0; ti < nT; ++ti) {
        int tn = dag.target_node[static_cast<std::size_t>(ti)];
        if (tn < 0 || dag.is_start[static_cast<std::size_t>(tn)]) continue;
        stack.clear();
        stack.push_back(tn);
        mark[static_cast<std::size_t>(tn)] = ti;
        while (!stack.empty()) {
            int u = stack.back();
            stack.pop_back();
            anc[static_cast<std::size_t>(ti)].push_back(u);
            rc[static_cast<std::size_t>(u)]++;
            int pa = dag.pred_a[static_cast<std::size_t>(u)];
            int pb = dag.pred_b[static_cast<std::size_t>(u)];
            if (pa >= 0 && !dag.is_start[static_cast<std::size_t>(pa)] &&
                mark[static_cast<std::size_t>(pa)] != ti) {
                mark[static_cast<std::size_t>(pa)] = ti;
                stack.push_back(pa);
            }
            if (pb >= 0 && !dag.is_start[static_cast<std::size_t>(pb)] &&
                mark[static_cast<std::size_t>(pb)] != ti) {
                mark[static_cast<std::size_t>(pb)] = ti;
                stack.push_back(pb);
            }
        }
    }
    excl_per_target.assign(static_cast<std::size_t>(nT), 0);
    ge3_cnt = 0;
    ge3_ops = 0;
    for (int ti = 0; ti < nT; ++ti) {
        int ex = 0;
        for (int u : anc[static_cast<std::size_t>(ti)]) {
            if (rc[static_cast<std::size_t>(u)] == 1) ++ex;
        }
        excl_per_target[static_cast<std::size_t>(ti)] = ex;
        if (ex >= 3) {
            ++ge3_cnt;
            ge3_ops += ex;
        }
    }
}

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
    seen.reserve(static_cast<std::size_t>(N) * 2);
    for (int u = 0; u < N; ++u) {
        if (needed[static_cast<std::size_t>(u)]) {
            uint64_t v = dag.val[static_cast<std::size_t>(u)];
            if (seen.insert(v).second) out.push_back(v);
        }
    }
    return out;
}

inline CompileOutcome verify_and_wrap(
    const PuzzleData& pz,
    const std::vector<santa2026::Instruction>& prog,
    const std::string& tag) {
    CompileOutcome co;
    co.tag = tag;
    auto vp = pz.to_verifier_puzzle();
    auto vr = santa2026::verify_program(vp, prog, true);
    if (!vr.valid) return co;
    co.valid = true;
    co.ops = vr.length;
    co.peak_regs = vr.peak_live_regs;
    co.div_ops = vr.op_counts[3];
    co.program = prog;

    ReplayedDag dag;
    if (replay_program_dag(pz, prog, dag)) {
        std::unordered_set<uint64_t> seen;
        seen.reserve(dag.val.size() * 2);
        for (uint64_t v : dag.val) {
            if (seen.insert(v).second) co.value_set.push_back(v);
        }
        std::vector<int> ex;
        compute_excl_stats(dag, ex, co.excl_ge3_cnt, co.excl_ge3_ops);
    }
    return co;
}

inline bool is_better(const CompileOutcome& a, const CompileOutcome& b) noexcept {
    if (!a.valid) return false;
    if (!b.valid) return true;
    if (a.ops != b.ops) return a.ops < b.ops;
    return a.peak_regs < b.peak_regs;
}

inline double value_jaccard(
    const PuzzleData& pz,
    const std::vector<uint64_t>& va,
    const std::vector<uint64_t>& vb) {
    std::unordered_set<uint64_t> exclude(pz.starts.begin(), pz.starts.end());
    exclude.insert(pz.targets.begin(), pz.targets.end());
    std::unordered_set<uint64_t> sa, sb;
    for (uint64_t v : va) if (!exclude.count(v)) sa.insert(v);
    for (uint64_t v : vb) if (!exclude.count(v)) sb.insert(v);
    if (sa.empty() && sb.empty()) return 1.0;
    std::size_t inter = 0;
    for (uint64_t v : sa) if (sb.count(v)) ++inter;
    std::size_t uni = sa.size() + sb.size() - inter;
    return uni == 0 ? 1.0 : static_cast<double>(inter) / static_cast<double>(uni);
}

// -------------------- CSV & Minimal JSON Helpers --------------------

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
    std::string line;
    if (!std::getline(ifs, line)) throw std::runtime_error("Empty puzzles CSV: " + path);
    auto hdr = split_csv_row(line);
    int idx_id = -1, idx_sv = -1, idx_t = -1, idx_lim = -1, idx_reg = -1;
    for (int i = 0; i < static_cast<int>(hdr.size()); ++i) {
        if (hdr[i] == "id") idx_id = i;
        else if (hdr[i] == "starting_values") idx_sv = i;
        else if (hdr[i] == "targets") idx_t = i;
        else if (hdr[i] == "value_limit") idx_lim = i;
        else if (hdr[i] == "registers") idx_reg = i;
    }
    if (idx_id < 0 || idx_sv < 0 || idx_t < 0 || idx_lim < 0) {
        throw std::runtime_error("Missing required columns in puzzles CSV");
    }
    std::vector<PuzzleData> out;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto cols = split_csv_row(line);
        if (static_cast<int>(cols.size()) <= std::max({idx_id, idx_sv, idx_t, idx_lim})) continue;
        PuzzleData pz;
        pz.id = cols[idx_id];
        pz.starts = parse_u64_list(cols[idx_sv]);
        pz.raw_targets = parse_u64_list(cols[idx_t]);
        pz.targets = pz.raw_targets;
        std::sort(pz.targets.begin(), pz.targets.end());
        pz.targets.erase(std::unique(pz.targets.begin(), pz.targets.end()), pz.targets.end());
        pz.value_limit = std::stoull(cols[idx_lim]);
        if (idx_reg >= 0 && idx_reg < static_cast<int>(cols.size()) && !cols[idx_reg].empty()) {
            pz.registers = std::stoi(cols[idx_reg]);
        }
        out.push_back(std::move(pz));
    }
    return out;
}

inline std::vector<std::string> parse_ids_arg(const std::string& arg) {
    std::vector<std::string> ids;
    std::ifstream ifs(arg);
    if (ifs) {
        std::string line;
        while (std::getline(ifs, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
                line.pop_back();
            }
            if (!line.empty()) ids.push_back(line);
        }
        return ids;
    }
    std::stringstream ss(arg);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) ids.push_back(tok);
    }
    return ids;
}

inline std::string serialize_program_json(const std::vector<santa2026::Instruction>& prog) {
    std::ostringstream oss;
    oss << "[";
    for (std::size_t i = 0; i < prog.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "[\"" << prog[i].op << "\"," << prog[i].i << "," << prog[i].j << "," << prog[i].d << "]";
    }
    oss << "]";
    return oss.str();
}

inline void write_programs_csv(
    const std::string& path,
    const std::vector<std::pair<std::string, std::vector<santa2026::Instruction>>>& rows) {
    std::ofstream ofs(path);
    if (!ofs) throw std::runtime_error("Cannot write CSV: " + path);
    ofs << "id,program\n";
    for (const auto& [id, prog] : rows) {
        if (id.empty()) continue;
        std::string js = serialize_program_json(prog);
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
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (c == '\n') {
            out += "\\n";
        } else {
            out.push_back(c);
        }
    }
    return out;
}

// -------------------- Hypergraph Schema Shared Across Stages 1, 2, 3 --------------------

enum class EdgeKind : uint8_t {
    Fallback = 0,       // Standalone synthesis from starts
    Affine = 1,         // dst = p * parent0 + rem
    ExactDivPre = 2,    // dst = (p * parent0 + rem) / div_b  (exact)
    ExactDivPost = 3,   // dst = (p * parent0) / div_b + rem  (div_b | p*parent0)
    Product = 4,        // dst = parent0 * parent1 + rem      (rem often 0)
    LinComb = 5,        // dst = a * parent0 + sign_b * b * parent1 + rem
    SmoothProd = 6,     // dst = parent0 * parent1 (exact factor contraction)
};

struct HyperNode {
    int id = 0;
    uint64_t val = 0;
    uint8_t role = 0;  // 0=start, 1=target, 2=hub_rat, 3=hub_atom, 4=hub_monomial, 5=hub_smooth, 6=hub_shift
    double priority = 0.0;
};

struct HyperEdge {
    int id = 0;
    int dst = -1;
    EdgeKind kind = EdgeKind::Fallback;
    int p0 = -1;
    int p1 = -1;
    uint64_t coeff_a = 1;  // p in Affine/ExactDiv, a in LinComb
    uint64_t coeff_b = 1;  // div_b in ExactDiv, b in LinComb
    int8_t sign_b = 1;     // +1 or -1 for LinComb
    int64_t rem = 0;       // signed additive offset
    double direct_ops = 0.0;
    std::vector<uint64_t> small_consts;  // required non-start small constants <= 65536
};

struct PuzzleHypergraph {
    std::string id;
    uint64_t value_limit = 0;
    int registers = kDefaultMaxRegs;
    std::vector<uint64_t> starts;
    std::vector<uint64_t> targets;
    std::vector<HyperNode> nodes;
    std::vector<HyperEdge> edges;
    std::vector<std::pair<uint64_t, double>> const_costs;  // (c, w_c)
    // Telemetry
    int rat_pairs_found = 0;
    int smooth_hubs_found = 0;
    int atom_hubs_found = 0;
    int deg2_monomials = 0;
    int deg3_monomials = 0;
    int two_hub_edges = 0;
};

}  // namespace sd2
