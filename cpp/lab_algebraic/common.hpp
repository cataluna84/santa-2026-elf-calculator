#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../include/verifier.hpp"
#include "../scheduler/reg_sched.hpp"

namespace lab_alg {

__extension__ using u128 = unsigned __int128;
using Clock = std::chrono::steady_clock;

inline double elapsed_sec(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct SplitMix64Hash {
    size_t operator()(uint64_t x) const noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<size_t>(x ^ (x >> 31));
    }
};

using U64IntMap = std::unordered_map<uint64_t, int, SplitMix64Hash>;
using U64Set = std::unordered_set<uint64_t, SplitMix64Hash>;
template <typename V>
using U64Map = std::unordered_map<uint64_t, V, SplitMix64Hash>;

struct PuzzleData {
    std::string id;
    std::vector<uint64_t> sv;
    std::vector<uint64_t> targets;
    uint64_t vl = 0;
    int registers = 48;

    santa2026::Puzzle to_verifier_puzzle() const {
        santa2026::Puzzle p;
        p.id = id;
        p.value_limit = static_cast<int64_t>(vl);
        p.registers = registers;
        for (uint64_t v : sv) p.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : targets) p.targets.push_back(static_cast<int64_t>(v));
        return p;
    }

    reg_sched::PuzzleSpec to_sched_spec() const {
        reg_sched::PuzzleSpec s;
        s.starting_values = sv;
        s.targets = targets;
        s.value_limit = vl;
        s.num_registers = registers;
        return s;
    }
};

// ============================================================================
// CSV Parsers (puzzles.csv & submission CSV)
// ============================================================================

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
    uint64_t val = 0;
    bool in_num = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') {
            val = val * 10 + static_cast<uint64_t>(c - '0');
            in_num = true;
        } else if (in_num) {
            out.push_back(val);
            val = 0;
            in_num = false;
        }
    }
    if (in_num) out.push_back(val);
    return out;
}

inline std::unordered_map<std::string, PuzzleData> load_puzzles_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open puzzles CSV: " + path);
    std::string header_line;
    if (!std::getline(in, header_line)) throw std::runtime_error("Empty puzzles CSV");
    auto hdr = parse_csv_row(header_line);
    int idx_id = -1, idx_sv = -1, idx_tg = -1, idx_vl = -1, idx_rg = -1;
    for (int i = 0; i < static_cast<int>(hdr.size()); ++i) {
        if (hdr[i] == "id") idx_id = i;
        else if (hdr[i] == "starting_values") idx_sv = i;
        else if (hdr[i] == "targets") idx_tg = i;
        else if (hdr[i] == "value_limit") idx_vl = i;
        else if (hdr[i] == "registers") idx_rg = i;
    }
    if (idx_id < 0 || idx_sv < 0 || idx_tg < 0 || idx_vl < 0 || idx_rg < 0) {
        throw std::runtime_error("Missing required columns in puzzles CSV");
    }
    std::unordered_map<std::string, PuzzleData> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (static_cast<int>(cols.size()) <= std::max({idx_id, idx_sv, idx_tg, idx_vl, idx_rg})) continue;
        PuzzleData p;
        p.id = cols[idx_id];
        p.sv = parse_u64_list(cols[idx_sv]);
        p.targets = parse_u64_list(cols[idx_tg]);
        p.vl = std::stoull(cols[idx_vl]);
        p.registers = std::stoi(cols[idx_rg]);
        out[p.id] = std::move(p);
    }
    return out;
}

inline std::unordered_map<std::string, std::string> load_submission_csv(const std::string& path) {
    std::unordered_map<std::string, std::string> out;
    std::ifstream in(path);
    if (!in) return out;
    std::string line;
    std::getline(in, line); // header
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (cols.size() >= 2 && !cols[0].empty()) {
            out[cols[0]] = cols[1];
        }
    }
    return out;
}

inline std::vector<uint64_t> extract_program_values(const PuzzleData& pz, const std::string& prog_json) {
    std::vector<santa2026::Instruction> prog;
    std::string err;
    if (!santa2026::parse_program_json(prog_json, prog, err)) {
        throw std::runtime_error("Failed to parse head program for " + pz.id + ": " + err);
    }
    std::vector<uint64_t> regs(static_cast<size_t>(pz.registers), 0);
    std::vector<uint64_t> vals;
    U64Set seen;
    for (size_t i = 0; i < pz.sv.size(); ++i) {
        regs[i] = pz.sv[i];
        if (seen.insert(pz.sv[i]).second) vals.push_back(pz.sv[i]);
    }
    for (const auto& inst : prog) {
        uint64_t a = regs[static_cast<size_t>(inst.i)];
        uint64_t b = regs[static_cast<size_t>(inst.j)];
        uint64_t v = 0;
        if (inst.op == '+') v = a + b;
        else if (inst.op == '-') v = a - b;
        else if (inst.op == '*') v = a * b;
        else v = a / b;
        regs[static_cast<size_t>(inst.d)] = v;
        if (seen.insert(v).second) vals.push_back(v);
    }
    return vals;
}

inline std::string serialize_program(const std::vector<reg_sched::Instruction>& prog) {
    std::string s;
    s.reserve(prog.size() * 16 + 4);
    s.push_back('[');
    for (size_t k = 0; k < prog.size(); ++k) {
        if (k > 0) s.push_back(',');
        s.push_back('[');
        s.push_back('"');
        s.push_back(reg_sched::op_to_char(prog[k].op));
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

inline std::vector<santa2026::Instruction> to_verifier_prog(const std::vector<reg_sched::Instruction>& prog) {
    std::vector<santa2026::Instruction> out;
    out.reserve(prog.size());
    for (const auto& ins : prog) {
        santa2026::Instruction vi;
        vi.op = reg_sched::op_to_char(ins.op);
        vi.i = ins.i;
        vi.j = ins.j;
        vi.d = ins.d;
        out.push_back(vi);
    }
    return out;
}

inline bool schedule_and_verify(const PuzzleData& pz,
                                const std::vector<uint64_t>& value_set,
                                std::string& out_prog_json,
                                int& out_len,
                                int& out_peak) {
    auto spec = pz.to_sched_spec();
    reg_sched::ScheduleOptions opts;
    opts.mode = reg_sched::Mode::Fast;
    opts.target_registers = pz.registers;
    opts.early_stop_at_target = true;
    opts.allow_cross_recipes = true;
    opts.prune_dead_nodes = true;
    opts.minimize_peak_strictly = false;
    opts.max_recomputations = 0;
    opts.seed = 20262601ULL;
    opts.verify = true;

    auto res = reg_sched::schedule_value_set(spec, value_set, opts);
    if (!res.feasible || !res.valid_program) {
        opts.mode = reg_sched::Mode::Thorough;
        opts.max_recomputations = 2;
        opts.time_budget_ms = 500.0;
        res = reg_sched::schedule_value_set(spec, value_set, opts);
    }
    if (!res.feasible || !res.valid_program) return false;

    auto vp = pz.to_verifier_puzzle();
    auto vprog = to_verifier_prog(res.program);
    auto vr = santa2026::verify_program(vp, vprog, true);
    if (!vr.valid) return false;

    out_prog_json = serialize_program(res.program);
    out_len = vr.length;
    out_peak = vr.peak_live_regs;
    return true;
}

// ============================================================================
// Overflow-safe Arithmetic Helpers
// ============================================================================

inline bool safe_add(uint64_t a, uint64_t b, uint64_t vl, uint64_t& out) noexcept {
    u128 s = static_cast<u128>(a) + static_cast<u128>(b);
    if (s < 1 || s > static_cast<u128>(vl)) return false;
    out = static_cast<uint64_t>(s);
    return true;
}

inline bool safe_sub(uint64_t a, uint64_t b, uint64_t vl, uint64_t& out) noexcept {
    if (a <= b) return false;
    uint64_t d = a - b;
    if (d < 1 || d > vl) return false;
    out = d;
    return true;
}

inline bool safe_mul(uint64_t a, uint64_t b, uint64_t vl, uint64_t& out) noexcept {
    u128 p = static_cast<u128>(a) * static_cast<u128>(b);
    if (p < 1 || p > static_cast<u128>(vl)) return false;
    out = static_cast<uint64_t>(p);
    return true;
}

inline bool safe_div(uint64_t a, uint64_t b, uint64_t vl, uint64_t& out) noexcept {
    if (b == 0 || (a % b) != 0) return false;
    uint64_t q = a / b;
    if (q < 1 || q > vl) return false;
    out = q;
    return true;
}

// Enumerate all valid results of (a op b) for unordered pair {a, b} (checking both orders for -, /)
template <typename Fn>
inline void for_each_pair_op(uint64_t a, uint64_t b, uint64_t vl, Fn&& fn) {
    uint64_t r = 0;
    if (safe_add(a, b, vl, r)) fn(r, '+');
    if (a > b && safe_sub(a, b, vl, r)) fn(r, '-');
    if (b > a && safe_sub(b, a, vl, r)) fn(r, '-');
    if (safe_mul(a, b, vl, r)) fn(r, '*');
    if (a >= b && safe_div(a, b, vl, r)) fn(r, '/');
    if (b > a && safe_div(b, a, vl, r)) fn(r, '/');
}

// Check if (a, b) can produce target in 1 op
inline bool can_make_in_1_op(uint64_t a, uint64_t b, uint64_t target, uint64_t vl, char* out_op = nullptr) noexcept {
    uint64_t r = 0;
    if (safe_add(a, b, vl, r) && r == target) { if (out_op) *out_op = '+'; return true; }
    if (a > b && safe_sub(a, b, vl, r) && r == target) { if (out_op) *out_op = '-'; return true; }
    if (b > a && safe_sub(b, a, vl, r) && r == target) { if (out_op) *out_op = '-'; return true; }
    if (safe_mul(a, b, vl, r) && r == target) { if (out_op) *out_op = '*'; return true; }
    if (a >= b && safe_div(a, b, vl, r) && r == target) { if (out_op) *out_op = '/'; return true; }
    if (b > a && safe_div(b, a, vl, r) && r == target) { if (out_op) *out_op = '/'; return true; }
    return false;
}

// Given target T and known operand y, call fn(x, op_code) for every x in [1, vl] such that (x op y == T or y op x == T).
template <typename Fn>
inline void for_each_inverse_op(uint64_t T, uint64_t y, uint64_t vl, Fn&& fn) {
    uint64_t x = 0;
    // x + y = T => x = T - y
    if (T > y && safe_sub(T, y, vl, x)) fn(x, '+');
    // x - y = T => x = T + y
    if (safe_add(T, y, vl, x)) fn(x, '-');
    // y - x = T => x = y - T
    if (y > T && safe_sub(y, T, vl, x)) fn(x, '-');
    // x * y = T => x = T / y
    if (safe_div(T, y, vl, x)) fn(x, '*');
    // x / y = T => x = T * y
    if (safe_mul(T, y, vl, x)) fn(x, '/');
    // y / x = T => x = y / T
    if (y >= T && safe_div(y, T, vl, x)) fn(x, '/');
}

// ============================================================================
// Fast Exact 64-bit Factorization Engine (SPF Sieve + Det. Miller-Rabin + Brent Rho)
// ============================================================================

class FactorEngine {
public:
    explicit FactorEngine(uint32_t sieve_limit = 4500000U) : limit_(sieve_limit) {
        spf_.assign(static_cast<size_t>(limit_) + 1, 0);
        for (uint32_t i = 2; i <= limit_; ++i) {
            if (spf_[i] == 0) {
                spf_[i] = i;
                if (static_cast<uint64_t>(i) * i <= limit_) {
                    for (uint32_t j = i * i; j <= limit_; j += i) {
                        if (spf_[j] == 0) spf_[j] = i;
                    }
                }
            }
        }
    }

    static uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t m) noexcept {
        return static_cast<uint64_t>((static_cast<u128>(a) * static_cast<u128>(b)) % m);
    }

    static uint64_t pow_mod(uint64_t base, uint64_t exp, uint64_t mod) noexcept {
        uint64_t res = 1 % mod;
        base %= mod;
        while (exp > 0) {
            if (exp & 1ULL) res = mul_mod(res, base, mod);
            base = mul_mod(base, base, mod);
            exp >>= 1;
        }
        return res;
    }

    static bool is_prime(uint64_t n) noexcept {
        if (n < 2) return false;
        static constexpr uint64_t small_primes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
        for (uint64_t p : small_primes) {
            if (n == p) return true;
            if (n % p == 0) return false;
        }
        uint64_t d = n - 1;
        int s = 0;
        while ((d & 1ULL) == 0) { d >>= 1; ++s; }
        // Deterministic for all 64-bit unsigned integers
        static constexpr uint64_t bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
        for (uint64_t a : bases) {
            if (a % n == 0) continue;
            uint64_t x = pow_mod(a, d, n);
            if (x == 1 || x == n - 1) continue;
            bool composite = true;
            for (int r = 1; r < s; ++r) {
                x = mul_mod(x, x, n);
                if (x == n - 1) { composite = false; break; }
            }
            if (composite) return false;
        }
        return true;
    }

    static uint64_t isqrt_u64(uint64_t n) noexcept {
        uint64_t r = static_cast<uint64_t>(std::sqrt(static_cast<long double>(n)));
        while ((r + 1) <= n / (r + 1)) ++r;
        while (r > 0 && r > n / r) --r;
        return r;
    }

    static uint64_t pollard_brent(uint64_t n) noexcept {
        if ((n & 1ULL) == 0) return 2;
        if (n % 3 == 0) return 3;
        uint64_t rt = isqrt_u64(n);
        if (rt * rt == n) return rt;
        for (uint64_t c = 1; c < 64; ++c) {
            uint64_t y = 2 + c;
            uint64_t m = 128;
            uint64_t g = 1, r = 1, q = 1;
            uint64_t x = y, ys = y;
            auto f = [&](uint64_t v) noexcept { return (mul_mod(v, v, n) + c) % n; };
            bool cycle_fail = false;
            while (g == 1 && r <= (1ULL << 16)) {
                x = y;
                for (uint64_t i = 0; i < r; ++i) y = f(y);
                uint64_t k = 0;
                while (k < r && g == 1) {
                    ys = y;
                    uint64_t lim = std::min(m, r - k);
                    for (uint64_t i = 0; i < lim; ++i) {
                        y = f(y);
                        uint64_t diff = x > y ? (x - y) : (y - x);
                        if (diff == 0) { cycle_fail = true; break; }
                        q = mul_mod(q, diff, n);
                        if (q == 0) { g = n; break; }
                    }
                    if (cycle_fail || g != 1) break;
                    g = std::gcd(q, n);
                    k += m;
                }
                if (cycle_fail) break;
                r <<= 1;
            }
            if (cycle_fail) continue;
            if (g == n) {
                for (int step = 0; step < 256; ++step) {
                    ys = f(ys);
                    uint64_t diff = x > ys ? (x - ys) : (ys - x);
                    g = std::gcd(diff, n);
                    if (g > 1) break;
                }
            }
            if (g > 1 && g < n) return g;
        }
        // Guaranteed deterministic fallback (for <= 36b, sqrt(n) <= 210k -> < 0.5 ms)
        for (uint64_t d = 5; d <= rt; d += 6) {
            if (n % d == 0) return d;
            if (n % (d + 2) == 0) return d + 2;
        }
        return n;
    }

    void factor_raw(uint64_t n, std::vector<uint64_t>& primes) const {
        if (n <= 1) return;
        if (n <= limit_) {
            while (n > 1) {
                uint32_t p = spf_[static_cast<size_t>(n)];
                primes.push_back(p);
                n /= p;
            }
            return;
        }
        // Quick small prime strip
        static constexpr uint32_t tiny[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};
        for (uint32_t p : tiny) {
            while (n % p == 0) {
                primes.push_back(p);
                n /= p;
            }
        }
        if (n <= 1) return;
        if (n <= limit_) { factor_raw(n, primes); return; }
        if (is_prime(n)) { primes.push_back(n); return; }
        uint64_t d = pollard_brent(n);
        if (d == n) { primes.push_back(n); return; }
        factor_raw(d, primes);
        factor_raw(n / d, primes);
    }

    std::vector<std::pair<uint64_t, int>> factor_prime_powers(uint64_t n) const {
        std::vector<uint64_t> ps;
        ps.reserve(16);
        factor_raw(n, ps);
        std::sort(ps.begin(), ps.end());
        std::vector<std::pair<uint64_t, int>> out;
        for (uint64_t p : ps) {
            if (!out.empty() && out.back().first == p) out.back().second++;
            else out.emplace_back(p, 1);
        }
        return out;
    }

    // Enumerate all divisors d of n with min_d <= d <= max_d
    void enumerate_divisors(const std::vector<std::pair<uint64_t, int>>& pp,
                            uint64_t min_d,
                            uint64_t max_d,
                            std::vector<uint64_t>& out) const {
        out.clear();
        auto dfs = [&](auto&& self, size_t idx, uint64_t cur) -> void {
            if (cur > max_d) return;
            if (idx == pp.size()) {
                if (cur >= min_d) out.push_back(cur);
                return;
            }
            uint64_t p = pp[idx].first;
            int e = pp[idx].second;
            uint64_t val = cur;
            for (int k = 0; k <= e; ++k) {
                self(self, idx + 1, val);
                if (k < e) {
                    if (val > max_d / p) break;
                    val *= p;
                }
            }
        };
        dfs(dfs, 0, 1);
    }

    // Enumerate all 2-factor splits n = f1 * f2 with 2 <= f1 <= f2 <= max_f2
    void enumerate_2factors(uint64_t n, uint64_t max_f2,
                            std::vector<std::pair<uint64_t, uint64_t>>& out) const {
        out.clear();
        if (n < 4) return;
        uint64_t root = static_cast<uint64_t>(std::sqrt(static_cast<long double>(n)));
        while ((root + 1) * (root + 1) <= n) ++root;
        while (root * root > n) --root;
        uint64_t min_f1 = std::max<uint64_t>(2, (n + max_f2 - 1) / max_f2);
        if (min_f1 > root) return;
        auto pp = factor_prime_powers(n);
        // Quick prune: if any prime factor > max_f2, impossible!
        for (const auto& kv : pp) {
            if (kv.first > max_f2) return;
        }
        std::vector<uint64_t> divs;
        enumerate_divisors(pp, min_f1, root, divs);
        for (uint64_t f1 : divs) {
            uint64_t f2 = n / f1;
            if (f2 <= max_f2 && f1 <= f2) out.emplace_back(f1, f2);
        }
    }

    // Enumerate all 3-factor splits n = f1 * f2 * f3 with 2 <= f1 <= f2 <= f3 <= max_f3
    void enumerate_3factors(uint64_t n, uint64_t max_f3,
                            std::vector<std::array<uint64_t, 3>>& out,
                            size_t cap = 64) const {
        out.clear();
        if (n < 8) return;
        // Quick check: max_f3^3 >= n
        if (static_cast<u128>(max_f3) * max_f3 * max_f3 < static_cast<u128>(n)) return;
        auto pp = factor_prime_powers(n);
        for (const auto& kv : pp) {
            if (kv.first > max_f3) return;
        }
        std::vector<uint64_t> divs;
        enumerate_divisors(pp, 2, max_f3, divs);
        std::sort(divs.begin(), divs.end());
        for (size_t i = 0; i < divs.size() && out.size() < cap; ++i) {
            uint64_t f1 = divs[i];
            if (static_cast<u128>(f1) * f1 * f1 > static_cast<u128>(n)) break;
            uint64_t rem1 = n / f1;
            if (static_cast<u128>(max_f3) * max_f3 < static_cast<u128>(rem1)) continue;
            for (size_t j = i; j < divs.size() && out.size() < cap; ++j) {
                uint64_t f2 = divs[j];
                if (static_cast<u128>(f2) * f2 > static_cast<u128>(rem1)) break;
                if (rem1 % f2 != 0) continue;
                uint64_t f3 = rem1 / f2;
                if (f3 >= f2 && f3 <= max_f3) {
                    out.push_back({f1, f2, f3});
                }
            }
        }
    }

private:
    uint32_t limit_;
    std::vector<uint32_t> spf_;
};

// ============================================================================
// Candidate Hypergraph Export for HiGHS MILP (milp_cover.py)
// ============================================================================

struct HyperRecipe {
    int v = -1;   // output node id
    int a = -1;   // operand 1 node id (normalized a <= b)
    int b = -1;   // operand 2 node id
    char op = '+';
};

struct HyperGraph {
    std::vector<uint64_t> values;
    std::vector<bool> is_start;
    std::vector<bool> is_target;
    U64IntMap val_to_id;
    std::vector<HyperRecipe> recipes;

    int add_node(uint64_t val, bool start = false, bool target = false) {
        auto it = val_to_id.find(val);
        if (it != val_to_id.end()) {
            if (start) is_start[static_cast<size_t>(it->second)] = true;
            if (target) is_target[static_cast<size_t>(it->second)] = true;
            return it->second;
        }
        int id = static_cast<int>(values.size());
        values.push_back(val);
        is_start.push_back(start);
        is_target.push_back(target);
        val_to_id.emplace(val, id);
        return id;
    }

    // Enumerate ALL valid recipes inside `values` (deduplicated by unordered {a, b} -> v).
    // If max_recipes_per_non_target > 0, keeps ALL recipes for targets and at most that many
    // (preferring smallest operand ids = lowest depth) for each non-target node.
    void build_all_recipes(uint64_t vl, int max_recipes_per_non_target = 24) {
        recipes.clear();
        const int n = static_cast<int>(values.size());
        std::vector<std::vector<HyperRecipe>> per_v(static_cast<size_t>(n));
        // Special zero-dep unit: value 1 via any start / itself
        for (int i = 0; i < n; ++i) {
            uint64_t a = values[static_cast<size_t>(i)];
            for (int j = i; j < n; ++j) {
                uint64_t b = values[static_cast<size_t>(j)];
                char hit_op = 0;
                // Check each op; emit at most once per (v, i, j)
                uint64_t outs[6];
                char ops[6];
                int cnt = 0;
                uint64_t r = 0;
                if (safe_add(a, b, vl, r)) { outs[cnt] = r; ops[cnt++] = '+'; }
                if (a > b && safe_sub(a, b, vl, r)) { outs[cnt] = r; ops[cnt++] = '-'; }
                if (b > a && safe_sub(b, a, vl, r)) { outs[cnt] = r; ops[cnt++] = '-'; }
                if (safe_mul(a, b, vl, r)) { outs[cnt] = r; ops[cnt++] = '*'; }
                if (a >= b && safe_div(a, b, vl, r)) { outs[cnt] = r; ops[cnt++] = '/'; }
                if (b > a && safe_div(b, a, vl, r)) { outs[cnt] = r; ops[cnt++] = '/'; }

                for (int k = 0; k < cnt; ++k) {
                    uint64_t rv = outs[k];
                    // Avoid duplicate same (rv, i, j)
                    bool dup = false;
                    for (int m = 0; m < k; ++m) {
                        if (outs[m] == rv) { dup = true; break; }
                    }
                    if (dup) continue;
                    auto it = val_to_id.find(rv);
                    if (it == val_to_id.end()) continue;
                    int vid = it->second;
                    if (is_start[static_cast<size_t>(vid)]) continue;
                    if (vid == i || vid == j) continue; // trivial self-cycle
                    hit_op = ops[k];
                    per_v[static_cast<size_t>(vid)].push_back({vid, i, j, hit_op});
                }
            }
        }
        // Keep recipes (sorting by max(a,b), min(a,b) so shallowest operands come first)
        for (int v = 0; v < n; ++v) {
            if (is_start[static_cast<size_t>(v)]) continue;
            auto& vec = per_v[static_cast<size_t>(v)];
            std::sort(vec.begin(), vec.end(), [](const HyperRecipe& x, const HyperRecipe& y) {
                int mx = std::max(x.a, x.b), my = std::max(y.a, y.b);
                if (mx != my) return mx < my;
                return std::min(x.a, x.b) < std::min(y.a, y.b);
            });
            if (!is_target[static_cast<size_t>(v)] && max_recipes_per_non_target > 0 &&
                static_cast<int>(vec.size()) > max_recipes_per_non_target) {
                vec.resize(static_cast<size_t>(max_recipes_per_non_target));
            }
            for (const auto& r : vec) recipes.push_back(r);
        }
    }

    void write_to_file(const std::string& path, int upper_bound_ops = -1, int num_priority = 0) const {
        std::ofstream out(path);
        if (!out) throw std::runtime_error("Cannot write hypergraph file: " + path);
        out << values.size() << " " << recipes.size() << " " << upper_bound_ops << " " << num_priority << "\n";
        for (size_t i = 0; i < values.size(); ++i) {
            out << values[i] << " " << (is_start[i] ? 1 : 0) << " " << (is_target[i] ? 1 : 0) << "\n";
        }
        for (const auto& r : recipes) {
            out << r.v << " " << r.a << " " << r.b << " " << r.op << "\n";
        }
    }
};

// ============================================================================
// Standard D0 / D1 / S2 / S3 Forward Builders (Reusable across Exp 1, 2, 3)
// ============================================================================

struct SmallLayers {
    std::vector<uint64_t> d0;
    std::vector<uint64_t> d1;
    std::vector<std::pair<uint64_t, uint64_t>> d1_parents; // (a, b) for each d1
    U64IntMap cost; // 0 for d0, 1 for d1, 2 for s2
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>, SplitMix64Hash> parent;
    std::vector<uint64_t> s2_vals;
    std::vector<uint64_t> d1d1_vals; // values from D1 op D1 (cost 3)
};

inline SmallLayers build_small_layers(const PuzzleData& pz, bool include_d1d1 = true) {
    SmallLayers L;
    L.d0 = pz.sv;
    for (uint64_t v : pz.sv) {
        L.cost[v] = 0;
    }
    // D1
    for (size_t i = 0; i < pz.sv.size(); ++i) {
        for (size_t j = i; j < pz.sv.size(); ++j) {
            uint64_t a = pz.sv[i], b = pz.sv[j];
            for_each_pair_op(a, b, pz.vl, [&](uint64_t r, char) {
                if (L.cost.find(r) == L.cost.end()) {
                    L.cost[r] = 1;
                    L.d1.push_back(r);
                    L.d1_parents.emplace_back(a, b);
                    L.parent[r] = {a, b};
                }
            });
        }
    }
    // S2 = D1 op (D0 union {self})
    for (uint64_t x : L.d1) {
        for (uint64_t y : L.d0) {
            for_each_pair_op(x, y, pz.vl, [&](uint64_t r, char) {
                if (L.cost.find(r) == L.cost.end()) {
                    L.cost[r] = 2;
                    L.s2_vals.push_back(r);
                    L.parent[r] = {x, y};
                }
            });
        }
        for_each_pair_op(x, x, pz.vl, [&](uint64_t r, char) {
            if (L.cost.find(r) == L.cost.end()) {
                L.cost[r] = 2;
                L.s2_vals.push_back(r);
                L.parent[r] = {x, x};
            }
        });
    }
    if (include_d1d1) {
        for (size_t i = 0; i < L.d1.size(); ++i) {
            for (size_t j = i + 1; j < L.d1.size(); ++j) {
                uint64_t a = L.d1[i], b = L.d1[j];
                for_each_pair_op(a, b, pz.vl, [&](uint64_t r, char) {
                    if (L.cost.find(r) == L.cost.end()) {
                        L.cost[r] = 3;
                        L.d1d1_vals.push_back(r);
                        L.parent[r] = {a, b};
                    }
                });
            }
        }
    }
    return L;
}

inline void add_with_ancestors(uint64_t v, const SmallLayers& L, U64Set& out) {
    if (!out.insert(v).second) return;
    auto it = L.parent.find(v);
    if (it != L.parent.end()) {
        add_with_ancestors(it->second.first, L, out);
        add_with_ancestors(it->second.second, L, out);
    }
}

} // namespace lab_alg
