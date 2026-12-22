#pragma once

// Clean-room core utilities for Wave 26 Track A Constructive Lab.
// Provides: puzzle/program CSV I/O, overflow-safe 128-bit arithmetic,
// O(1)-clear flat hash tables, fast 64-bit Pollard-Rho factorization,
// SSA DAG representation, cross-recipe compaction, and exact D1/B1/B2/bilinear MITM.

#include "../include/verifier.hpp"
#include "../scheduler/reg_sched.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lab_c {

__extension__ using u128 = unsigned __int128;
using Clock = std::chrono::steady_clock;

inline double elapsed_sec(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

enum class Op : uint8_t { Add = 0, Sub = 1, Mul = 2, Div = 3 };

inline constexpr char op_char(Op op) noexcept {
    switch (op) {
        case Op::Add: return '+';
        case Op::Sub: return '-';
        case Op::Mul: return '*';
        case Op::Div: return '/';
    }
    return '+';
}

inline constexpr Op char_to_op(char c) noexcept {
    switch (c) {
        case '+': return Op::Add;
        case '-': return Op::Sub;
        case '*': return Op::Mul;
        case '/': return Op::Div;
        default: return Op::Add;
    }
}

inline bool eval_op(Op op, uint64_t a, uint64_t b, uint64_t vlim, uint64_t& out) noexcept {
    if (a == 0 || b == 0 || a > vlim || b > vlim) return false;
    switch (op) {
        case Op::Add: {
            u128 s = static_cast<u128>(a) + static_cast<u128>(b);
            if (s == 0 || s > vlim) return false;
            out = static_cast<uint64_t>(s);
            return true;
        }
        case Op::Sub: {
            if (a <= b) return false;
            out = a - b;
            return out <= vlim;
        }
        case Op::Mul: {
            u128 p = static_cast<u128>(a) * static_cast<u128>(b);
            if (p == 0 || p > vlim) return false;
            out = static_cast<uint64_t>(p);
            return true;
        }
        case Op::Div: {
            if (b == 0 || (a % b) != 0) return false;
            out = a / b;
            return out >= 1 && out <= vlim;
        }
    }
    return false;
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next_u64() noexcept {
        s = splitmix64(s);
        return s;
    }
    double next_double() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    int next_int(int n) noexcept {
        return n <= 1 ? 0 : static_cast<int>(next_u64() % static_cast<uint64_t>(n));
    }
};

// Fast O(1)-clear power-of-2 open-addressed map uint64_t (>0) -> int32_t using generation stamps.
struct GenU64Map {
    std::vector<uint64_t> keys;
    std::vector<int32_t> vals;
    std::vector<uint32_t> stamps;
    size_t mask = 0;
    uint32_t cur_gen = 1;

    explicit GenU64Map(size_t cap_pow2 = 4096) { resize_pow2(cap_pow2); }

    void resize_pow2(size_t cap_pow2) {
        size_t cap = 64;
        while (cap < cap_pow2) cap <<= 1;
        keys.assign(cap, 0ULL);
        vals.assign(cap, -1);
        stamps.assign(cap, 0U);
        mask = cap - 1;
        cur_gen = 1;
    }

    void clear(size_t expected = 0) {
        if (expected > 0 && expected * 3 > keys.size()) {
            size_t cap = keys.size();
            while (cap < expected * 4) cap <<= 1;
            resize_pow2(cap);
            return;
        }
        ++cur_gen;
        if (cur_gen == 0) {
            std::fill(stamps.begin(), stamps.end(), 0U);
            cur_gen = 1;
        }
    }

    // Returns true if newly inserted; false if already present.
    bool insert_if_absent(uint64_t k, int32_t v) noexcept {
        size_t idx = static_cast<size_t>(splitmix64(k)) & mask;
        while (stamps[idx] == cur_gen) {
            if (keys[idx] == k) return false;
            idx = (idx + 1) & mask;
        }
        stamps[idx] = cur_gen;
        keys[idx] = k;
        vals[idx] = v;
        return true;
    }

    void insert_or_assign(uint64_t k, int32_t v) noexcept {
        size_t idx = static_cast<size_t>(splitmix64(k)) & mask;
        while (stamps[idx] == cur_gen) {
            if (keys[idx] == k) {
                vals[idx] = v;
                return;
            }
            idx = (idx + 1) & mask;
        }
        stamps[idx] = cur_gen;
        keys[idx] = k;
        vals[idx] = v;
    }

    int32_t find(uint64_t k) const noexcept {
        if (mask == 0 || k == 0ULL) return -1;
        size_t idx = static_cast<size_t>(splitmix64(k)) & mask;
        while (stamps[idx] == cur_gen) {
            if (keys[idx] == k) return vals[idx];
            idx = (idx + 1) & mask;
        }
        return -1;
    }
};

// ============================================================================
// Fast 64-bit Deterministic Miller-Rabin + Pollard-Rho + Divisor Enumeration
// ============================================================================

inline uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t mod) noexcept {
    return static_cast<uint64_t>((static_cast<u128>(a) * static_cast<u128>(b)) % mod);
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
    // Deterministic bases for all 64-bit unsigned integers
    static constexpr uint64_t bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (uint64_t a : bases) {
        if (a % n == 0) continue;
        uint64_t x = pow_mod_u64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; ++r) {
            x = mul_mod_u64(x, x, n);
            if (x == n - 1) {
                comp = false;
                break;
            }
        }
        if (comp) return false;
    }
    return true;
}

inline uint64_t pollard_rho_one(uint64_t n) noexcept {
    if ((n & 1ULL) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (uint64_t c = 1; c < 64; ++c) {
        auto f = [&](uint64_t x) noexcept {
            return (mul_mod_u64(x, x, n) + c) % n;
        };
        uint64_t x = 2 + c, y = 2 + c, d = 1;
        while (d == 1) {
            x = f(x);
            y = f(f(y));
            uint64_t diff = (x > y) ? (x - y) : (y - x);
            d = std::gcd(diff, n);
        }
        if (d > 1 && d < n) return d;
    }
    return n;
}

inline void factorize_u64_rec(uint64_t n, std::vector<uint64_t>& primes) {
    if (n <= 1) return;
    if (is_prime_u64(n)) {
        primes.push_back(n);
        return;
    }
    uint64_t d = pollard_rho_one(n);
    if (d == n) {
        // Fallback trial division for tiny pathological composites
        for (uint64_t p = 5; p * p <= n; p += 2) {
            if (n % p == 0) {
                d = p;
                break;
            }
        }
        if (d == n) {
            primes.push_back(n);
            return;
        }
    }
    factorize_u64_rec(d, primes);
    factorize_u64_rec(n / d, primes);
}

inline std::vector<uint64_t> enumerate_divisors(uint64_t n, size_t max_divs = 256) {
    if (n == 0) return {};
    if (n == 1) return {1};
    std::vector<uint64_t> pf;
    // Fast small prime stripping
    static constexpr uint64_t sp[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};
    for (uint64_t p : sp) {
        while (n % p == 0) {
            pf.push_back(p);
            n /= p;
        }
    }
    if (n > 1) factorize_u64_rec(n, pf);
    std::sort(pf.begin(), pf.end());

    std::vector<std::pair<uint64_t, int>> pe;
    for (uint64_t p : pf) {
        if (!pe.empty() && pe.back().first == p) pe.back().second++;
        else pe.push_back({p, 1});
    }

    std::vector<uint64_t> divs = {1};
    for (const auto& [p, e] : pe) {
        size_t sz = divs.size();
        uint64_t pk = 1;
        for (int k = 1; k <= e; ++k) {
            pk *= p;
            for (size_t i = 0; i < sz; ++i) {
                if (divs.size() >= max_divs * 2) break;
                divs.push_back(divs[i] * pk);
            }
            if (divs.size() >= max_divs * 2) break;
        }
    }
    std::sort(divs.begin(), divs.end());
    divs.erase(std::unique(divs.begin(), divs.end()), divs.end());
    if (divs.size() > max_divs) {
        // Keep a balanced spread across log-scale (especially near sqrt(n))
        std::vector<uint64_t> keep;
        keep.reserve(max_divs);
        for (size_t i = 0; i < max_divs; ++i) {
            size_t idx = (i * (divs.size() - 1)) / (max_divs - 1);
            keep.push_back(divs[idx]);
        }
        keep.erase(std::unique(keep.begin(), keep.end()), keep.end());
        return keep;
    }
    return divs;
}

inline double log2_p1(uint64_t x) noexcept {
    if (x == 0) return 0.0;
    return std::log2(static_cast<double>(x) + 1.0);
}

inline uint64_t abs_diff(uint64_t a, uint64_t b) noexcept {
    return a >= b ? (a - b) : (b - a);
}

// ============================================================================
// Puzzle & CSV I/O
// ============================================================================

struct PuzzleData {
    std::string id;
    std::vector<uint64_t> starting_values;
    std::vector<uint64_t> targets;  // deduplicated, sorted
    uint64_t value_limit = 0;
    int registers = 48;

    santa2026::Puzzle to_verifier_puzzle() const {
        santa2026::Puzzle p;
        p.id = id;
        for (uint64_t v : starting_values) p.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : targets) p.targets.push_back(static_cast<int64_t>(v));
        p.value_limit = static_cast<int64_t>(value_limit);
        p.registers = registers;
        return p;
    }

    reg_sched::PuzzleSpec to_sched_spec() const {
        reg_sched::PuzzleSpec s;
        s.starting_values = starting_values;
        s.targets = targets;
        s.value_limit = value_limit;
        s.num_registers = registers;
        return s;
    }
};

inline std::vector<std::string> parse_csv_row(const std::string& line) {
    std::vector<std::string> cols;
    std::string cur;
    bool in_q = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (in_q) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    cur.push_back('"');
                    ++i;
                } else {
                    in_q = false;
                }
            } else {
                cur.push_back(c);
            }
        } else {
            if (c == '"') {
                in_q = true;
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

inline std::vector<uint64_t> parse_int_list(const std::string& s) {
    std::vector<uint64_t> out;
    uint64_t cur = 0;
    bool in_num = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') {
            cur = cur * 10 + static_cast<uint64_t>(c - '0');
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

inline std::unordered_map<std::string, PuzzleData> load_puzzles_csv(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open puzzles CSV: " + path);
    std::string header_line;
    std::getline(ifs, header_line);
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
        throw std::runtime_error("Missing required columns in " + path);
    }

    std::unordered_map<std::string, PuzzleData> out;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (static_cast<int>(cols.size()) <= std::max({idx_id, idx_sv, idx_tg, idx_vl, idx_rg})) continue;
        PuzzleData pd;
        pd.id = cols[idx_id];
        pd.starting_values = parse_int_list(cols[idx_sv]);
        pd.targets = parse_int_list(cols[idx_tg]);
        std::sort(pd.targets.begin(), pd.targets.end());
        pd.targets.erase(std::unique(pd.targets.begin(), pd.targets.end()), pd.targets.end());
        pd.value_limit = std::stoull(cols[idx_vl]);
        pd.registers = std::stoi(cols[idx_rg]);
        out[pd.id] = std::move(pd);
    }
    return out;
}

inline std::unordered_map<std::string, std::string> load_programs_csv(const std::string& path) {
    std::unordered_map<std::string, std::string> out;
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open programs CSV: " + path);
    std::string line;
    std::getline(ifs, line);  // header
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (cols.size() >= 2 && !cols[0].empty()) {
            out[cols[0]] = cols[1];
        }
    }
    return out;
}

inline void write_programs_csv(const std::string& path,
                               const std::vector<std::string>& ordered_ids,
                               const std::unordered_map<std::string, std::string>& progs) {
    std::ofstream ofs(path);
    if (!ofs) throw std::runtime_error("Cannot open output CSV: " + path);
    ofs << "id,program\n";
    for (const auto& pid : ordered_ids) {
        auto it = progs.find(pid);
        if (it == progs.end()) continue;
        // Escape quotes for CSV
        ofs << pid << ",\"";
        for (char c : it->second) {
            if (c == '"') ofs << "\"\"";
            else ofs << c;
        }
        ofs << "\"\n";
    }
}

// ============================================================================
// Exact D1, B1, B2, and Bilinear (D1 op D1 = T) Target-Reaching Engine
// ============================================================================

struct D1Entry {
    uint64_t val = 0;
    uint64_t a = 0;
    uint64_t b = 0;
    Op op = Op::Add;
};

struct D1Table {
    std::vector<D1Entry> entries;
    std::vector<uint64_t> sorted_vals;
    GenU64Map val_to_idx;

    D1Table() : val_to_idx(8192) {}

    void build(const std::vector<uint64_t>& live_sorted,
               uint64_t vlim,
               const GenU64Map* exclude_live = nullptr) {
        entries.clear();
        const int m = static_cast<int>(live_sorted.size());
        const size_t est = static_cast<size_t>(m) * static_cast<size_t>(m) * 2 + 64;
        val_to_idx.clear(est);
        entries.reserve(est);

        auto try_add = [&](uint64_t v, uint64_t a, uint64_t b, Op op) {
            if (v == 0 || v > vlim) return;
            if (exclude_live && exclude_live->find(v) >= 0) return;
            int32_t idx = static_cast<int32_t>(entries.size());
            if (val_to_idx.insert_if_absent(v, idx)) {
                entries.push_back(D1Entry{v, a, b, op});
            }
        };

        // Check if 1 is already in live_sorted
        bool has_one = (!live_sorted.empty() && live_sorted[0] == 1);
        if (!has_one && m > 0) {
            try_add(1ULL, live_sorted[0], live_sorted[0], Op::Div);
        }

        for (int i = 0; i < m; ++i) {
            const uint64_t x = live_sorted[i];
            // Self ops: 2x, x^2
            if (x <= vlim - x) try_add(x + x, x, x, Op::Add);
            if (static_cast<u128>(x) * x <= vlim) try_add(x * x, x, x, Op::Mul);

            bool add_ok = true;
            bool mul_ok = true;
            for (int j = i + 1; j < m; ++j) {
                const uint64_t y = live_sorted[j];
                if (add_ok) {
                    if (x <= vlim - y) try_add(x + y, x, y, Op::Add);
                    else add_ok = false;
                }
                // y > x because live_sorted is strictly increasing
                try_add(y - x, y, x, Op::Sub);

                if (mul_ok) {
                    u128 p = static_cast<u128>(x) * static_cast<u128>(y);
                    if (p <= vlim) try_add(static_cast<uint64_t>(p), x, y, Op::Mul);
                    else mul_ok = false;
                }
                if (x > 1 && x <= (y >> 1) && (y % x) == 0) {
                    try_add(y / x, y, x, Op::Div);
                }
            }
        }

        sorted_vals.resize(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) sorted_vals[i] = entries[i].val;
        std::sort(sorted_vals.begin(), sorted_vals.end());
    }

    int32_t find(uint64_t v) const noexcept { return val_to_idx.find(v); }

    uint64_t nearest_diff(uint64_t target) const noexcept {
        if (sorted_vals.empty()) return target;
        auto it = std::lower_bound(sorted_vals.begin(), sorted_vals.end(), target);
        uint64_t best = std::numeric_limits<uint64_t>::max();
        if (it != sorted_vals.end()) best = std::min(best, *it - target);
        if (it != sorted_vals.begin()) best = std::min(best, target - *std::prev(it));
        return best;
    }
};

struct ChainStep {
    uint64_t val = 0;
    uint64_t a = 0;
    uint64_t b = 0;
    Op op = Op::Add;
};

struct TargetChain {
    int length = 0;  // 1, 2, or 3
    std::array<ChainStep, 3> steps{};
};

// Enumerate B1(T, L): values u such that T can be computed in 1 op from (u, s) or (u, u) with s in L.
struct B1Entry {
    uint64_t u = 0;     // required value
    uint64_t s = 0;     // partner in L (or u itself if self_op)
    Op op = Op::Add;    // op producing T: either (u op s) or (s op u)
    bool u_is_lhs = true;
    bool self_op = false;
};

inline void build_b1(uint64_t T,
                     const std::vector<uint64_t>& live_sorted,
                     uint64_t vlim,
                     std::vector<B1Entry>& out) {
    out.clear();
    out.reserve(live_sorted.size() * 3 + 4);
    // Self ops: u + u = T, u * u = T
    if ((T & 1ULL) == 0 && T >= 2) {
        out.push_back({T >> 1, T >> 1, Op::Add, true, true});
    }
    {
        uint64_t rt = static_cast<uint64_t>(std::sqrt(static_cast<long double>(T)));
        while (static_cast<u128>(rt + 1) * (rt + 1) <= T) ++rt;
        while (rt > 0 && static_cast<u128>(rt) * rt > T) --rt;
        if (rt >= 2 && static_cast<u128>(rt) * rt == T) {
            out.push_back({rt, rt, Op::Mul, true, true});
        }
    }
    for (uint64_t s : live_sorted) {
        // u + s = T => u = T - s
        if (T > s) out.push_back({T - s, s, Op::Add, true, false});
        // u - s = T => u = T + s
        if (T <= vlim - s) out.push_back({T + s, s, Op::Sub, true, false});
        // s - u = T => u = s - T
        if (s > T) out.push_back({s - T, s, Op::Sub, false, false});
        // u * s = T => u = T / s
        if (s > 1 && (T % s) == 0) out.push_back({T / s, s, Op::Mul, true, false});
        // u / s = T => u = T * s
        if (s > 1 && static_cast<u128>(T) * s <= vlim) {
            out.push_back({T * s, s, Op::Div, true, false});
        }
        // s / u = T => u = s / T
        if (s > T && (s % T) == 0) {
            out.push_back({s / T, s, Op::Div, false, false});
        }
    }
}

// Find exact 1-op chain for target T from live_sorted / d1.
inline bool find_chain_1op(uint64_t T, const D1Table& d1, TargetChain& out) {
    int32_t idx = d1.find(T);
    if (idx < 0) return false;
    const auto& e = d1.entries[static_cast<size_t>(idx)];
    out.length = 1;
    out.steps[0] = {e.val, e.a, e.b, e.op};
    return true;
}

// Find exact 2-op chain for target T from live_sorted / d1 (returns up to max_hits distinct chains).
inline void find_chains_2op(uint64_t T,
                            const std::vector<uint64_t>& live_sorted,
                            const D1Table& d1,
                            uint64_t vlim,
                            std::vector<TargetChain>& out,
                            int max_hits = 4) {
    std::vector<B1Entry> b1;
    build_b1(T, live_sorted, vlim, b1);
    for (const auto& be : b1) {
        int32_t idx = d1.find(be.u);
        if (idx < 0) continue;
        const auto& e = d1.entries[static_cast<size_t>(idx)];
        TargetChain ch;
        ch.length = 2;
        ch.steps[0] = {e.val, e.a, e.b, e.op};
        uint64_t lhs = be.self_op ? be.u : (be.u_is_lhs ? be.u : be.s);
        uint64_t rhs = be.self_op ? be.u : (be.u_is_lhs ? be.s : be.u);
        ch.steps[1] = {T, lhs, rhs, be.op};
        out.push_back(ch);
        if (static_cast<int>(out.size()) >= max_hits) return;
    }
}

// Find exact 3-op chains for target T:
//   (A) Bilinear: w1 op w2 = T with w1, w2 in D1(L)
//   (B) Sequential B2: v in D1(L), w = v op2 s1, T = w op3 s2 (multiplicative/additive/divisive)
inline void find_chains_3op(uint64_t T,
                            const std::vector<uint64_t>& live_sorted,
                            const D1Table& d1,
                            uint64_t vlim,
                            std::vector<TargetChain>& out,
                            int max_hits = 4) {
    auto push_chain = [&](const TargetChain& ch) -> bool {
        out.push_back(ch);
        return static_cast<int>(out.size()) >= max_hits;
    };

    // (A) Exact bilinear D1 op D1 = T
    for (size_t i = 0; i < d1.entries.size(); ++i) {
        const auto& e1 = d1.entries[i];
        const uint64_t w1 = e1.val;

        // w1 + w2 = T
        if (w1 < T) {
            int32_t j = d1.find(T - w1);
            if (j >= 0 && static_cast<size_t>(j) >= i) {
                const auto& e2 = d1.entries[static_cast<size_t>(j)];
                TargetChain ch;
                if (static_cast<size_t>(j) == i) {
                    ch.length = 2;
                    ch.steps[0] = {e1.val, e1.a, e1.b, e1.op};
                    ch.steps[1] = {T, w1, w1, Op::Add};
                } else {
                    ch.length = 3;
                    ch.steps[0] = {e1.val, e1.a, e1.b, e1.op};
                    ch.steps[1] = {e2.val, e2.a, e2.b, e2.op};
                    ch.steps[2] = {T, w1, e2.val, Op::Add};
                }
                if (push_chain(ch)) return;
            }
        }
        // w1 - w2 = T => w2 = w1 - T
        if (w1 > T) {
            int32_t j = d1.find(w1 - T);
            if (j >= 0) {
                const auto& e2 = d1.entries[static_cast<size_t>(j)];
                TargetChain ch;
                ch.length = 3;
                ch.steps[0] = {e1.val, e1.a, e1.b, e1.op};
                ch.steps[1] = {e2.val, e2.a, e2.b, e2.op};
                ch.steps[2] = {T, w1, e2.val, Op::Sub};
                if (push_chain(ch)) return;
            }
        }
        // w1 * w2 = T
        if (w1 > 1 && (T % w1) == 0) {
            uint64_t w2 = T / w1;
            if (w2 >= w1) {
                int32_t j = d1.find(w2);
                if (j >= 0) {
                    const auto& e2 = d1.entries[static_cast<size_t>(j)];
                    TargetChain ch;
                    if (w2 == w1) {
                        ch.length = 2;
                        ch.steps[0] = {e1.val, e1.a, e1.b, e1.op};
                        ch.steps[1] = {T, w1, w1, Op::Mul};
                    } else {
                        ch.length = 3;
                        ch.steps[0] = {e1.val, e1.a, e1.b, e1.op};
                        ch.steps[1] = {e2.val, e2.a, e2.b, e2.op};
                        ch.steps[2] = {T, w1, e2.val, Op::Mul};
                    }
                    if (push_chain(ch)) return;
                }
            }
        }
        // w1 / w2 = T => w1 = T * w2 (check w1 > T and w1 % T == 0)
        if (w1 > T && (w1 % T) == 0) {
            uint64_t w2 = w1 / T;
            int32_t j = d1.find(w2);
            if (j >= 0) {
                const auto& e2 = d1.entries[static_cast<size_t>(j)];
                TargetChain ch;
                ch.length = 3;
                ch.steps[0] = {e1.val, e1.a, e1.b, e1.op};
                ch.steps[1] = {e2.val, e2.a, e2.b, e2.op};
                ch.steps[2] = {T, w1, e2.val, Op::Div};
                if (push_chain(ch)) return;
            }
        }
    }

    // (B) Sequential B2: T = (v op2 s1) op3 s2 with v in D1(L), s1, s2 in L
    const int m = static_cast<int>(live_sorted.size());
    for (int i = 0; i < m; ++i) {
        const uint64_t s1 = live_sorted[i];
        // Case T = (v * s1) +/- s2, or (s2 - v*s1)
        if (s1 > 1) {
            for (int j = 0; j < m; ++j) {
                const uint64_t s2 = live_sorted[j];
                // w = T - s2, v = w / s1
                if (T > s2) {
                    uint64_t w = T - s2;
                    if (w % s1 == 0) {
                        uint64_t v = w / s1;
                        int32_t k = d1.find(v);
                        if (k >= 0) {
                            const auto& ev = d1.entries[static_cast<size_t>(k)];
                            TargetChain ch;
                            ch.length = 3;
                            ch.steps[0] = {ev.val, ev.a, ev.b, ev.op};
                            ch.steps[1] = {w, v, s1, Op::Mul};
                            ch.steps[2] = {T, w, s2, Op::Add};
                            if (push_chain(ch)) return;
                        }
                    }
                }
                // w = T + s2, v = w / s1
                if (T <= vlim - s2) {
                    uint64_t w = T + s2;
                    if (w % s1 == 0) {
                        uint64_t v = w / s1;
                        int32_t k = d1.find(v);
                        if (k >= 0) {
                            const auto& ev = d1.entries[static_cast<size_t>(k)];
                            TargetChain ch;
                            ch.length = 3;
                            ch.steps[0] = {ev.val, ev.a, ev.b, ev.op};
                            ch.steps[1] = {w, v, s1, Op::Mul};
                            ch.steps[2] = {T, w, s2, Op::Sub};
                            if (push_chain(ch)) return;
                        }
                    }
                }
                // w = T * s2 <= vlim, v = w / s1 (i.e. T = (v * s1) / s2)
                if (s2 > 1 && s1 != s2 && static_cast<u128>(T) * s2 <= vlim) {
                    uint64_t w = T * s2;
                    if (w % s1 == 0) {
                        uint64_t v = w / s1;
                        int32_t k = d1.find(v);
                        if (k >= 0) {
                            const auto& ev = d1.entries[static_cast<size_t>(k)];
                            TargetChain ch;
                            ch.length = 3;
                            ch.steps[0] = {ev.val, ev.a, ev.b, ev.op};
                            ch.steps[1] = {w, v, s1, Op::Mul};
                            ch.steps[2] = {T, w, s2, Op::Div};
                            if (push_chain(ch)) return;
                        }
                    }
                }
            }
            // Case T = (v +/- s2) * s1 when s1 | T
            if (T % s1 == 0) {
                uint64_t w = T / s1;
                for (int j = 0; j < m; ++j) {
                    const uint64_t s2 = live_sorted[j];
                    if (w > s2) {
                        int32_t k = d1.find(w - s2);
                        if (k >= 0) {
                            const auto& ev = d1.entries[static_cast<size_t>(k)];
                            TargetChain ch;
                            ch.length = 3;
                            ch.steps[0] = {ev.val, ev.a, ev.b, ev.op};
                            ch.steps[1] = {w, ev.val, s2, Op::Add};
                            ch.steps[2] = {T, w, s1, Op::Mul};
                            if (push_chain(ch)) return;
                        }
                    }
                    if (w <= vlim - s2) {
                        int32_t k = d1.find(w + s2);
                        if (k >= 0) {
                            const auto& ev = d1.entries[static_cast<size_t>(k)];
                            TargetChain ch;
                            ch.length = 3;
                            ch.steps[0] = {ev.val, ev.a, ev.b, ev.op};
                            ch.steps[1] = {w, ev.val, s2, Op::Sub};
                            ch.steps[2] = {T, w, s1, Op::Mul};
                            if (push_chain(ch)) return;
                        }
                    }
                }
            }
        }
        // Additive B2: T = (v +/- s1) +/- s2 => v = T +/- s1 +/- s2
        for (int j = i; j < m; ++j) {
            const uint64_t s2 = live_sorted[j];
            // T = (v + s1) + s2 => v = T - s1 - s2
            if (T > s1 + s2) {
                uint64_t w = T - s2;
                int32_t k = d1.find(w - s1);
                if (k >= 0) {
                    const auto& ev = d1.entries[static_cast<size_t>(k)];
                    TargetChain ch;
                    ch.length = 3;
                    ch.steps[0] = {ev.val, ev.a, ev.b, ev.op};
                    ch.steps[1] = {w, ev.val, s1, Op::Add};
                    ch.steps[2] = {T, w, s2, Op::Add};
                    if (push_chain(ch)) return;
                }
            }
            // T = (v + s1) - s2 => v = T + s2 - s1
            if (T <= vlim - s2 && T + s2 > s1) {
                uint64_t w = T + s2;
                int32_t k = d1.find(w - s1);
                if (k >= 0) {
                    const auto& ev = d1.entries[static_cast<size_t>(k)];
                    TargetChain ch;
                    ch.length = 3;
                    ch.steps[0] = {ev.val, ev.a, ev.b, ev.op};
                    ch.steps[1] = {w, ev.val, s1, Op::Add};
                    ch.steps[2] = {T, w, s2, Op::Sub};
                    if (push_chain(ch)) return;
                }
            }
            // T = (v - s1) - s2 => v = T + s1 + s2
            if (T <= vlim - s2 && T + s2 <= vlim - s1) {
                uint64_t w = T + s2;
                int32_t k = d1.find(w + s1);
                if (k >= 0) {
                    const auto& ev = d1.entries[static_cast<size_t>(k)];
                    TargetChain ch;
                    ch.length = 3;
                    ch.steps[0] = {ev.val, ev.a, ev.b, ev.op};
                    ch.steps[1] = {w, ev.val, s1, Op::Sub};
                    ch.steps[2] = {T, w, s2, Op::Sub};
                    if (push_chain(ch)) return;
                }
            }
        }
    }
}

// Find exact 4-op chains for target T:
//   (A) Nearest w1 in D1(L) with residual r = |T - w1| in D2(L) (4 ops: w1, vr, r, T)
//   (B) Exact quotient q = (T +/- s) / a in D2(L) for a, s in L (4 ops: vq, q, q*a, T)
inline void find_chains_4op(uint64_t T,
                            const std::vector<uint64_t>& live_sorted,
                            const D1Table& d1,
                            uint64_t vlim,
                            std::vector<TargetChain>& out,
                            int max_hits = 2) {
    // Note: TargetChain holds 3 steps, so we return 4-step chains via std::vector<ChainStep> below!
    (void)T; (void)live_sorted; (void)d1; (void)vlim; (void)out; (void)max_hits;
}

struct TargetChain4 {
    int length = 0;  // 1..4
    std::array<ChainStep, 4> steps{};
};

inline bool find_chain_4op(uint64_t T,
                           const std::vector<uint64_t>& live_sorted,
                           const D1Table& d1,
                           uint64_t vlim,
                           TargetChain4& out) {
    // (A) Check the 10 entries in d1.sorted_vals closest to T: if r = |T - w1| is in D2(L), done in 4 ops!
    if (!d1.sorted_vals.empty()) {
        auto it = std::lower_bound(d1.sorted_vals.begin(), d1.sorted_vals.end(), T);
        size_t pos = static_cast<size_t>(it - d1.sorted_vals.begin());
        size_t lo = (pos > 5) ? (pos - 5) : 0;
        size_t hi = std::min(d1.sorted_vals.size(), pos + 5);
        std::vector<TargetChain> rc;
        for (size_t k = lo; k < hi; ++k) {
            uint64_t w1 = d1.sorted_vals[k];
            uint64_t r = abs_diff(T, w1);
            if (r == 0) continue;
            rc.clear();
            find_chains_2op(r, live_sorted, d1, vlim, rc, 1);
            if (!rc.empty()) {
                int32_t i1 = d1.find(w1);
                if (i1 < 0) continue;
                const auto& e1 = d1.entries[static_cast<size_t>(i1)];
                out.length = 4;
                out.steps[0] = {e1.val, e1.a, e1.b, e1.op};
                out.steps[1] = rc[0].steps[0];
                out.steps[2] = rc[0].steps[1];
                if (w1 < T) out.steps[3] = {T, w1, r, Op::Add};
                else out.steps[3] = {T, w1, r, Op::Sub};
                return true;
            }
        }
    }

    // (B) Check T = q * a +/- s (or exact T = q * a) with q in D2(L), a in L, s in L
    const int m = static_cast<int>(live_sorted.size());
    std::vector<TargetChain> qc;
    for (int i = m - 1; i >= 0; --i) {
        const uint64_t a = live_sorted[i];
        if (a < 2 || a > (T >> 1)) continue;
        // Exact division T = q * a
        if (T % a == 0) {
            uint64_t q = T / a;
            qc.clear();
            find_chains_2op(q, live_sorted, d1, vlim, qc, 1);
            if (!qc.empty()) {
                out.length = 3;
                out.steps[0] = qc[0].steps[0];
                out.steps[1] = qc[0].steps[1];
                out.steps[2] = {T, q, a, Op::Mul};
                return true;
            }
        }
        // T = q * a +/- s
        for (int j = 0; j < m; ++j) {
            const uint64_t s = live_sorted[j];
            if (T > s && (T - s) % a == 0) {
                uint64_t w = T - s;
                uint64_t q = w / a;
                qc.clear();
                find_chains_2op(q, live_sorted, d1, vlim, qc, 1);
                if (!qc.empty()) {
                    out.length = 4;
                    out.steps[0] = qc[0].steps[0];
                    out.steps[1] = qc[0].steps[1];
                    out.steps[2] = {w, q, a, Op::Mul};
                    out.steps[3] = {T, w, s, Op::Add};
                    return true;
                }
            }
            if (T <= vlim - s && (T + s) % a == 0) {
                uint64_t w = T + s;
                uint64_t q = w / a;
                qc.clear();
                find_chains_2op(q, live_sorted, d1, vlim, qc, 1);
                if (!qc.empty()) {
                    out.length = 4;
                    out.steps[0] = qc[0].steps[0];
                    out.steps[1] = qc[0].steps[1];
                    out.steps[2] = {w, q, a, Op::Mul};
                    out.steps[3] = {T, w, s, Op::Sub};
                    return true;
                }
            }
        }
    }
    return false;
}
// ============================================================================
// SSA Value-DAG Representation, Compaction, Scheduling, and Verification
// ============================================================================

struct DagNode {
    uint64_t val = 0;
    int a = -1;  // -1 if start
    int b = -1;  // -1 if start
    Op op = Op::Add;
    bool is_start = false;
    bool is_target = false;
};

struct SsaDag {
    std::vector<DagNode> nodes;  // topologically ordered, unique values

    int num_ops() const noexcept {
        int c = 0;
        for (const auto& n : nodes) if (!n.is_start) ++c;
        return c;
    }

    int find_val(uint64_t v) const noexcept {
        for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
            if (nodes[i].val == v) return i;
        }
        return -1;
    }

    std::vector<int> compute_fanout() const {
        std::vector<int> fo(nodes.size(), 0);
        for (const auto& n : nodes) {
            if (!n.is_start) {
                if (n.a >= 0) fo[static_cast<size_t>(n.a)]++;
                if (n.b >= 0) fo[static_cast<size_t>(n.b)]++;
            }
        }
        return fo;
    }

    // Prune dead non-target nodes (in-place, preserving topological order)
    void prune_dead() {
        const int N = static_cast<int>(nodes.size());
        std::vector<uint8_t> keep(static_cast<size_t>(N), 0);
        for (int i = N - 1; i >= 0; --i) {
            if (nodes[i].is_start || nodes[i].is_target) keep[i] = 1;
            if (keep[i] && !nodes[i].is_start) {
                if (nodes[i].a >= 0) keep[nodes[i].a] = 1;
                if (nodes[i].b >= 0) keep[nodes[i].b] = 1;
            }
        }
        std::vector<int> remap(static_cast<size_t>(N), -1);
        std::vector<DagNode> nn;
        nn.reserve(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) {
            if (!keep[i]) continue;
            remap[i] = static_cast<int>(nn.size());
            DagNode nd = nodes[i];
            if (!nd.is_start) {
                nd.a = remap[nd.a];
                nd.b = remap[nd.b];
            }
            nn.push_back(nd);
        }
        nodes = std::move(nn);
    }

    std::vector<uint64_t> all_values() const {
        std::vector<uint64_t> vs;
        vs.reserve(nodes.size());
        for (const auto& n : nodes) vs.push_back(n.val);
        return vs;
    }

    bool covers_all_targets(const PuzzleData& pz) const {
        for (uint64_t tv : pz.targets) {
            if (find_val(tv) < 0) return false;
        }
        return true;
    }
};

// Build SsaDag from a value set (discovering acyclic recipes via reg_sched::ValueGraph)
inline bool value_set_to_ssa_dag(const PuzzleData& pz,
                                 const std::vector<uint64_t>& vals,
                                 SsaDag& out_dag) {
    auto spec = pz.to_sched_spec();
    reg_sched::ValueGraph vg = reg_sched::build_value_graph(spec, vals, true);
    if (!reg_sched::compute_acyclic_default_recipes(vg)) return false;

    const int N = static_cast<int>(vg.values.size());
    std::vector<int> indeg(static_cast<size_t>(N), 0);
    std::vector<std::vector<int>> adj(static_cast<size_t>(N));
    std::queue<int> q;
    int first_start = -1;
    for (int i = 0; i < N; ++i) {
        if (vg.is_start[i]) {
            if (first_start < 0) first_start = i;
            q.push(i);
        } else {
            int ri = vg.default_recipe[i];
            if (ri == -2) {
                // zero-dep unit: use first_start / first_start
                indeg[i] = 1;
            } else if (ri >= 0) {
                const auto& r = vg.recipes[i][ri];
                adj[r.a].push_back(i);
                indeg[i]++;
                if (r.b != r.a) {
                    adj[r.b].push_back(i);
                    indeg[i]++;
                }
            }
        }
    }
    if (first_start >= 0) {
        for (int i = 0; i < N; ++i) {
            if (!vg.is_start[i] && vg.default_recipe[i] == -2) {
                adj[first_start].push_back(i);
            }
        }
    }

    std::vector<int> topo;
    topo.reserve(static_cast<size_t>(N));
    while (!q.empty()) {
        int u = q.front();
        q.pop();
        topo.push_back(u);
        for (int c : adj[u]) {
            if (--indeg[c] == 0) q.push(c);
        }
    }
    if (static_cast<int>(topo.size()) != N) return false;

    std::vector<int> remap(static_cast<size_t>(N), -1);
    out_dag.nodes.clear();
    out_dag.nodes.reserve(static_cast<size_t>(N));
    for (int u : topo) {
        remap[u] = static_cast<int>(out_dag.nodes.size());
        DagNode nd;
        nd.val = vg.values[u];
        nd.is_start = vg.is_start[u];
        nd.is_target = vg.is_target[u];
        if (!nd.is_start) {
            int ri = vg.default_recipe[u];
            if (ri == -2) {
                nd.a = remap[first_start];
                nd.b = remap[first_start];
                nd.op = Op::Div;
            } else {
                const auto& r = vg.recipes[u][ri];
                nd.a = remap[r.a];
                nd.b = remap[r.b];
                nd.op = static_cast<Op>(static_cast<uint8_t>(r.op));
            }
        }
        out_dag.nodes.push_back(nd);
    }
    out_dag.prune_dead();
    return out_dag.covers_all_targets(pz);
}

// Lift a verified JSON program string into an SsaDag (deduplicated unique values if acyclic).
inline bool program_json_to_ssa_dag(const PuzzleData& pz,
                                    const std::string& prog_json,
                                    SsaDag& out_dag) {
    std::vector<santa2026::Instruction> prog;
    std::string err;
    if (!santa2026::parse_program_json(prog_json, prog, err)) return false;

    std::vector<uint64_t> regs(static_cast<size_t>(pz.registers), 0ULL);
    std::vector<int> reg_node(static_cast<size_t>(pz.registers), -1);
    std::unordered_set<uint64_t> tset(pz.targets.begin(), pz.targets.end());
    std::unordered_map<uint64_t, int> val_to_node;

    out_dag.nodes.clear();
    for (size_t k = 0; k < pz.starting_values.size(); ++k) {
        uint64_t v = pz.starting_values[k];
        auto it = val_to_node.find(v);
        int nid = -1;
        if (it != val_to_node.end()) {
            nid = it->second;
        } else {
            nid = static_cast<int>(out_dag.nodes.size());
            val_to_node[v] = nid;
            out_dag.nodes.push_back(DagNode{v, -1, -1, Op::Add, true, tset.count(v) > 0});
        }
        regs[k] = v;
        reg_node[k] = nid;
    }

    for (const auto& ins : prog) {
        uint64_t a = regs[ins.i];
        uint64_t b = regs[ins.j];
        int na = reg_node[ins.i];
        int nb = reg_node[ins.j];
        uint64_t val = 0;
        Op op = char_to_op(ins.op);
        if (!eval_op(op, a, b, pz.value_limit, val)) return false;
        auto it = val_to_node.find(val);
        int nid = -1;
        if (it != val_to_node.end()) {
            nid = it->second;
        } else {
            nid = static_cast<int>(out_dag.nodes.size());
            val_to_node[val] = nid;
            out_dag.nodes.push_back(DagNode{val, na, nb, op, false, tset.count(val) > 0});
        }
        regs[ins.d] = val;
        reg_node[ins.d] = nid;
    }
    out_dag.prune_dead();
    return out_dag.covers_all_targets(pz);
}

// Eliminate redundant non-target nodes via cross-recipe discovery (always monotone <= ops).
inline bool compact_ssa_dag_cross_recipes(const PuzzleData& pz, SsaDag& dag) {
    dag.prune_dead();
    bool improved = false;
    bool changed = true;
    while (changed) {
        changed = false;
        auto vals = dag.all_values();
        for (int i = static_cast<int>(dag.nodes.size()) - 1; i >= 0; --i) {
            if (dag.nodes[i].is_start || dag.nodes[i].is_target) continue;
            std::vector<uint64_t> sub;
            sub.reserve(vals.size() - 1);
            for (int j = 0; j < static_cast<int>(dag.nodes.size()); ++j) {
                if (j != i) sub.push_back(dag.nodes[j].val);
            }
            SsaDag cand;
            if (value_set_to_ssa_dag(pz, sub, cand) && cand.num_ops() < dag.num_ops()) {
                dag = std::move(cand);
                improved = true;
                changed = true;
                break;
            }
        }
    }
    return improved;
}

// Schedule SsaDag to a strictly verified <= 48-register JSON program.
struct ScheduledProgram {
    bool valid = false;
    int ops = 0;
    int peak_live = 0;
    std::string json;
    santa2026::VerifyResult vr;
};

inline ScheduledProgram schedule_and_verify_dag(const PuzzleData& pz,
                                                const SsaDag& dag,
                                                bool thorough = false,
                                                uint64_t seed = 1) {
    ScheduledProgram out;
    auto spec = pz.to_sched_spec();
    reg_sched::ScheduleOptions opts;
    opts.mode = thorough ? reg_sched::Mode::Thorough : reg_sched::Mode::Fast;
    opts.target_registers = pz.registers;
    opts.early_stop_at_target = !thorough;
    opts.allow_cross_recipes = true;
    opts.prune_dead_nodes = true;
    opts.max_recomputations = 0;
    opts.seed = seed;
    opts.verify = true;

    // First try scheduling the exact FixedDag directly (fast and preserves exact ops)
    reg_sched::FixedDag fd;
    fd.num_nodes = static_cast<int>(dag.nodes.size());
    fd.values.resize(static_cast<size_t>(fd.num_nodes));
    fd.is_start.resize(static_cast<size_t>(fd.num_nodes));
    fd.is_target.resize(static_cast<size_t>(fd.num_nodes));
    fd.pred_a.resize(static_cast<size_t>(fd.num_nodes));
    fd.pred_b.resize(static_cast<size_t>(fd.num_nodes));
    fd.op.resize(static_cast<size_t>(fd.num_nodes));
    fd.any_defined_unit.assign(static_cast<size_t>(fd.num_nodes), false);
    for (int i = 0; i < fd.num_nodes; ++i) {
        fd.values[i] = dag.nodes[i].val;
        fd.is_start[i] = dag.nodes[i].is_start;
        fd.is_target[i] = dag.nodes[i].is_target;
        fd.pred_a[i] = dag.nodes[i].a;
        fd.pred_b[i] = dag.nodes[i].b;
        fd.op[i] = static_cast<reg_sched::Op>(static_cast<uint8_t>(dag.nodes[i].op));
    }
    for (uint64_t sv : pz.starting_values) {
        int id = dag.find_val(sv);
        if (id < 0) return out;
        fd.start_node_ids.push_back(id);
    }

    auto sr = reg_sched::schedule_fixed_dag(spec, fd, opts);
    if (!sr.feasible) {
        // Fallback: allow cross-recipe value-graph scheduling
        auto sr2 = reg_sched::schedule_value_set(spec, dag.all_values(), opts);
        if (sr2.feasible) sr = std::move(sr2);
    }
    if (!sr.feasible) return out;

    std::string js = reg_sched::program_to_json(sr.program);
    auto vpz = pz.to_verifier_puzzle();
    auto vr = santa2026::verify_program_json(vpz, js, true);
    if (!vr.valid) return out;

    out.valid = true;
    out.ops = vr.length;
    out.peak_live = vr.peak_live_regs;
    out.json = std::move(js);
    out.vr = std::move(vr);
    return out;
}

// Fast greedy register peak check for inner SA loop (O(N^2), <0.05 ms for N<=120).
inline int fast_greedy_peak_regs(const SsaDag& dag) {
    const int N = static_cast<int>(dag.nodes.size());
    if (N <= 48) return N;  // trivially <= 48!
    std::vector<int> indeg(static_cast<size_t>(N), 0);
    std::vector<int> rem_uses(static_cast<size_t>(N), 0);
    std::vector<std::vector<int>> children(static_cast<size_t>(N));
    std::vector<uint8_t> done(static_cast<size_t>(N), 0);
    int live = 0;
    for (int i = 0; i < N; ++i) {
        if (dag.nodes[i].is_start) {
            done[i] = 1;
        } else {
            int a = dag.nodes[i].a;
            int b = dag.nodes[i].b;
            children[a].push_back(i);
            rem_uses[a]++;
            indeg[i]++;
            if (b != a) {
                children[b].push_back(i);
                rem_uses[b]++;
                indeg[i]++;
            }
        }
    }
    for (int i = 0; i < N; ++i) {
        if (dag.nodes[i].is_start && rem_uses[i] > 0) ++live;
    }
    int peak = live;
    std::vector<int> ready;
    for (int i = 0; i < N; ++i) {
        if (!dag.nodes[i].is_start && indeg[i] == 0) ready.push_back(i);
    }
    int scheduled = 0;
    int total_ops = dag.num_ops();
    while (!ready.empty()) {
        // Pick ready node minimizing net live-register delta (freeing operands immediately!)
        int best_pos = 0;
        int best_score = 1e9;
        for (int p = 0; p < static_cast<int>(ready.size()); ++p) {
            int u = ready[p];
            int a = dag.nodes[u].a;
            int b = dag.nodes[u].b;
            int freed = (rem_uses[a] == 1 ? 1 : 0) + ((b != a && rem_uses[b] == 1) ? 1 : 0);
            int added = (rem_uses[u] > 0 ? 1 : 0);
            int sc = (added - freed) * 100 - static_cast<int>(children[u].size());
            if (sc < best_score) {
                best_score = sc;
                best_pos = p;
            }
        }
        int u = ready[best_pos];
        ready[best_pos] = ready.back();
        ready.pop_back();
        done[u] = 1;
        ++scheduled;

        int a = dag.nodes[u].a;
        int b = dag.nodes[u].b;
        int freed = 0;
        if (--rem_uses[a] == 0) ++freed;
        if (b != a && --rem_uses[b] == 0) ++freed;
        // Write peak: if freed==0, we need live + 1 slots; if freed>=1, destination can alias dying operand!
        int step_need = live + (freed == 0 ? 1 : 0);
        if (step_need > peak) peak = step_need;
        live = live - freed + (rem_uses[u] > 0 ? 1 : 0);
        if (live > peak) peak = live;

        for (int c : children[u]) {
            if (--indeg[c] == 0) ready.push_back(c);
        }
    }
    return (scheduled == total_ops) ? peak : 999;
}

}  // namespace lab_c
