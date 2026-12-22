#pragma once

// Clean-room core utilities for Wave 28: TrunkSA-v3 (30b-40b Upper-Scale Midpoint-Hub Scaling Engine).
// Provides: puzzle/program CSV I/O, overflow-safe 128-bit arithmetic, O(1)-clear flat hash tables,
// deterministic 64-bit Miller-Rabin + Pollard-Rho factorization, SSA DAG representation,
// incremental BaseD1 + OverlayD1 (O(|L|) per added value, O(1) rollback), B1 enumeration,
// fast cross-recipe compaction, and strictly verified <=48-register scheduling.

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

namespace tsa3 {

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

inline uint64_t abs_diff(uint64_t a, uint64_t b) noexcept {
    return a >= b ? (a - b) : (b - a);
}

inline int bit_len(uint64_t x) noexcept {
    return x == 0 ? 0 : (64 - std::countl_zero(x));
}

inline double log2_p1(uint64_t x) noexcept {
    return std::log2(static_cast<double>(x) + 1.0);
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
    size_t count = 0;
    uint32_t cur_gen = 1;

    explicit GenU64Map(size_t cap_pow2 = 4096) { resize_pow2(cap_pow2); }

    void resize_pow2(size_t cap_pow2) {
        size_t cap = 64;
        while (cap < cap_pow2) cap <<= 1;
        keys.assign(cap, 0ULL);
        vals.assign(cap, -1);
        stamps.assign(cap, 0U);
        mask = cap - 1;
        count = 0;
        cur_gen = 1;
    }

    void rehash_grow() {
        const size_t old_cap = keys.size();
        const size_t new_cap = (old_cap < 64) ? 64 : (old_cap << 1);
        const size_t new_mask = new_cap - 1;
        std::vector<uint64_t> nk(new_cap, 0ULL);
        std::vector<int32_t> nv(new_cap, -1);
        std::vector<uint32_t> ns(new_cap, 0U);
        for (size_t i = 0; i < old_cap; ++i) {
            if (stamps[i] != cur_gen) continue;
            uint64_t k = keys[i];
            size_t idx = static_cast<size_t>(splitmix64(k)) & new_mask;
            while (ns[idx] == 1U) idx = (idx + 1) & new_mask;
            ns[idx] = 1U;
            nk[idx] = k;
            nv[idx] = vals[i];
        }
        keys.swap(nk);
        vals.swap(nv);
        stamps.swap(ns);
        mask = new_mask;
        cur_gen = 1;
    }

    void clear(size_t expected = 0) {
        if (expected > 0 && expected * 3 > keys.size()) {
            size_t cap = keys.size();
            while (cap < expected * 4) cap <<= 1;
            resize_pow2(cap);
            return;
        }
        count = 0;
        ++cur_gen;
        if (cur_gen == 0) {
            std::fill(stamps.begin(), stamps.end(), 0U);
            cur_gen = 1;
        }
    }

    bool insert_if_absent(uint64_t k, int32_t v) {
        if (k == 0ULL) return false;
        if ((count + 1) * 2 >= keys.size()) rehash_grow();
        size_t idx = static_cast<size_t>(splitmix64(k)) & mask;
        while (stamps[idx] == cur_gen) {
            if (keys[idx] == k) return false;
            idx = (idx + 1) & mask;
        }
        stamps[idx] = cur_gen;
        keys[idx] = k;
        vals[idx] = v;
        ++count;
        return true;
    }

    void insert_or_assign(uint64_t k, int32_t v) {
        if (k == 0ULL) return;
        if ((count + 1) * 2 >= keys.size()) rehash_grow();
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
        ++count;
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
// Deterministic 64-bit Miller-Rabin + Pollard-Rho + Divisor Enumeration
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
    static constexpr uint64_t bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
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

inline uint64_t pollard_rho(uint64_t n) noexcept {
    if ((n & 1ULL) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (uint64_t c = 1; c < 64; ++c) {
        uint64_t x = 2, y = 2, d = 1;
        auto f = [&](uint64_t v) { return (mul_mod_u64(v, v, n) + c) % n; };
        int iter = 0;
        while (d == 1 && iter < 4096) {
            x = f(x);
            y = f(f(y));
            d = std::gcd(abs_diff(x, y), n);
            ++iter;
        }
        if (d > 1 && d < n) return d;
    }
    return n;
}

inline void factorize_rec(uint64_t n, std::vector<uint64_t>& out) {
    if (n <= 1) return;
    if (is_prime_u64(n)) {
        out.push_back(n);
        return;
    }
    uint64_t d = pollard_rho(n);
    if (d == n) {
        out.push_back(n);
        return;
    }
    factorize_rec(d, out);
    factorize_rec(n / d, out);
}

inline std::vector<uint64_t> enumerate_divisors(uint64_t n, size_t max_divs = 64) {
    std::vector<uint64_t> pf;
    if (n <= 1) return {};
    static constexpr uint64_t sp[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};
    uint64_t rem = n;
    for (uint64_t p : sp) {
        while (rem % p == 0) {
            pf.push_back(p);
            rem /= p;
        }
    }
    if (rem > 1) factorize_rec(rem, pf);
    std::sort(pf.begin(), pf.end());

    std::vector<uint64_t> divs = {1};
    size_t i = 0;
    while (i < pf.size()) {
        size_t j = i;
        while (j < pf.size() && pf[j] == pf[i]) ++j;
        uint64_t p = pf[i];
        size_t cnt = j - i;
        size_t cur_sz = divs.size();
        uint64_t pw = 1;
        for (size_t e = 1; e <= cnt; ++e) {
            pw *= p;
            for (size_t k = 0; k < cur_sz; ++k) {
                if (divs.size() >= max_divs) break;
                divs.push_back(divs[k] * pw);
            }
            if (divs.size() >= max_divs) break;
        }
        i = j;
    }
    std::sort(divs.begin(), divs.end());
    return divs;
}

// ============================================================================
// Puzzle Data & CSV I/O
// ============================================================================

struct PuzzleData {
    std::string id;
    std::vector<uint64_t> starting_values;
    std::vector<uint64_t> targets;
    uint64_t value_limit = 0;
    int registers = 48;

    santa2026::Puzzle to_verifier_puzzle() const {
        santa2026::Puzzle p;
        p.id = id;
        p.starting_values.reserve(starting_values.size());
        for (uint64_t v : starting_values) p.starting_values.push_back(static_cast<int64_t>(v));
        p.targets.reserve(targets.size());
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
            } else if (c != '\r' && c != '\n') {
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

inline std::unordered_map<std::string, PuzzleData> load_puzzles_csv(const std::string& path) {
    std::unordered_map<std::string, PuzzleData> out;
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        std::cerr << "Failed to open puzzles CSV: " << path << "\n";
        return out;
    }
    std::string line;
    if (!std::getline(ifs, line)) return out;
    auto hdr = parse_csv_row(line);
    int c_id = -1, c_sv = -1, c_tg = -1, c_vl = -1, c_reg = -1;
    for (int i = 0; i < static_cast<int>(hdr.size()); ++i) {
        if (hdr[i] == "id") c_id = i;
        else if (hdr[i] == "starting_values") c_sv = i;
        else if (hdr[i] == "targets") c_tg = i;
        else if (hdr[i] == "value_limit") c_vl = i;
        else if (hdr[i] == "registers") c_reg = i;
    }
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (c_id < 0 || c_sv < 0 || c_tg < 0 || c_vl < 0 || c_reg < 0) continue;
        if (static_cast<int>(cols.size()) <= std::max({c_id, c_sv, c_tg, c_vl, c_reg})) continue;
        PuzzleData pz;
        pz.id = cols[c_id];
        pz.starting_values = parse_u64_list(cols[c_sv]);
        pz.targets = parse_u64_list(cols[c_tg]);
        pz.value_limit = std::stoull(cols[c_vl]);
        pz.registers = std::stoi(cols[c_reg]);
        out[pz.id] = std::move(pz);
    }
    return out;
}

inline std::unordered_map<std::string, std::string> load_programs_csv(const std::string& path) {
    std::unordered_map<std::string, std::string> out;
    std::ifstream ifs(path);
    if (!ifs.is_open()) return out;
    std::string line;
    if (!std::getline(ifs, line)) return out;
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
    ofs << "id,program\n";
    for (const auto& pid : ordered_ids) {
        auto it = progs.find(pid);
        if (it == progs.end()) continue;
        ofs << pid << ",\"";
        for (char c : it->second) {
            if (c == '"') ofs << "\"\"";
            else ofs << c;
        }
        ofs << "\"\n";
    }
}

// ============================================================================
// Sorted-Vector Helpers
// ============================================================================

inline bool in_sorted(const std::vector<uint64_t>& sorted, uint64_t x) noexcept {
    auto it = std::lower_bound(sorted.begin(), sorted.end(), x);
    return it != sorted.end() && *it == x;
}

inline uint64_t nearest_diff_sorted(const std::vector<uint64_t>& sorted, uint64_t x) noexcept {
    if (sorted.empty()) return x;
    auto it = std::lower_bound(sorted.begin(), sorted.end(), x);
    uint64_t best = std::numeric_limits<uint64_t>::max();
    if (it != sorted.end()) best = std::min(best, *it - x);
    if (it != sorted.begin()) best = std::min(best, x - *std::prev(it));
    return best;
}

// ============================================================================
// Incremental BaseD1 + OverlayD1 (O(|L|) add, O(1) rollback!)
// ============================================================================

struct D1Entry {
    uint64_t val = 0;
    uint64_t a = 0;
    uint64_t b = 0;
    Op op = Op::Add;
};

struct ChainStep {
    uint64_t val = 0;
    uint64_t a = 0;
    uint64_t b = 0;
    Op op = Op::Add;
};

struct D1Table {
    std::vector<D1Entry> entries;
    GenU64Map val_to_idx;

    D1Table() : val_to_idx(16384) {}

    void build(const std::vector<uint64_t>& live_sorted,
               uint64_t vlim,
               const GenU64Map* exclude_live = nullptr) {
        entries.clear();
        const int m = static_cast<int>(live_sorted.size());
        const size_t est = static_cast<size_t>(m) * static_cast<size_t>(m) * 2 + 128;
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

        bool has_one = (!live_sorted.empty() && live_sorted[0] == 1);
        if (!has_one && m > 0) {
            try_add(1ULL, live_sorted[0], live_sorted[0], Op::Div);
        }

        for (int i = 0; i < m; ++i) {
            const uint64_t x = live_sorted[i];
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
    }

    int32_t find(uint64_t v) const noexcept { return val_to_idx.find(v); }
};

// Two-layer Incremental D1: immutable Base D1Table + fast O(|L|) overlay for added values!
// Zero O(|L|^2) rebuilds during multi-step repair chains or beam rollouts.
struct OverlayD1 {
    const D1Table* base = nullptr;
    uint64_t vlim = 0;
    std::vector<uint64_t> live;     // base live + added values (not necessarily sorted; kept deduplicated)
    GenU64Map live_map;             // value -> 1 if in live (or -2 if forbidden)
    std::vector<D1Entry> delta;     // newly generated 1-op entries from added values
    GenU64Map delta_map;            // value -> index in delta

    OverlayD1() : live_map(512), delta_map(8192) {
        live.reserve(256);
        delta.reserve(4096);
    }

    void reset(const D1Table* base_d1,
               const std::vector<uint64_t>& base_live,
               uint64_t value_limit,
               uint64_t forbid_val = 0) {
        base = base_d1;
        vlim = value_limit;
        live = base_live;
        live_map.clear(base_live.size() + 64);
        for (size_t i = 0; i < live.size(); ++i) {
            live_map.insert_if_absent(live[i], static_cast<int32_t>(i));
        }
        if (forbid_val > 0 && live_map.find(forbid_val) < 0) {
            live_map.insert_if_absent(forbid_val, -2);
        }
        delta.clear();
        delta_map.clear(4096);
    }

    bool has_live(uint64_t v) const noexcept {
        return live_map.find(v) >= 0;
    }

    bool is_forbidden(uint64_t v) const noexcept {
        return live_map.find(v) == -2;
    }

    // Lookup in base U delta in O(1); returns true and fills `out` if v is 1-op reachable (and not already live).
    bool find(uint64_t v, D1Entry& out) const noexcept {
        if (v == 0 || live_map.find(v) != -1) return false;
        if (base) {
            int32_t bi = base->find(v);
            if (bi >= 0) {
                out = base->entries[static_cast<size_t>(bi)];
                return true;
            }
        }
        int32_t di = delta_map.find(v);
        if (di >= 0) {
            out = delta[static_cast<size_t>(di)];
            return true;
        }
        return false;
    }

    bool contains(uint64_t v) const noexcept {
        if (v == 0 || live_map.find(v) != -1) return false;
        if (base && base->find(v) >= 0) return true;
        return delta_map.find(v) >= 0;
    }

    // Incrementally add ONE new value `v` to live and compute ONLY the O(|L|) pairs (v, s)!
    void add_value(uint64_t v) {
        if (v == 0 || v > vlim) return;
        if (live_map.find(v) >= 0) return;
        const int32_t nid = static_cast<int32_t>(live.size());
        live_map.insert_or_assign(v, nid);

        // Grow delta_map if getting dense
        if ((delta.size() + live.size() * 4 + 32) * 3 > delta_map.keys.size()) {
            size_t new_cap = delta_map.keys.size() * 2;
            while (new_cap < (delta.size() + live.size() * 4 + 64) * 4) new_cap <<= 1;
            delta_map.resize_pow2(new_cap);
            for (size_t i = 0; i < delta.size(); ++i) {
                delta_map.insert_if_absent(delta[i].val, static_cast<int32_t>(i));
            }
        }

        auto try_add = [&](uint64_t r, uint64_t a, uint64_t b, Op op) {
            if (r == 0 || r > vlim) return;
            if (live_map.find(r) != -1) return;
            if (base && base->find(r) >= 0) return;
            int32_t idx = static_cast<int32_t>(delta.size());
            if (delta_map.insert_if_absent(r, idx)) {
                delta.push_back(D1Entry{r, a, b, op});
            }
        };

        // Self ops on v
        if (v <= vlim - v) try_add(v + v, v, v, Op::Add);
        if (static_cast<u128>(v) * v <= vlim) try_add(v * v, v, v, Op::Mul);
        if (live_map.find(1ULL) < 0) try_add(1ULL, v, v, Op::Div);

        // Pair ops (v, s) for all existing s in live
        for (uint64_t s : live) {
            if (v <= vlim - s) try_add(v + s, v, s, Op::Add);
            if (v > s) try_add(v - s, v, s, Op::Sub);
            else if (s > v) try_add(s - v, s, v, Op::Sub);
            u128 p = static_cast<u128>(v) * static_cast<u128>(s);
            if (p <= vlim) try_add(static_cast<uint64_t>(p), v, s, Op::Mul);
            if (s > 1 && v >= s && (v % s) == 0) try_add(v / s, v, s, Op::Div);
            if (v > 1 && s > v && (s % v) == 0) try_add(s / v, s, v, Op::Div);
        }

        live.push_back(v);
    }
};

// Enumerate B1(T, L): values u such that T can be computed in 1 op from (u, s) or (u, u) with s in L.
struct B1Entry {
    uint64_t u = 0;
    uint64_t s = 0;
    Op op = Op::Add;
    bool u_is_lhs = true;
    bool self_op = false;
};

inline void build_b1(uint64_t T,
                     const std::vector<uint64_t>& live,
                     uint64_t vlim,
                     std::vector<B1Entry>& out) {
    out.clear();
    out.reserve(live.size() * 3 + 4);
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
    for (uint64_t s : live) {
        if (T > s) out.push_back({T - s, s, Op::Add, true, false});
        if (T <= vlim - s) out.push_back({T + s, s, Op::Sub, true, false});
        if (s > T) out.push_back({s - T, s, Op::Sub, false, false});
        if (s > 1 && (T % s) == 0) out.push_back({T / s, s, Op::Mul, true, false});
        if (s > 1 && static_cast<u128>(T) * s <= vlim) {
            out.push_back({T * s, s, Op::Div, true, false});
        }
        if (s > T && (s % T) == 0) {
            out.push_back({s / T, s, Op::Div, false, false});
        }
    }
}

inline ChainStep make_b1_step(uint64_t T, const B1Entry& be) noexcept {
    uint64_t lhs = be.self_op ? be.u : (be.u_is_lhs ? be.u : be.s);
    uint64_t rhs = be.self_op ? be.u : (be.u_is_lhs ? be.s : be.u);
    return ChainStep{T, lhs, rhs, be.op};
}

// ============================================================================
// SSA Value-DAG Representation, Compaction, Scheduling, and Verification
// ============================================================================

struct DagNode {
    uint64_t val = 0;
    int a = -1;
    int b = -1;
    Op op = Op::Add;
    bool is_start = false;
    bool is_target = false;
};

struct SsaDag {
    std::vector<DagNode> nodes;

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

inline uint64_t dag_val_hash(const SsaDag& dag) noexcept {
    uint64_t h = splitmix64(dag.nodes.size() ^ 0x243f6a8885a308d3ULL);
    for (const auto& nd : dag.nodes) h ^= splitmix64(nd.val);
    return h;
}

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

inline bool append_steps_to_dag(const PuzzleData& pz,
                                const SsaDag& base,
                                const std::vector<ChainStep>& steps,
                                SsaDag& out) {
    out = base;
    std::unordered_set<uint64_t> tset(pz.targets.begin(), pz.targets.end());
    std::unordered_map<uint64_t, int> v2id;
    v2id.reserve(base.nodes.size() * 2 + steps.size() * 2 + 16);
    for (int i = 0; i < static_cast<int>(out.nodes.size()); ++i) {
        v2id[out.nodes[i].val] = i;
    }
    for (const auto& s : steps) {
        if (v2id.find(s.val) != v2id.end()) continue;
        auto ita = v2id.find(s.a);
        auto itb = v2id.find(s.b);
        if (ita == v2id.end() || itb == v2id.end()) return false;
        uint64_t chk = 0;
        if (!eval_op(s.op, s.a, s.b, pz.value_limit, chk) || chk != s.val) return false;
        int id = static_cast<int>(out.nodes.size());
        v2id[s.val] = id;
        out.nodes.push_back(DagNode{s.val, ita->second, itb->second, s.op, false, tset.count(s.val) > 0});
    }
    out.prune_dead();
    return out.covers_all_targets(pz);
}

// Fast O(N * |L|) single-node cross-recipe elimination (checks topological rewiring in-place!).
// Much faster than rebuilding full ValueGraph N times on 40b DAGs (N=190).
inline bool fast_compact_dag_topological(const PuzzleData& pz, SsaDag& dag, int max_passes = 3) {
    dag.prune_dead();
    bool any_improved = false;
    std::vector<B1Entry> b1;
    GenU64Map alive_map(512);
    std::vector<uint64_t> alive_vals;

    for (int pass = 0; pass < max_passes; ++pass) {
        bool changed = false;
        const int N = static_cast<int>(dag.nodes.size());
        auto fo = dag.compute_fanout();
        for (int u = N - 1; u >= 0; --u) {
            if (dag.nodes[u].is_start || dag.nodes[u].is_target) continue;
            if (fo[u] > 5) continue;  // high-fanout hubs rarely vanish via 1-op rewire

            // Try removing node u and rewiring every direct consumer of u using nodes before it!
            alive_vals.clear();
            alive_map.clear(static_cast<size_t>(N) + 8);
            std::vector<int> old_to_new(static_cast<size_t>(N), -1);
            SsaDag cand;
            cand.nodes.reserve(static_cast<size_t>(N));
            bool ok = true;

            for (int i = 0; i < N; ++i) {
                if (i == u) continue;
                const auto& nd = dag.nodes[i];
                if (nd.is_start) {
                    int nid = static_cast<int>(cand.nodes.size());
                    old_to_new[i] = nid;
                    cand.nodes.push_back(nd);
                    alive_vals.push_back(nd.val);
                    alive_map.insert_or_assign(nd.val, nid);
                    continue;
                }
                if (nd.a != u && nd.b != u) {
                    int nid = static_cast<int>(cand.nodes.size());
                    old_to_new[i] = nid;
                    DagNode copy = nd;
                    copy.a = old_to_new[nd.a];
                    copy.b = old_to_new[nd.b];
                    cand.nodes.push_back(copy);
                    alive_vals.push_back(copy.val);
                    alive_map.insert_or_assign(copy.val, nid);
                } else {
                    // Must rewire nd.val from alive_vals!
                    bool rewired = false;
                    build_b1(nd.val, alive_vals, pz.value_limit, b1);
                    for (const auto& be : b1) {
                        int32_t id_u = alive_map.find(be.u);
                        if (id_u < 0) continue;
                        int32_t id_s = be.self_op ? id_u : alive_map.find(be.s);
                        if (id_s < 0) continue;
                        int lhs = be.self_op ? id_u : (be.u_is_lhs ? id_u : id_s);
                        int rhs = be.self_op ? id_u : (be.u_is_lhs ? id_s : id_u);
                        uint64_t chk = 0;
                        if (eval_op(be.op, cand.nodes[lhs].val, cand.nodes[rhs].val, pz.value_limit, chk) &&
                            chk == nd.val) {
                            int nid = static_cast<int>(cand.nodes.size());
                            old_to_new[i] = nid;
                            DagNode copy = nd;
                            copy.a = lhs;
                            copy.b = rhs;
                            copy.op = be.op;
                            cand.nodes.push_back(copy);
                            alive_vals.push_back(copy.val);
                            alive_map.insert_or_assign(copy.val, nid);
                            rewired = true;
                            break;
                        }
                    }
                    if (!rewired) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                cand.prune_dead();
                if (cand.covers_all_targets(pz) && cand.num_ops() < dag.num_ops()) {
                    dag = std::move(cand);
                    any_improved = true;
                    changed = true;
                    break;
                }
            }
        }
        if (!changed) break;
    }
    return any_improved;
}

// Full cross-recipe ValueGraph compaction (used on best/cold seeds, bounded for large DAGs).
inline bool compact_ssa_dag_cross_recipes(const PuzzleData& pz, SsaDag& dag) {
    bool improved = fast_compact_dag_topological(pz, dag, 6);
    if (dag.num_ops() > 130) return improved;  // keep fast on huge 40b DAGs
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
                                                uint64_t seed = 1,
                                                int max_remat = 0) {
    ScheduledProgram out;
    auto spec = pz.to_sched_spec();
    reg_sched::ScheduleOptions opts;
    opts.mode = thorough ? reg_sched::Mode::Thorough : reg_sched::Mode::Fast;
    opts.target_registers = pz.registers;
    opts.early_stop_at_target = !thorough;
    opts.allow_cross_recipes = true;
    opts.prune_dead_nodes = true;
    opts.max_recomputations = max_remat;
    opts.seed = seed;
    opts.verify = true;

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

// Fast greedy register peak check for inner SA loop (O(N^2), <0.05 ms for N<=200).
inline int fast_greedy_peak_regs(const SsaDag& dag) {
    const int N = static_cast<int>(dag.nodes.size());
    if (N <= 48) return N;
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
    ready.reserve(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        if (!dag.nodes[i].is_start && indeg[i] == 0) ready.push_back(i);
    }

    while (!ready.empty()) {
        int best_idx = 0;
        int best_delta = 1000000;
        int best_rem = 1000000;
        for (int ri = 0; ri < static_cast<int>(ready.size()); ++ri) {
            int u = ready[ri];
            int a = dag.nodes[u].a;
            int b = dag.nodes[u].b;
            int freed = 0;
            if (a == b) {
                if (rem_uses[a] == 1) freed = 1;
            } else {
                if (rem_uses[a] == 1) ++freed;
                if (rem_uses[b] == 1) ++freed;
            }
            int adds = (rem_uses[u] > 0) ? 1 : 0;
            int delta = adds - freed;
            if (delta < best_delta || (delta == best_delta && rem_uses[u] < best_rem)) {
                best_delta = delta;
                best_rem = rem_uses[u];
                best_idx = ri;
            }
        }
        int u = ready[best_idx];
        ready[best_idx] = ready.back();
        ready.pop_back();
        done[u] = 1;

        int a = dag.nodes[u].a;
        int b = dag.nodes[u].b;
        int adds = (rem_uses[u] > 0) ? 1 : 0;
        int freed = 0;
        if (a == b) {
            rem_uses[a]--;
            if (rem_uses[a] == 0) freed = 1;
        } else {
            rem_uses[a]--;
            if (rem_uses[a] == 0) ++freed;
            rem_uses[b]--;
            if (rem_uses[b] == 0) ++freed;
        }
        // In-place overwrite allows reusing a dying operand register on the same instruction
        int peak_step = live + ((freed > 0) ? 0 : 1);
        if (peak_step > peak) peak = peak_step;
        live += adds - freed;
        if (live > peak) peak = live;

        for (int c : children[u]) {
            if (--indeg[c] == 0) ready.push_back(c);
        }
    }
    return peak;
}

}  // namespace tsa3
