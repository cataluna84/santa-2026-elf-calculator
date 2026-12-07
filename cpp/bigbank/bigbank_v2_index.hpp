#pragma once

// BigBank-v2.1 Index & Multi-Engine Target Synthesizer (100% clean-room C++20).
// High-throughput, cache-friendly, strictly ceiling-verified engine:
//   1. Compact 16-byte TableEntry (val, 64-bit recipe) covering B (0), S1 (1),
//      D2 = {S1 op B, S1+S1, S1*S1} (2), and Ext3 = {D2 op B, S1 op S1} (3).
//   2. Dual sorted + open-addressed hash tables:
//        - Core (fast SA, ~3-5ms): sorted_u2 + u2_map + bs1_map + b_map
//        - Full (~35-55ms):        sorted_ext (~1.0M-1.4M, scale-focused LSD radix sorted) + ext_map (O(1) 3-op!)
//   3. 2-Level Sorted-(D2+Ext3) Quotient-Residual synthesizer:
//        - T = x * y +- R (y in B, S1; x in sorted_u2, sorted_ext)
//        - T = u +- R (u in sorted_ext direct neighbor!)
//        - Symmetric D2 * D2 +- R MITM
//        - Level-2 closeout: R in U2/Ext3/D3, R = u +- w, R = u * v +- r2 (O(1) hash inner loop!)
//   4. 2-Level Horner / Dynamic-Radix synthesizer (T = q * z +- r -> solve_subvalue(q))
//   5. Exact-Division Multiples (T' = d * T <= limit for d in B, S1 -> solve T' then / d)
//   6. Backward B/S1-divmod beam search + guaranteed ceiling-safe fallback.

#include "../include/verifier.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace bbv2 {

inline constexpr int kInfCost = 1000000;

inline uint64_t splitmix64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

enum class MethodTag : uint8_t {
    None = 0,
    Direct = 1,
    SortedQR1 = 2,
    SortedQR2 = 3,
    Horner2L = 4,
    ExactDiv = 5,
    Beam = 6,
    Chained = 7,
    Fallback = 8
};

inline const char* method_tag_name(MethodTag m) noexcept {
    switch (m) {
        case MethodTag::Direct: return "Direct";
        case MethodTag::SortedQR1: return "SortedQR1";
        case MethodTag::SortedQR2: return "SortedQR2";
        case MethodTag::Horner2L: return "Horner2L";
        case MethodTag::ExactDiv: return "ExactDiv";
        case MethodTag::Beam: return "Beam";
        case MethodTag::Chained: return "Chained";
        case MethodTag::Fallback: return "Fallback";
        default: return "None";
    }
}

inline uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t mod) noexcept {
    return static_cast<uint64_t>((static_cast<__uint128_t>(a) * b) % mod);
}

inline uint64_t pow_mod_u64(uint64_t base, uint64_t exp, uint64_t mod) noexcept {
    uint64_t res = 1;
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
    static constexpr uint64_t kSmallPrimes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : kSmallPrimes) {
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
    static constexpr uint64_t kBases[] = {2ULL, 325ULL, 9375ULL, 28178ULL,
                                          450775ULL, 9780504ULL, 1795265022ULL};
    for (uint64_t a : kBases) {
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

inline uint64_t pollard_rho_u64(uint64_t n) noexcept {
    if ((n & 1ULL) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (uint64_t c = 1; c < 64; ++c) {
        uint64_t y = 2, r = 1, q = 1, g = 1, x = 2, ys = 2;
        auto f = [&](uint64_t v) noexcept -> uint64_t {
            return (mul_mod_u64(v, v, n) + c) % n;
        };
        int iters = 0;
        while (g == 1 && iters < 20000) {
            x = y;
            for (uint64_t i = 0; i < r; ++i) y = f(y);
            uint64_t k = 0;
            while (k < r && g == 1) {
                ys = y;
                const uint64_t lim = std::min<uint64_t>(128, r - k);
                for (uint64_t i = 0; i < lim; ++i) {
                    y = f(y);
                    const uint64_t diff = (x > y) ? (x - y) : (y - x);
                    q = mul_mod_u64(q, diff ? diff : 1ULL, n);
                }
                g = std::gcd(q, n);
                k += lim;
                iters += static_cast<int>(lim);
            }
            r <<= 1;
        }
        if (g == n) {
            do {
                ys = f(ys);
                const uint64_t diff = (x > ys) ? (x - ys) : (ys - x);
                g = std::gcd(diff, n);
            } while (g == 1);
        }
        if (g > 1 && g < n) return g;
    }
    return n;
}

inline void factor_u64_rec(uint64_t n, std::vector<uint64_t>& out, int depth = 0) {
    if (n <= 1 || depth > 64) return;
    if (is_prime_u64(n)) {
        out.push_back(n);
        return;
    }
    uint64_t d = pollard_rho_u64(n);
    if (d == n || d <= 1) {
        out.push_back(n);
        return;
    }
    factor_u64_rec(d, out, depth + 1);
    factor_u64_rec(n / d, out, depth + 1);
}

inline void factor_u64(uint64_t n, std::vector<uint64_t>& primes) {
    primes.clear();
    if (n <= 1) return;
    static constexpr uint64_t kTrial[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97
    };
    for (uint64_t p : kTrial) {
        while (n % p == 0) {
            primes.push_back(p);
            n /= p;
        }
    }
    if (n > 1) factor_u64_rec(n, primes);
    std::sort(primes.begin(), primes.end());
}

// Enumerates proper divisors d of n with 2 <= d and d * d <= n, sorted descending (most balanced first!).
inline void enumerate_divisors_u64(
    uint64_t n,
    std::vector<uint64_t>& divs,
    std::size_t max_divs = 384) {
    divs.clear();
    if (n < 4) return;
    std::vector<uint64_t> primes;
    factor_u64(n, primes);
    if (primes.size() <= 1) return;

    std::vector<std::pair<uint64_t, int>> pe;
    for (uint64_t p : primes) {
        if (!pe.empty() && pe.back().first == p) ++pe.back().second;
        else pe.emplace_back(p, 1);
    }

    std::vector<uint64_t> all = {1ULL};
    all.reserve(std::min<std::size_t>(max_divs * 2 + 16, 4096));
    for (const auto& [p, e] : pe) {
        const std::size_t cur_n = all.size();
        uint64_t pw = 1;
        for (int k = 1; k <= e; ++k) {
            pw *= p;
            for (std::size_t i = 0; i < cur_n; ++i) {
                const __uint128_t prod = static_cast<__uint128_t>(all[i]) * pw;
                if (prod <= n) {
                    all.push_back(static_cast<uint64_t>(prod));
                    if (all.size() >= 4096) break;
                }
            }
            if (all.size() >= 4096) break;
        }
        if (all.size() >= 4096) break;
    }

    for (uint64_t d : all) {
        if (d >= 2 && static_cast<__uint128_t>(d) * d <= static_cast<__uint128_t>(n)) {
            divs.push_back(d);
        }
    }
    std::sort(divs.begin(), divs.end(), std::greater<uint64_t>());
    divs.erase(std::unique(divs.begin(), divs.end()), divs.end());
    if (divs.size() > max_divs) divs.resize(max_divs);
}

struct Bank {
    int n_starts = 0;
    int K = 0;
    uint64_t limit = 0;
    std::array<uint64_t, 48> vals{};
    std::array<santa2026::Instruction, 48> ops{};

    bool validate() const noexcept {
        if (n_starts < 1 || K < n_starts || K > 46 || limit < 1) return false;
        for (int r = 0; r < n_starts; ++r) {
            if (vals[r] < 1 || vals[r] > limit) return false;
        }
        for (int r = n_starts; r < K; ++r) {
            const auto& inst = ops[r];
            if (inst.d != r || inst.i < 0 || inst.i >= r || inst.j < 0 || inst.j >= r) {
                return false;
            }
            const uint64_t a = vals[inst.i];
            const uint64_t b = vals[inst.j];
            __uint128_t res = 0;
            if (inst.op == '+') {
                res = static_cast<__uint128_t>(a) + b;
            } else if (inst.op == '-') {
                if (a <= b) return false;
                res = a - b;
            } else if (inst.op == '*') {
                res = static_cast<__uint128_t>(a) * b;
            } else if (inst.op == '/') {
                if (b == 0 || (a % b) != 0) return false;
                res = a / b;
            } else {
                return false;
            }
            if (res < 1 || res > static_cast<__uint128_t>(limit)) return false;
            if (static_cast<uint64_t>(res) != vals[r]) return false;
        }
        return true;
    }
};

// 64-bit compact recipe encoding for Cost 0..3 values.
inline constexpr uint64_t pack_b(int b_idx) noexcept {
    return (static_cast<uint64_t>(b_idx) << 3);
}
inline constexpr uint64_t pack_s1(int s1_idx) noexcept {
    return 1ULL | (static_cast<uint64_t>(s1_idx) << 3);
}
inline constexpr uint64_t pack_d2_b(int s1_idx, int b_idx, int dir) noexcept {
    return 2ULL | (static_cast<uint64_t>(s1_idx) << 3) |
           (static_cast<uint64_t>(b_idx) << 19) | (static_cast<uint64_t>(dir) << 25);
}
inline constexpr uint64_t pack_d2_self(int s1_idx, bool is_mul) noexcept {
    return 3ULL | (static_cast<uint64_t>(s1_idx) << 3) |
           (static_cast<uint64_t>(is_mul ? 1u : 0u) << 19);
}
inline constexpr uint64_t pack_d3_cat(uint32_t d2_idx, int b_idx, int dir) noexcept {
    return 4ULL | (static_cast<uint64_t>(d2_idx) << 3) |
           (static_cast<uint64_t>(b_idx) << 23) | (static_cast<uint64_t>(dir) << 29);
}
inline constexpr uint64_t pack_s1_op_s1(int sa, int sb, int dir) noexcept {
    return 5ULL | (static_cast<uint64_t>(sa) << 3) |
           (static_cast<uint64_t>(sb) << 19) | (static_cast<uint64_t>(dir) << 35);
}

inline constexpr int rec_kind(uint64_t r) noexcept { return static_cast<int>(r & 7ULL); }
inline constexpr int rec_cost(uint64_t r) noexcept {
    const int k = rec_kind(r);
    if (k == 0) return 0;
    if (k == 1) return 1;
    if (k <= 3) return 2;
    return 3;
}
inline constexpr int rec_scratch(uint64_t r) noexcept {
    const int k = rec_kind(r);
    if (k == 0) return 0;
    if (k == 5) return 2;
    return 1;
}
inline constexpr int rec_b(uint64_t r) noexcept { return static_cast<int>((r >> 3) & 63ULL); }
inline constexpr int rec_s1(uint64_t r) noexcept { return static_cast<int>((r >> 3) & 0xFFFFULL); }
inline constexpr int rec_d2_b(uint64_t r) noexcept { return static_cast<int>((r >> 19) & 63ULL); }
inline constexpr int rec_d2_dir(uint64_t r) noexcept { return static_cast<int>((r >> 25) & 7ULL); }
inline constexpr bool rec_d2_self_mul(uint64_t r) noexcept { return ((r >> 19) & 1ULL) != 0; }
inline constexpr uint32_t rec_d3_d2idx(uint64_t r) noexcept {
    return static_cast<uint32_t>((r >> 3) & 0xFFFFFULL);
}
inline constexpr int rec_d3_b(uint64_t r) noexcept { return static_cast<int>((r >> 23) & 63ULL); }
inline constexpr int rec_d3_dir(uint64_t r) noexcept { return static_cast<int>((r >> 29) & 7ULL); }
inline constexpr int rec_s1s1_a(uint64_t r) noexcept { return static_cast<int>((r >> 3) & 0xFFFFULL); }
inline constexpr int rec_s1s1_b(uint64_t r) noexcept { return static_cast<int>((r >> 19) & 0xFFFFULL); }
inline constexpr int rec_s1s1_dir(uint64_t r) noexcept { return static_cast<int>((r >> 35) & 7ULL); }

struct S1Entry {
    uint64_t val = 0;
    char op = '+';
    uint8_t i = 0;
    uint8_t j = 0;
};

struct TableEntry {
    uint64_t val = 0;
    uint64_t recipe = 0;
};
static_assert(sizeof(TableEntry) == 16, "TableEntry must be 16 bytes");

struct ModEntry {
    uint32_t rem = 0;
    uint32_t idx = 0;
};
static_assert(sizeof(ModEntry) == 8, "ModEntry must be 8 bytes");

inline void radix_sort_mod_entries(std::vector<ModEntry>& a, std::vector<ModEntry>& tmp) {
    const std::size_t n = a.size();
    if (n <= 1) return;
    if (n <= 256) {
        std::sort(a.begin(), a.end(), [](const ModEntry& x, const ModEntry& y) {
            if (x.rem != y.rem) return x.rem < y.rem;
            return x.idx < y.idx;
        });
        return;
    }
    uint32_t max_r = 0;
    for (const auto& e : a) {
        if (e.rem > max_r) max_r = e.rem;
    }
    const int passes = (max_r >= 65536u) ? 2 : 1;
    tmp.resize(n);
    std::vector<uint32_t> cnt(65536);
    ModEntry* src = a.data();
    ModEntry* dst = tmp.data();
    for (int p = 0; p < passes; ++p) {
        const int shift = p * 16;
        std::memset(cnt.data(), 0, cnt.size() * sizeof(uint32_t));
        for (std::size_t i = 0; i < n; ++i) ++cnt[(src[i].rem >> shift) & 0xFFFFu];
        uint32_t sum = 0;
        for (std::size_t b = 0; b < 65536; ++b) {
            uint32_t c = cnt[b];
            cnt[b] = sum;
            sum += c;
        }
        for (std::size_t i = 0; i < n; ++i) {
            dst[cnt[(src[i].rem >> shift) & 0xFFFFu]++] = src[i];
        }
        std::swap(src, dst);
    }
    if (src != a.data()) a.swap(tmp);
}

inline void radix_sort_entries(std::vector<TableEntry>& a, std::vector<TableEntry>& tmp) {
    const std::size_t n = a.size();
    if (n <= 1) return;
    if (n <= 256) {
        std::sort(a.begin(), a.end(), [](const TableEntry& x, const TableEntry& y) {
            return x.val < y.val;
        });
        return;
    }
    uint64_t max_v = 0;
    for (const auto& e : a) {
        if (e.val > max_v) max_v = e.val;
    }
    int passes = 1;
    if (max_v >= (1ULL << 48)) passes = 4;
    else if (max_v >= (1ULL << 32)) passes = 3;
    else if (max_v >= (1ULL << 16)) passes = 2;

    tmp.resize(n);
    std::vector<uint32_t> cnt(65536);

    TableEntry* src = a.data();
    TableEntry* dst = tmp.data();

    for (int p = 0; p < passes; ++p) {
        const int shift = p * 16;
        std::memset(cnt.data(), 0, cnt.size() * sizeof(uint32_t));
        for (std::size_t i = 0; i < n; ++i) {
            ++cnt[(src[i].val >> shift) & 0xFFFFu];
        }
        uint32_t sum = 0;
        for (std::size_t b = 0; b < 65536; ++b) {
            uint32_t c = cnt[b];
            cnt[b] = sum;
            sum += c;
        }
        for (std::size_t i = 0; i < n; ++i) {
            uint32_t bucket = static_cast<uint32_t>((src[i].val >> shift) & 0xFFFFu);
            dst[cnt[bucket]++] = src[i];
        }
        std::swap(src, dst);
    }
    if (src != a.data()) {
        a.swap(tmp);
    }
}

template <std::size_t LogWords>
struct BlockedBloom {
    static constexpr std::size_t kWords = std::size_t{1} << LogWords;
    static constexpr std::size_t kMask = kWords - 1;
    std::vector<uint64_t> words;

    BlockedBloom() : words(kWords, 0ULL) {}

    void clear() noexcept { std::memset(words.data(), 0, words.size() * sizeof(uint64_t)); }

    void add_hash(uint64_t h) noexcept {
        const std::size_t idx = h & kMask;
        const uint64_t m = (uint64_t{1} << ((h >> 20) & 63u)) |
                           (uint64_t{1} << ((h >> 26) & 63u)) |
                           (uint64_t{1} << ((h >> 32) & 63u));
        words[idx] |= m;
    }

    bool might_contain_hash(uint64_t h) const noexcept {
        const std::size_t idx = h & kMask;
        const uint64_t m = (uint64_t{1} << ((h >> 20) & 63u)) |
                           (uint64_t{1} << ((h >> 26) & 63u)) |
                           (uint64_t{1} << ((h >> 32) & 63u));
        return (words[idx] & m) == m;
    }
};

struct StampedMap64 {
    struct Slot {
        uint64_t key = 0;
        uint64_t recipe = 0;
        uint32_t gen = 0;
        uint32_t pad = 0;
    };

    std::vector<Slot> slots;
    std::size_t mask = 0;
    uint32_t cur_gen = 1;
    std::size_t count = 0;

    explicit StampedMap64(std::size_t cap_pow2 = (std::size_t{1} << 20))
        : slots(cap_pow2), mask(cap_pow2 - 1) {}

    void clear() noexcept {
        ++cur_gen;
        if (cur_gen == 0) {
            std::fill(slots.begin(), slots.end(), Slot{});
            cur_gen = 1;
        }
        count = 0;
    }

    void grow() {
        const std::size_t new_cap = slots.size() * 2;
        std::vector<Slot> old = std::move(slots);
        slots.assign(new_cap, Slot{});
        mask = new_cap - 1;
        const uint32_t old_gen = cur_gen;
        cur_gen = 1;
        count = 0;
        for (const auto& s : old) {
            if (s.gen == old_gen) {
                insert_if_absent_hash(s.key, s.recipe, splitmix64(s.key));
            }
        }
    }

    bool insert_if_absent_hash(uint64_t key, uint64_t recipe, uint64_t h) {
        if ((count + 1) * 10 >= slots.size() * 7) {
            grow();
        }
        std::size_t idx = h & mask;
        while (true) {
            Slot& s = slots[idx];
            if (s.gen != cur_gen) {
                s.key = key;
                s.recipe = recipe;
                s.gen = cur_gen;
                ++count;
                return true;
            }
            if (s.key == key) return false;
            idx = (idx + 1) & mask;
        }
    }

    bool find_hash(uint64_t key, uint64_t h, uint64_t& out_recipe) const noexcept {
        std::size_t idx = h & mask;
        while (true) {
            const Slot& s = slots[idx];
            if (s.gen != cur_gen) return false;
            if (s.key == key) {
                out_recipe = s.recipe;
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }
};

struct ExprPlan {
    std::vector<santa2026::Instruction> ops;
    int result_reg = -1;
    int cost = kInfCost;
    bool valid = false;
    MethodTag method = MethodTag::None;
};

struct InvCand {
    uint64_t u;
    char op;
    bool rev;
};

inline int enumerate_inverses(uint64_t y, uint64_t x, uint64_t limit, InvCand out[6]) noexcept {
    int n = 0;
    if (y > x) out[n++] = InvCand{y - x, '+', false};
    if (static_cast<__uint128_t>(y) + x <= static_cast<__uint128_t>(limit)) {
        out[n++] = InvCand{y + x, '-', false};
    }
    if (x > y) out[n++] = InvCand{x - y, '-', true};
    if (x > 1 && (y % x) == 0) {
        uint64_t u = y / x;
        if (u >= 1) out[n++] = InvCand{u, '*', false};
    }
    if (x > 1 && static_cast<__uint128_t>(y) * x <= static_cast<__uint128_t>(limit)) {
        out[n++] = InvCand{y * x, '/', false};
    }
    if (y >= 1 && x > y && (x % y) == 0) {
        uint64_t u = x / y;
        if (u >= 1) out[n++] = InvCand{u, '/', true};
    }
    return n;
}

inline bool check_plan_exec(
    const Bank& bank,
    const std::vector<santa2026::Instruction>& ops,
    int result_reg,
    uint64_t expected_val,
    int num_regs = 48,
    int extra_reg = -1,
    uint64_t extra_val = 0) noexcept {
    if (result_reg < 0 || result_reg >= num_regs) return false;
    std::array<uint64_t, 64> r{};
    std::array<uint8_t, 64> def{};
    for (int i = 0; i < bank.K; ++i) {
        r[i] = bank.vals[i];
        def[i] = 1;
    }
    if (extra_reg >= 0 && extra_reg < num_regs) {
        r[extra_reg] = extra_val;
        def[extra_reg] = 1;
    }
    const __uint128_t L128 = static_cast<__uint128_t>(bank.limit);
    for (const auto& ins : ops) {
        if (ins.i < 0 || ins.i >= num_regs || ins.j < 0 || ins.j >= num_regs ||
            ins.d < 0 || ins.d >= num_regs) {
            return false;
        }
        if (!def[ins.i] || !def[ins.j]) return false;
        const uint64_t a = r[ins.i];
        const uint64_t b = r[ins.j];
        __uint128_t res = 0;
        if (ins.op == '+') {
            res = static_cast<__uint128_t>(a) + b;
        } else if (ins.op == '-') {
            if (a <= b) return false;
            res = a - b;
        } else if (ins.op == '*') {
            res = static_cast<__uint128_t>(a) * b;
        } else if (ins.op == '/') {
            if (b == 0 || (a % b) != 0) return false;
            res = a / b;
        } else {
            return false;
        }
        if (res < 1 || res > L128) return false;
        r[ins.d] = static_cast<uint64_t>(res);
        def[ins.d] = 1;
    }
    return def[result_reg] && r[result_reg] == expected_val;
}

class BigBankV2Index {
public:
    Bank bank{};
    std::vector<S1Entry> s1;          // sorted by val ascending
    std::vector<TableEntry> d2_list;  // cost-2 entries indexed by D3_CAT recipes
    std::vector<TableEntry> sorted_u2;
    std::vector<TableEntry> sorted_ext;
    std::vector<TableEntry> radix_tmp;

    // Precomputed bank-vs-bank remainders b_rem[bi][b2] = bank.vals[b2] % bank.vals[bi]
    std::array<std::array<uint64_t, 48>, 48> b_rem{};
    // Modular inverse tables for O(log N) exact (x +- s1) % b == 0 and (x +- d2) % b == 0!
    std::array<std::vector<ModEntry>, 48> s1_mod_b;
    std::array<uint8_t, 48> has_s1_mod{};
    std::vector<int> d2_mod_banks;
    std::vector<std::vector<ModEntry>> d2_mod_tables;
    std::vector<ModEntry> mod_radix_tmp;

    std::array<std::vector<TableEntry>, 64> u2_buckets;
    std::array<std::size_t, 65> u2_bw_start{};
    std::array<std::size_t, 65> ext_bw_start{};

    BlockedBloom<16> bloom_u2;
    BlockedBloom<18> bloom_ext;
    BlockedBloom<11> bloom_bs1;
    BlockedBloom<6> bloom_b;

    StampedMap64 u2_map;
    StampedMap64 ext_map;
    StampedMap64 bs1_map;
    StampedMap64 b_map;

    uint64_t min_u2 = 0, max_u2 = 0;
    uint64_t min_ext = 0, max_ext = 0;
    uint64_t max_bs1 = 0, max_b = 0;
    int max_u2_bits = 0, max_ext_bits = 0;
    int max_bs1_bits = 0, max_b_bits = 0;
    std::size_t u2_count = 0;
    std::size_t ext_count = 0;
    bool has_ext = false;
    int reg_of_one = -1;

    BigBankV2Index()
        : u2_map(std::size_t{1} << 20),
          ext_map(std::size_t{1} << 21),
          bs1_map(std::size_t{1} << 14),
          b_map(std::size_t{1} << 8) {
        s1.reserve(4500);
        d2_list.reserve(350000);
        sorted_u2.reserve(360000);
        for (auto& bk : u2_buckets) bk.reserve(16384);
    }

    void build_core(const Bank& b) {
        bank = b;
        const uint64_t L = bank.limit;
        const __uint128_t L128 = static_cast<__uint128_t>(L);
        const int K = bank.K;

        s1.clear();
        d2_list.clear();
        sorted_u2.clear();
        sorted_ext.clear();
        has_s1_mod.fill(0);
        for (auto& v : s1_mod_b) v.clear();
        d2_mod_banks.clear();
        d2_mod_tables.clear();
        for (auto& bk : u2_buckets) bk.clear();
        bloom_u2.clear();
        bloom_bs1.clear();
        bloom_b.clear();
        u2_map.clear();
        bs1_map.clear();
        b_map.clear();

        min_u2 = std::numeric_limits<uint64_t>::max();
        max_u2 = 0;
        min_ext = std::numeric_limits<uint64_t>::max();
        max_ext = 0;
        max_bs1 = 0;
        max_b = 0;
        max_u2_bits = 0;
        max_ext_bits = 0;
        max_bs1_bits = 0;
        max_b_bits = 0;
        u2_count = 0;
        ext_count = 0;
        has_ext = false;
        reg_of_one = -1;

        auto add_u2 = [&](uint64_t val, uint64_t rec, bool also_bs1, bool also_b) -> bool {
            const uint64_t h = splitmix64(val);
            if (!u2_map.insert_if_absent_hash(val, rec, h)) return false;
            bloom_u2.add_hash(h);
            const int bw = static_cast<int>(std::bit_width(val));
            if (also_bs1) {
                bs1_map.insert_if_absent_hash(val, rec, h);
                bloom_bs1.add_hash(h);
                if (val > max_bs1) max_bs1 = val;
                if (bw > max_bs1_bits) max_bs1_bits = bw;
            }
            if (also_b) {
                b_map.insert_if_absent_hash(val, rec, h);
                bloom_b.add_hash(h);
            }
            TableEntry te{val, rec};
            u2_buckets[bw].push_back(te);
            if (rec_cost(rec) == 2 && d2_list.size() < 1000000) {
                d2_list.push_back(te);
            }
            if (val < min_u2) min_u2 = val;
            if (val > max_u2) max_u2 = val;
            if (bw > max_u2_bits) max_u2_bits = bw;
            ++u2_count;
            return true;
        };

        for (int i = 0; i < K; ++i) {
            const uint64_t v = bank.vals[i];
            if (v == 1 && reg_of_one < 0) reg_of_one = i;
            if (v > max_b) max_b = v;
            const int bw = static_cast<int>(std::bit_width(v));
            if (bw > max_b_bits) max_b_bits = bw;
            add_u2(v, pack_b(i), true, true);
        }

        std::vector<S1Entry> raw_s1;
        raw_s1.reserve(4096);
        auto try_raw_s1 = [&](uint64_t val, char op, int i, int j) {
            if (val < 1 || val > L) return;
            uint64_t dummy = 0;
            const uint64_t h = splitmix64(val);
            if (bloom_bs1.might_contain_hash(h) && bs1_map.find_hash(val, h, dummy)) return;
            raw_s1.push_back(S1Entry{val, op, static_cast<uint8_t>(i), static_cast<uint8_t>(j)});
        };

        for (int i = 0; i < K; ++i) {
            const uint64_t a = bank.vals[i];
            if (static_cast<__uint128_t>(a) + a <= L128) try_raw_s1(a + a, '+', i, i);
            if (static_cast<__uint128_t>(a) * a <= L128) try_raw_s1(a * a, '*', i, i);
            try_raw_s1(1ULL, '/', i, i);
            for (int j = i + 1; j < K; ++j) {
                const uint64_t c = bank.vals[j];
                if (static_cast<__uint128_t>(a) + c <= L128) try_raw_s1(a + c, '+', i, j);
                if (a > c) {
                    try_raw_s1(a - c, '-', i, j);
                    if (c > 1 && (a % c) == 0) try_raw_s1(a / c, '/', i, j);
                } else if (c > a) {
                    try_raw_s1(c - a, '-', j, i);
                    if (a > 1 && (c % a) == 0) try_raw_s1(c / a, '/', j, i);
                }
                if (static_cast<__uint128_t>(a) * c <= L128) try_raw_s1(a * c, '*', i, j);
            }
        }

        std::sort(raw_s1.begin(), raw_s1.end(),
                  [](const S1Entry& a, const S1Entry& b) { return a.val < b.val; });
        for (const auto& e : raw_s1) {
            if (s1.size() >= 65530) break;
            const int s1_idx = static_cast<int>(s1.size());
            if (add_u2(e.val, pack_s1(s1_idx), true, false)) {
                s1.push_back(e);
            }
        }

        const int n_s1 = static_cast<int>(s1.size());
        for (int si = 0; si < n_s1; ++si) {
            const uint64_t sv = s1[si].val;
            if (static_cast<__uint128_t>(sv) + sv <= L128) {
                add_u2(sv + sv, pack_d2_self(si, false), false, false);
            }
            if (sv > 1 && static_cast<__uint128_t>(sv) * sv <= L128) {
                add_u2(sv * sv, pack_d2_self(si, true), false, false);
            }
            for (int bi = 0; bi < K; ++bi) {
                const uint64_t bv = bank.vals[bi];
                if (static_cast<__uint128_t>(sv) + bv <= L128) {
                    add_u2(sv + bv, pack_d2_b(si, bi, 0), false, false);
                }
                if (sv > bv) {
                    add_u2(sv - bv, pack_d2_b(si, bi, 1), false, false);
                    if (bv > 1 && (sv % bv) == 0) {
                        add_u2(sv / bv, pack_d2_b(si, bi, 4), false, false);
                    }
                } else if (bv > sv) {
                    add_u2(bv - sv, pack_d2_b(si, bi, 2), false, false);
                    if (sv > 1 && (bv % sv) == 0) {
                        add_u2(bv / sv, pack_d2_b(si, bi, 5), false, false);
                    }
                }
                if (sv > 1 && bv > 1 && static_cast<__uint128_t>(sv) * bv <= L128) {
                    add_u2(sv * bv, pack_d2_b(si, bi, 3), false, false);
                }
            }
        }

        sorted_u2.reserve(u2_count);
        u2_bw_start.fill(0);
        for (int bw = 1; bw <= 63; ++bw) {
            u2_bw_start[bw] = sorted_u2.size();
            auto& bk = u2_buckets[bw];
            if (bk.empty()) continue;
            std::sort(bk.begin(), bk.end(),
                      [](const TableEntry& a, const TableEntry& b) { return a.val < b.val; });
            sorted_u2.insert(sorted_u2.end(), bk.begin(), bk.end());
        }
        u2_bw_start[64] = sorted_u2.size();

        // 5. Precompute b_rem[bi][b2] = bank.vals[b2] % bank.vals[bi] (~2 microseconds!)
        for (int bi = 0; bi < K; ++bi) {
            const uint64_t bv = bank.vals[bi];
            if (bv < 2) continue;
            for (int b2 = 0; b2 < K; ++b2) {
                b_rem[bi][b2] = bank.vals[b2] % bv;
            }
        }
    }

    // Scale-focused Extended Sorted-Ext3 Table (~1.0M-1.4M entries, radix-sorted) + O(1) ext_map.
    void build_extended(int target_max_bits, std::size_t max_ext_entries = 1350000) {
        if (has_ext) return;
        const uint64_t L = bank.limit;
        const __uint128_t L128 = static_cast<__uint128_t>(L);
        const int K = bank.K;
        const int n_s1 = static_cast<int>(s1.size());

        std::vector<TableEntry> raw;
        raw.reserve(max_ext_entries + 450000);
        raw.insert(raw.end(), sorted_u2.begin(), sorted_u2.end());

        // Focus Zone 1: direct target & half-width MITM/quotient scale [M/2 - 4 .. M]
        // Focus Zone 2: small/medium residual lookup [1 .. min(30, M)] (zero gap around M/2!)
        const int tgt_lo_bw = std::max(1, target_max_bits / 2 - 4);
        const int tgt_hi_bw = std::min(62, std::max(target_max_bits, 30));
        const int sm_hi_bw = std::min(30, target_max_bits);

        // A. S1 * S1 (cost 3, 2 scratch): prioritize highest target-scale products first (NO stride on top band!)
        const std::size_t s1mul_cap = (max_ext_entries * 45) / 100;
        std::size_t s1mul_added = 0;
        const int top_bw_lo = std::max(1, target_max_bits - 14);
        // Pass 0: top band [target_max_bits - 14 .. target_max_bits] (unstrided up to half of s1mul_cap!)
        for (int i = n_s1 - 1; i >= 0 && s1mul_added < (s1mul_cap * 6) / 10; --i) {
            const uint64_t a = s1[i].val;
            if (a < 2) break;
            const uint64_t min_p = (top_bw_lo <= 1) ? 1ULL : (uint64_t{1} << (top_bw_lo - 1));
            const uint64_t min_b = (min_p + a - 1) / a;
            if (min_b > a) continue;
            const uint64_t max_b = std::min<uint64_t>(a, L / a);
            if (max_b < min_b) continue;
            auto it_lo = std::lower_bound(
                s1.begin(), s1.begin() + i + 1, min_b,
                [](const S1Entry& e, uint64_t v) { return e.val < v; });
            auto it_hi = std::upper_bound(
                it_lo, s1.begin() + i + 1, max_b,
                [](uint64_t v, const S1Entry& e) { return v < e.val; });
            for (auto it = it_hi; it != it_lo && s1mul_added < (s1mul_cap * 6) / 10; ) {
                --it;
                const int j = static_cast<int>(it - s1.begin());
                raw.push_back(TableEntry{a * it->val, pack_s1_op_s1(j, i, 3)});
                ++s1mul_added;
            }
        }
        // Pass 1: remaining S1 * S1 in [tgt_lo_bw..tgt_hi_bw] U [1..sm_hi_bw]
        std::size_t est_pairs = 0;
        for (int i = 0; i < n_s1; ++i) {
            const uint64_t a = s1[i].val;
            if (a < 2) continue;
            const uint64_t lim_b = L / a;
            if (lim_b < a) break;
            auto it = std::upper_bound(
                s1.begin() + i, s1.end(), lim_b,
                [](uint64_t v, const S1Entry& e) { return v < e.val; });
            est_pairs += static_cast<std::size_t>(it - (s1.begin() + i));
        }
        const std::size_t rem_s1 = (s1mul_cap > s1mul_added) ? (s1mul_cap - s1mul_added) : 0;
        const std::size_t s1_stride =
            std::max<std::size_t>(1, est_pairs / std::max<std::size_t>(1, rem_s1));
        std::size_t seen_p = 0;
        for (int i = 0; i < n_s1 && s1mul_added < s1mul_cap; ++i) {
            const uint64_t a = s1[i].val;
            if (a < 2) continue;
            const uint64_t lim_b = L / a;
            if (lim_b < a) break;
            for (int j = i; j < n_s1 && s1mul_added < s1mul_cap; ++j) {
                const uint64_t b = s1[j].val;
                if (b > lim_b) break;
                if (s1_stride > 1 && (++seen_p % s1_stride) != 0) continue;
                const uint64_t p = a * b;
                const int bw = static_cast<int>(std::bit_width(p));
                if ((bw >= tgt_lo_bw && bw <= tgt_hi_bw) || bw <= sm_hi_bw) {
                    raw.push_back(TableEntry{p, pack_s1_op_s1(i, j, 3)});
                    ++s1mul_added;
                }
            }
        }

        // B. D2 * B (cost 3, 1 SCRATCH!) - Prioritize (s1 +- b1) * b2
        const std::size_t d2mul_cap = (max_ext_entries * 38) / 100;
        std::size_t d2mul_added = 0;
        const std::size_t n_d2 = d2_list.size();
        for (int pass = 0; pass < 2 && d2mul_added < d2mul_cap; ++pass) {
            const std::size_t est_d2b =
                (pass == 0 ? (n_d2 * 2) / 3 : n_d2 / 3) * static_cast<std::size_t>(K);
            const std::size_t stride = std::max<std::size_t>(
                1, est_d2b / std::max<std::size_t>(1, (d2mul_cap - d2mul_added) * 2));
            std::size_t seen = 0;
            for (uint32_t di = 0; di < n_d2 && d2mul_added < d2mul_cap; ++di) {
                const uint64_t rec = d2_list[di].recipe;
                const bool is_mul_d2 = (rec_kind(rec) == 2 && rec_d2_dir(rec) == 3);
                if ((pass == 0) == is_mul_d2) continue;
                const uint64_t dv = d2_list[di].val;
                if (dv < 2) continue;
                for (int bi = 0; bi < K && d2mul_added < d2mul_cap; ++bi) {
                    const uint64_t bv = bank.vals[bi];
                    if (bv < 2) continue;
                    if (static_cast<__uint128_t>(dv) * bv > L128) continue;
                    if (stride > 1 && (++seen % stride) != 0) continue;
                    const uint64_t p = dv * bv;
                    const int bw = static_cast<int>(std::bit_width(p));
                    if ((bw >= tgt_lo_bw && bw <= tgt_hi_bw) || bw <= sm_hi_bw) {
                        raw.push_back(TableEntry{p, pack_d3_cat(di, bi, 3)});
                        ++d2mul_added;
                    }
                }
            }
        }

        // C. S1 +- S1 (cost 3, 2 scratch) for dense [1, 2^26] residuals & mid-scale
        const std::size_t s1pm_cap = (max_ext_entries * 18) / 100;
        std::size_t s1pm_added = 0;
        for (int i = 0; i < n_s1 && s1pm_added < s1pm_cap / 2; ++i) {
            const uint64_t a = s1[i].val;
            const int jmax = std::min(n_s1, i + 110);
            for (int j = i + 1; j < jmax && s1pm_added < s1pm_cap / 2; ++j) {
                const uint64_t d = s1[j].val - a;
                if (d == 0) continue;
                if (static_cast<int>(std::bit_width(d)) <= sm_hi_bw) {
                    raw.push_back(TableEntry{d, pack_s1_op_s1(j, i, 1)});
                    ++s1pm_added;
                }
            }
        }
        const int s1_mid_end = static_cast<int>(
            std::upper_bound(s1.begin(), s1.end(), (uint64_t{1} << std::min(34, tgt_hi_bw)),
                             [](uint64_t v, const S1Entry& e) { return v < e.val; }) -
            s1.begin());
        const std::size_t sum_stride = std::max<std::size_t>(
            1, (static_cast<std::size_t>(s1_mid_end) * static_cast<std::size_t>(s1_mid_end) / 2) /
                   std::max<std::size_t>(1, s1pm_cap / 2));
        std::size_t sum_seen = 0;
        for (int i = 0; i < s1_mid_end && s1pm_added < s1pm_cap; ++i) {
            const uint64_t a = s1[i].val;
            for (int j = i + 1; j < s1_mid_end && s1pm_added < s1pm_cap; ++j) {
                if (sum_stride > 1 && (++sum_seen % sum_stride) != 0) continue;
                const __uint128_t s = static_cast<__uint128_t>(a) + s1[j].val;
                if (s > L128) break;
                raw.push_back(TableEntry{static_cast<uint64_t>(s), pack_s1_op_s1(i, j, 0)});
                ++s1pm_added;
            }
        }

        // D. D2 +- B (cost 3, 1 SCRATCH!) in [1, 2^25]
        const std::size_t d2pm_cap = max_ext_entries / 8;
        std::size_t d2pm_added = 0;
        const uint64_t sm_limit = (sm_hi_bw >= 62) ? L : std::min<uint64_t>(L, uint64_t{1} << sm_hi_bw);
        for (uint32_t di = 0; di < n_d2 && d2pm_added < d2pm_cap; ++di) {
            const uint64_t dv = d2_list[di].val;
            if (dv > sm_limit) continue;
            for (int bi = 0; bi < K && d2pm_added < d2pm_cap; ++bi) {
                const uint64_t bv = bank.vals[bi];
                if (bv > sm_limit) continue;
                if (dv + bv <= sm_limit) {
                    raw.push_back(TableEntry{dv + bv, pack_d3_cat(di, bi, 0)});
                    ++d2pm_added;
                }
                if (dv > bv && dv - bv <= sm_limit) {
                    raw.push_back(TableEntry{dv - bv, pack_d3_cat(di, bi, 1)});
                    ++d2pm_added;
                } else if (bv > dv && bv - dv <= sm_limit) {
                    raw.push_back(TableEntry{bv - dv, pack_d3_cat(di, bi, 2)});
                    ++d2pm_added;
                }
            }
        }

        radix_sort_entries(raw, radix_tmp);

        sorted_ext.clear();
        sorted_ext.reserve(std::min(raw.size(), max_ext_entries));
        for (std::size_t i = 0; i < raw.size(); ) {
            TableEntry best_e = raw[i];
            int best_c = rec_cost(best_e.recipe);
            int best_s = rec_scratch(best_e.recipe);
            std::size_t j = i + 1;
            while (j < raw.size() && raw[j].val == best_e.val) {
                const int c = rec_cost(raw[j].recipe);
                const int s = rec_scratch(raw[j].recipe);
                if (c < best_c || (c == best_c && s < best_s)) {
                    best_e = raw[j];
                    best_c = c;
                    best_s = s;
                }
                ++j;
            }
            sorted_ext.push_back(best_e);
            i = j;
        }

        if (sorted_ext.size() > max_ext_entries) {
            std::vector<TableEntry> trimmed;
            trimmed.reserve(max_ext_entries);
            const std::size_t excess_budget = max_ext_entries - std::min(max_ext_entries, u2_count);
            const std::size_t c3_total = sorted_ext.size() - std::min(sorted_ext.size(), u2_count);
            const double keep_prob =
                static_cast<double>(excess_budget) / std::max(1.0, static_cast<double>(c3_total));
            double acc = 0.0;
            for (const auto& e : sorted_ext) {
                if (rec_cost(e.recipe) <= 2) {
                    trimmed.push_back(e);
                } else {
                    acc += keep_prob;
                    if (acc >= 1.0) {
                        acc -= 1.0;
                        trimmed.push_back(e);
                    }
                }
            }
            sorted_ext.swap(trimmed);
        }

        ext_bw_start.fill(sorted_ext.size());
        ext_map.clear();
        bloom_ext.clear();
        ext_count = sorted_ext.size();
        min_ext = sorted_ext.empty() ? 0 : sorted_ext.front().val;
        max_ext = sorted_ext.empty() ? 0 : sorted_ext.back().val;
        max_ext_bits = max_ext > 0 ? static_cast<int>(std::bit_width(max_ext)) : 0;

        int prev_bw = 0;
        std::size_t map_inserted = 0;
        const std::size_t kMapLimit = 1400000;
        for (std::size_t i = 0; i < sorted_ext.size(); ++i) {
            const auto& e = sorted_ext[i];
            const int bw = static_cast<int>(std::bit_width(e.val));
            while (prev_bw < bw) {
                ++prev_bw;
                ext_bw_start[prev_bw] = i;
            }
            if (rec_cost(e.recipe) == 3 && map_inserted < kMapLimit) {
                const uint64_t h = splitmix64(e.val);
                if (ext_map.insert_if_absent_hash(e.val, e.recipe, h)) {
                    bloom_ext.add_hash(h);
                    ++map_inserted;
                }
            }
        }
        while (prev_bw < 64) {
            ++prev_bw;
            ext_bw_start[prev_bw] = sorted_ext.size();
        }

        // Build s1_mod_b[bi] for all bank registers with 3 <= bv <= 2^28 (full mode only!)
        has_s1_mod.fill(0);
        for (int bi = 0; bi < K; ++bi) {
            const uint64_t bv = bank.vals[bi];
            if (bv < 3 || bv > (uint64_t{1} << 28)) continue;
            auto& tbl = s1_mod_b[bi];
            tbl.resize(s1.size());
            for (std::size_t si = 0; si < s1.size(); ++si) {
                tbl[si] = ModEntry{static_cast<uint32_t>(s1[si].val % bv),
                                   static_cast<uint32_t>(si)};
            }
            radix_sort_mod_entries(tbl, mod_radix_tmp);
            has_s1_mod[bi] = 1;
        }

        // Build adaptive d2_mod_tables for top 18 bank registers around M/3 bits!
        d2_mod_banks.clear();
        d2_mod_tables.clear();
        const int ideal_mod_bw = std::clamp(target_max_bits / 3, 9, 21);
        const uint64_t min_mod_v = uint64_t{1} << std::max(6, ideal_mod_bw - 6);
        const uint64_t max_mod_v = uint64_t{1} << std::min(27, ideal_mod_bw + 6);
        std::vector<int> cand_b;
        for (int bi = 0; bi < K; ++bi) {
            const uint64_t bv = bank.vals[bi];
            if (bv >= min_mod_v && bv <= max_mod_v) {
                cand_b.push_back(bi);
            }
        }
        std::sort(cand_b.begin(), cand_b.end(), [&](int a, int b) {
            int ba = static_cast<int>(std::bit_width(bank.vals[a]));
            int bb = static_cast<int>(std::bit_width(bank.vals[b]));
            int da = std::abs(ba - ideal_mod_bw);
            int db = std::abs(bb - ideal_mod_bw);
            if (da != db) return da < db;
            return bank.vals[a] > bank.vals[b];
        });
        const std::size_t n_mod_b = std::min<std::size_t>(cand_b.size(), 18);
        d2_mod_banks.assign(cand_b.begin(), cand_b.begin() + n_mod_b);
        d2_mod_tables.resize(n_mod_b);
        const std::size_t n_d2_mod = d2_list.size();
        for (std::size_t mi = 0; mi < n_mod_b; ++mi) {
            const uint64_t bv = bank.vals[d2_mod_banks[mi]];
            auto& tbl = d2_mod_tables[mi];
            tbl.resize(n_d2_mod);
            for (std::size_t di = 0; di < n_d2_mod; ++di) {
                tbl[di] = ModEntry{static_cast<uint32_t>(d2_list[di].val % bv),
                                   static_cast<uint32_t>(di)};
            }
            radix_sort_mod_entries(tbl, mod_radix_tmp);
        }

        has_ext = true;
    }

    // ---- O(1) Lookups ----
    bool find_b(uint64_t val, uint64_t& out_rec) const noexcept {
        if (val < 1 || val > max_b) return false;
        const uint64_t h = splitmix64(val);
        if (!bloom_b.might_contain_hash(h)) return false;
        return b_map.find_hash(val, h, out_rec);
    }

    bool find_bs1(uint64_t val, uint64_t& out_rec) const noexcept {
        if (val < 1 || val > max_bs1) return false;
        const uint64_t h = splitmix64(val);
        if (!bloom_bs1.might_contain_hash(h)) return false;
        return bs1_map.find_hash(val, h, out_rec);
    }

    bool find_u2(uint64_t val, uint64_t& out_rec) const noexcept {
        if (val < min_u2 || val > max_u2) return false;
        const uint64_t h = splitmix64(val);
        if (!bloom_u2.might_contain_hash(h)) return false;
        return u2_map.find_hash(val, h, out_rec);
    }

    bool find_ext3(uint64_t val, uint64_t& out_rec, int avail_scratch) const noexcept {
        if (!has_ext || val < min_ext || val > max_ext) return false;
        const uint64_t h = splitmix64(val);
        if (!bloom_ext.might_contain_hash(h)) return false;
        uint64_t rec = 0;
        if (!ext_map.find_hash(val, h, rec)) return false;
        if (rec_scratch(rec) > avail_scratch) return false;
        out_rec = rec;
        return true;
    }

    // Fast O(1)-only lookup in U2 U Ext3 (cost 0..3)
    bool find_o1_le3(uint64_t val, int max_cost, int avail_scratch, uint64_t& out_rec) const noexcept {
        uint64_t rec = 0;
        if (find_u2(val, rec) && rec_cost(rec) <= max_cost && rec_scratch(rec) <= avail_scratch) {
            out_rec = rec;
            return true;
        }
        if (max_cost >= 3 && find_ext3(val, rec, avail_scratch)) {
            out_rec = rec;
            return true;
        }
        return false;
    }

    bool find_any_le3(
        uint64_t val,
        int max_cost,
        int avail_scratch,
        uint64_t& out_rec,
        uint64_t& d3_u2_rec,
        char& d3_op,
        int& d3_b,
        bool& d3_rev,
        bool& is_dyn_d3,
        bool allow_dyn_d3 = true) const noexcept {
        is_dyn_d3 = false;
        if (find_o1_le3(val, max_cost, avail_scratch, out_rec)) return true;
        if (!allow_dyn_d3 || max_cost < 3 || avail_scratch < 1) return false;

        const uint64_t L = bank.limit;
        const int K = bank.K;
        InvCand inv[6];
        for (int bi = 0; bi < K; ++bi) {
            const uint64_t bv = bank.vals[bi];
            const int n = enumerate_inverses(val, bv, L, inv);
            for (int k = 0; k < n; ++k) {
                uint64_t urec = 0;
                if (find_u2(inv[k].u, urec) && rec_cost(urec) + 1 <= max_cost) {
                    d3_u2_rec = urec;
                    d3_op = inv[k].op;
                    d3_b = bi;
                    d3_rev = inv[k].rev;
                    is_dyn_d3 = true;
                    return true;
                }
            }
        }
        return false;
    }

    // ---- Recipe Emitters ----
    static void apply_dir(int dir, int lhs_reg, int rhs_reg, int dst_reg,
                          std::vector<santa2026::Instruction>& out) {
        switch (dir) {
            case 0: out.push_back(santa2026::Instruction{'+', lhs_reg, rhs_reg, dst_reg}); break;
            case 1: out.push_back(santa2026::Instruction{'-', lhs_reg, rhs_reg, dst_reg}); break;
            case 2: out.push_back(santa2026::Instruction{'-', rhs_reg, lhs_reg, dst_reg}); break;
            case 3: out.push_back(santa2026::Instruction{'*', lhs_reg, rhs_reg, dst_reg}); break;
            case 4: out.push_back(santa2026::Instruction{'/', lhs_reg, rhs_reg, dst_reg}); break;
            case 5: out.push_back(santa2026::Instruction{'/', rhs_reg, lhs_reg, dst_reg}); break;
            default: break;
        }
    }

    int emit_recipe(
        uint64_t rec,
        int dst_reg,
        int tmp_reg,
        std::vector<santa2026::Instruction>& out) const {
        const int k = rec_kind(rec);
        if (k == 0) return rec_b(rec);
        if (k == 1) {
            const auto& e = s1[rec_s1(rec)];
            out.push_back(santa2026::Instruction{e.op, e.i, e.j, dst_reg});
            return dst_reg;
        }
        if (k == 2) {
            const auto& e = s1[rec_s1(rec)];
            out.push_back(santa2026::Instruction{e.op, e.i, e.j, dst_reg});
            apply_dir(rec_d2_dir(rec), dst_reg, rec_d2_b(rec), dst_reg, out);
            return dst_reg;
        }
        if (k == 3) {
            const auto& e = s1[rec_s1(rec)];
            out.push_back(santa2026::Instruction{e.op, e.i, e.j, dst_reg});
            out.push_back(santa2026::Instruction{
                rec_d2_self_mul(rec) ? '*' : '+', dst_reg, dst_reg, dst_reg});
            return dst_reg;
        }
        if (k == 4) {
            const uint64_t d2_rec = d2_list[rec_d3_d2idx(rec)].recipe;
            emit_recipe(d2_rec, dst_reg, tmp_reg, out);
            apply_dir(rec_d3_dir(rec), dst_reg, rec_d3_b(rec), dst_reg, out);
            return dst_reg;
        }
        const auto& ea = s1[rec_s1s1_a(rec)];
        const auto& eb = s1[rec_s1s1_b(rec)];
        out.push_back(santa2026::Instruction{ea.op, ea.i, ea.j, dst_reg});
        out.push_back(santa2026::Instruction{eb.op, eb.i, eb.j, tmp_reg});
        apply_dir(rec_s1s1_dir(rec), dst_reg, tmp_reg, dst_reg, out);
        return dst_reg;
    }

    int emit_dyn_d3(
        uint64_t u2_rec,
        char op,
        int b_idx,
        bool rev,
        int dst_reg,
        std::vector<santa2026::Instruction>& out) const {
        const int ru = emit_recipe(u2_rec, dst_reg, -1, out);
        out.push_back(santa2026::Instruction{op, rev ? b_idx : ru, rev ? ru : b_idx, dst_reg});
        return dst_reg;
    }

    static std::size_t lower_bound_val(const std::vector<TableEntry>& tbl, uint64_t target) noexcept {
        std::size_t lo = 0;
        std::size_t hi = tbl.size();
        while (lo < hi) {
            const std::size_t mid = lo + ((hi - lo) >> 1);
            if (tbl[mid].val < target) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    void consider_plan(
        uint64_t T,
        std::vector<santa2026::Instruction>&& ops,
        int result_reg,
        MethodTag method,
        int num_regs,
        ExprPlan& best) const {
        const int c = static_cast<int>(ops.size());
        if (c >= best.cost) return;
        if (!check_plan_exec(bank, ops, result_reg, T, num_regs)) return;
        best.ops = std::move(ops);
        best.result_reg = result_reg;
        best.cost = c;
        best.valid = true;
        best.method = method;
    }

    // ---- Fast O(1)-Hash Sub-Solver for Intermediate Values (Horner quotients & Level-2 residuals) ----
    void solve_subvalue(
        uint64_t val,
        int dst,
        int t1,
        int t2,
        int avail_scratch,
        int max_cost,
        bool fast_mode,
        int num_regs,
        ExprPlan& out,
        bool allow_s1_mul = true) const {
        out.valid = false;
        out.cost = max_cost;
        if (val < 1 || val > bank.limit || max_cost <= 0) return;

        const uint64_t L = bank.limit;
        const __uint128_t L128 = static_cast<__uint128_t>(L);
        const int K = bank.K;

        // 0. Direct <=3-op lookup (U2, Ext3, full D3_cat)
        {
            uint64_t rec = 0, d3_u2 = 0;
            char d3_op = '+';
            int d3_b = 0;
            bool d3_rev = false, is_dyn = false;
            if (find_any_le3(val, std::min(3, out.cost - 1), avail_scratch, rec,
                             d3_u2, d3_op, d3_b, d3_rev, is_dyn, true)) {
                std::vector<santa2026::Instruction> ops;
                int reg = is_dyn ? emit_dyn_d3(d3_u2, d3_op, d3_b, d3_rev, dst, ops)
                                 : emit_recipe(rec, dst, t1, ops);
                consider_plan(val, std::move(ops), reg, MethodTag::Direct, num_regs, out);
                if (out.cost <= 2) return;
            }
        }
        if (out.cost <= 3 || avail_scratch < 2) return;

        const auto& tbl = (!fast_mode && has_ext) ? sorted_ext : sorted_u2;

        // 1. Direct sorted nearest-neighbor: val = u +- w (O(1) hash lookup for w!)
        if (!tbl.empty()) {
            const std::size_t pos = lower_bound_val(tbl, val);
            const std::size_t span = fast_mode ? 3 : 6;
            const std::size_t lo = (pos >= span) ? (pos - span) : 0;
            const std::size_t hi = std::min(tbl.size(), pos + span);
            for (std::size_t idx = lo; idx < hi; ++idx) {
                const uint64_t uv = tbl[idx].val;
                const uint64_t urec = tbl[idx].recipe;
                const int cu = rec_cost(urec);
                const int su = rec_scratch(urec);
                if (su > avail_scratch || cu + 1 >= out.cost || uv == val) continue;
                const bool is_sub = (uv > val);
                const uint64_t diff = is_sub ? (uv - val) : (val - uv);
                const int w_max_c = out.cost - cu - 2;
                if (w_max_c < 0) continue;
                uint64_t wrec = 0;
                if (find_o1_le3(diff, std::min(3, w_max_c), avail_scratch - 1, wrec)) {
                    std::vector<santa2026::Instruction> ops;
                    int ru = emit_recipe(urec, dst, t1, ops);
                    int rw = emit_recipe(wrec, t1, t2, ops);
                    ops.push_back(santa2026::Instruction{is_sub ? '-' : '+', ru, rw, dst});
                    consider_plan(val, std::move(ops), dst, MethodTag::Direct, num_regs, out);
                }
            }
        }
        if (out.cost <= 3) return;

        // 2. Sorted quotient-residual: val = u * v +- r2 for v in B (0 ops, O(1) hash for r2!)
        for (int bi = 0; bi < K; ++bi) {
            const uint64_t v = bank.vals[bi];
            if (v < 2 || v >= val) continue;
            const uint64_t q = val / v;
            const std::size_t pos = lower_bound_val(tbl, q);
            const std::size_t lo = (pos >= 1) ? (pos - 1) : 0;
            const std::size_t hi = std::min(tbl.size(), pos + 2);
            for (std::size_t idx = lo; idx < hi; ++idx) {
                const uint64_t uv = tbl[idx].val;
                const uint64_t urec = tbl[idx].recipe;
                const int cu = rec_cost(urec);
                const int su = rec_scratch(urec);
                if (su > avail_scratch) continue;
                const int prod_c = cu + 1;
                if (prod_c >= out.cost) continue;
                const __uint128_t prod = static_cast<__uint128_t>(uv) * v;
                if (prod > L128) continue;
                const uint64_t p64 = static_cast<uint64_t>(prod);
                if (p64 == val) {
                    std::vector<santa2026::Instruction> ops;
                    int ru = emit_recipe(urec, dst, t1, ops);
                    ops.push_back(santa2026::Instruction{'*', ru, bi, dst});
                    consider_plan(val, std::move(ops), dst, MethodTag::SortedQR1, num_regs, out);
                    continue;
                }
                const bool is_sub = (p64 > val);
                const uint64_t r2 = is_sub ? (p64 - val) : (val - p64);
                const int r_max_c = out.cost - prod_c - 2;
                if (r_max_c < 0) continue;
                uint64_t rrec = 0;
                if (find_o1_le3(r2, std::min(3, r_max_c), avail_scratch - 1, rrec)) {
                    std::vector<santa2026::Instruction> ops;
                    int ru = emit_recipe(urec, dst, t1, ops);
                    ops.push_back(santa2026::Instruction{'*', ru, bi, dst});
                    int rr = emit_recipe(rrec, t1, t2, ops);
                    ops.push_back(santa2026::Instruction{is_sub ? '-' : '+', dst, rr, dst});
                    consider_plan(val, std::move(ops), dst, MethodTag::SortedQR1, num_regs, out);
                }
            }
        }

        // 3. Sorted quotient-residual: val = u * v +- r2 for v in S1 (bounded, O(1) hash for r2!)
        if (!fast_mode && allow_s1_mul && out.cost >= 5) {
            const auto& u2t = sorted_u2;
            const int vb_min = std::max(2, static_cast<int>(std::bit_width(val)) - max_u2_bits - 1);
            const int vb_max = std::min(max_bs1_bits, static_cast<int>(std::bit_width(val)) - 1);
            const uint64_t v_lo = (vb_min <= 1) ? 2ULL : (uint64_t{1} << (vb_min - 1));
            const uint64_t v_hi =
                (vb_max >= 62) ? (val - 1) : std::min<uint64_t>(val - 1, uint64_t{1} << vb_max);
            auto it_lo = std::lower_bound(
                s1.begin(), s1.end(), v_lo,
                [](const S1Entry& e, uint64_t x) { return e.val < x; });
            auto it_hi = std::upper_bound(
                it_lo, s1.end(), v_hi,
                [](uint64_t x, const S1Entry& e) { return x < e.val; });
            const int count = static_cast<int>(it_hi - it_lo);
            const int stride = std::max(1, count / 280);
            for (int off = 0; off < count; off += stride) {
                const int si = static_cast<int>((it_lo - s1.begin()) + off);
                const uint64_t v = s1[si].val;
                if (v < 2 || v >= val) continue;
                const uint64_t q = val / v;
                const std::size_t pos = lower_bound_val(u2t, q);
                const std::size_t lo = (pos >= 1) ? (pos - 1) : 0;
                const std::size_t hi = std::min(u2t.size(), pos + 1);
                for (std::size_t idx = lo; idx < hi; ++idx) {
                    const uint64_t uv = u2t[idx].val;
                    const uint64_t urec = u2t[idx].recipe;
                    const int prod_c = rec_cost(urec) + 2;
                    if (prod_c >= out.cost) continue;
                    const __uint128_t prod = static_cast<__uint128_t>(uv) * v;
                    if (prod > L128) continue;
                    const uint64_t p64 = static_cast<uint64_t>(prod);
                    if (p64 == val) {
                        std::vector<santa2026::Instruction> ops;
                        int ru = emit_recipe(urec, dst, t1, ops);
                        int rv = emit_recipe(pack_s1(si), t1, -1, ops);
                        ops.push_back(santa2026::Instruction{'*', ru, rv, dst});
                        consider_plan(val, std::move(ops), dst, MethodTag::SortedQR1, num_regs, out);
                        continue;
                    }
                    const bool is_sub = (p64 > val);
                    const uint64_t r2 = is_sub ? (p64 - val) : (val - p64);
                    const int r_max_c = out.cost - prod_c - 2;
                    if (r_max_c < 0) continue;
                    uint64_t rrec = 0;
                    if (find_o1_le3(r2, std::min(3, r_max_c), avail_scratch - 1, rrec)) {
                        std::vector<santa2026::Instruction> ops;
                        int ru = emit_recipe(urec, dst, t1, ops);
                        int rv = emit_recipe(pack_s1(si), t1, -1, ops);
                        ops.push_back(santa2026::Instruction{'*', ru, rv, dst});
                        int rr = emit_recipe(rrec, t1, t2, ops);
                        ops.push_back(santa2026::Instruction{is_sub ? '-' : '+', dst, rr, dst});
                        consider_plan(val, std::move(ops), dst, MethodTag::SortedQR1, num_regs, out);
                    }
                }
            }
        }
    }

    // ---- Core 2-Level Sorted-(D2+Ext3) Quotient-Residual + 2-Level Horner Synthesizer ----
    void run_sorted_qr_and_horner(
        uint64_t T,
        int r0,
        int r1,
        int r2,
        int avail_scratch,
        bool fast_mode,
        int num_regs,
        ExprPlan& best) const {
        if (best.cost <= 3 || avail_scratch < 2) return;
        const uint64_t L = bank.limit;
        const __uint128_t L128 = static_cast<__uint128_t>(L);
        const int K = bank.K;
        const int n_s1 = static_cast<int>(s1.size());
        const int tb = static_cast<int>(std::bit_width(T));

        struct SavedQR {
            uint64_t R = 0;
            uint64_t x_rec = 0;
            uint64_t y_rec = 0;
            uint64_t prod = 0;
            bool is_direct = false;  // true if T = x +- R (no multiply by y!)
            bool is_sub = false;
            int prod_cost = 0;
            double score = 0.0;
        };

        const std::size_t kMaxKeep = fast_mode ? 10 : 112;
        std::vector<SavedQR> qr_pool;
        qr_pool.reserve(fast_mode ? 256 : 3072);

        auto emit_qr_base = [&](const SavedQR& qr, std::vector<santa2026::Instruction>& ops) -> int {
            if (qr.is_direct) {
                return emit_recipe(qr.x_rec, r0, r1, ops);
            }
            int rx = emit_recipe(qr.x_rec, r0, r1, ops);
            int ry = emit_recipe(qr.y_rec, r1, r2, ops);
            ops.push_back(santa2026::Instruction{'*', rx, ry, r0});
            return r0;
        };

        auto push_qr = [&](uint64_t x_val, uint64_t x_rec, uint64_t y_val, uint64_t y_rec) {
            const int sx = rec_scratch(x_rec);
            const int sy = rec_scratch(y_rec);
            if (sx > avail_scratch || sy > avail_scratch - 1) return;
            const int prod_c = rec_cost(x_rec) + rec_cost(y_rec) + 1;
            if (prod_c >= best.cost) return;
            const __uint128_t prod = static_cast<__uint128_t>(x_val) * y_val;
            if (prod > L128) return;
            const uint64_t p64 = static_cast<uint64_t>(prod);

            if (p64 == T) {
                std::vector<santa2026::Instruction> ops;
                int rx = emit_recipe(x_rec, r0, r1, ops);
                int ry = emit_recipe(y_rec, r1, r2, ops);
                ops.push_back(santa2026::Instruction{'*', rx, ry, r0});
                consider_plan(T, std::move(ops), r0, MethodTag::SortedQR1, num_regs, best);
                return;
            }
            const bool is_sub = (p64 > T);
            const uint64_t R = is_sub ? (p64 - T) : (T - p64);
            const int r_max_c = best.cost - prod_c - 2;
            if (r_max_c < 0) return;

            uint64_t rrec = 0;
            if (find_o1_le3(R, std::min(3, r_max_c), avail_scratch - 1, rrec)) {
                std::vector<santa2026::Instruction> ops;
                int rx = emit_recipe(x_rec, r0, r1, ops);
                int ry = emit_recipe(y_rec, r1, r2, ops);
                ops.push_back(santa2026::Instruction{'*', rx, ry, r0});
                int rr = emit_recipe(rrec, r1, r2, ops);
                ops.push_back(santa2026::Instruction{is_sub ? '-' : '+', r0, rr, r0});
                consider_plan(T, std::move(ops), r0, MethodTag::SortedQR1, num_regs, best);
                return;
            }

            if (prod_c + 2 >= best.cost) return;
            const int rb = static_cast<int>(std::bit_width(R));
            const double sc = static_cast<double>(prod_c) + static_cast<double>(rb) / 11.5;
            if (sc < static_cast<double>(best.cost) + 1.5) {
                qr_pool.push_back(SavedQR{R, x_rec, y_rec, p64, false, is_sub, prod_c, sc});
            }
        };

        // ---- Stage 1.0: Direct sorted_ext neighbor T = u +- R (NO multiply! Cost 3 base!) ----
        if (!fast_mode && has_ext && !sorted_ext.empty()) {
            const std::size_t pos = lower_bound_val(sorted_ext, T);
            const std::size_t lo = (pos >= 8) ? (pos - 8) : 0;
            const std::size_t hi = std::min(sorted_ext.size(), pos + 8);
            for (std::size_t idx = lo; idx < hi; ++idx) {
                const uint64_t uv = sorted_ext[idx].val;
                const uint64_t urec = sorted_ext[idx].recipe;
                const int cu = rec_cost(urec);
                if (rec_scratch(urec) > avail_scratch || uv == T || cu + 2 >= best.cost) continue;
                const bool is_sub = (uv > T);
                const uint64_t R = is_sub ? (uv - T) : (T - uv);
                const int rb = static_cast<int>(std::bit_width(R));
                const double sc = static_cast<double>(cu) + static_cast<double>(rb) / 11.5;
                qr_pool.push_back(SavedQR{R, urec, 0, uv, true, is_sub, cu, sc});
            }
        }

        // ---- Stage 1a: y in B (0 ops!) against sorted_u2 AND (full mode) sorted_ext ----
        for (int bi = 0; bi < K; ++bi) {
            const uint64_t y = bank.vals[bi];
            if (y < 2 || y >= T) continue;
            const uint64_t q = T / y;
            const uint64_t yrec = pack_b(bi);

            {
                const std::size_t pos = lower_bound_val(sorted_u2, q);
                const std::size_t lo = (pos >= 2) ? (pos - 2) : 0;
                const std::size_t hi = std::min(sorted_u2.size(), pos + 3);
                for (std::size_t idx = lo; idx < hi; ++idx) {
                    push_qr(sorted_u2[idx].val, sorted_u2[idx].recipe, y, yrec);
                }
            }
            if (!fast_mode && has_ext) {
                const std::size_t pos = lower_bound_val(sorted_ext, q);
                const std::size_t lo = (pos >= 2) ? (pos - 2) : 0;
                const std::size_t hi = std::min(sorted_ext.size(), pos + 3);
                for (std::size_t idx = lo; idx < hi; ++idx) {
                    if (rec_cost(sorted_ext[idx].recipe) == 3) {
                        push_qr(sorted_ext[idx].val, sorted_ext[idx].recipe, y, yrec);
                    }
                }
            }
        }

        // ---- Stage 1b: y in S1 (1 op!) against sorted_u2 AND (full mode) sorted_ext ----
        const int s1_stride = fast_mode ? std::max(1, n_s1 / 120) : 1;
        for (int si = 0; si < n_s1; si += s1_stride) {
            const uint64_t y = s1[si].val;
            if (y < 2 || y >= T) continue;
            const uint64_t q = T / y;
            const uint64_t yrec = pack_s1(si);

            if (q >= min_u2 && q <= max_u2) {
                const std::size_t pos = lower_bound_val(sorted_u2, q);
                const std::size_t lo = (pos >= 1) ? (pos - 1) : 0;
                const std::size_t hi = std::min(sorted_u2.size(), pos + 2);
                for (std::size_t idx = lo; idx < hi; ++idx) {
                    push_qr(sorted_u2[idx].val, sorted_u2[idx].recipe, y, yrec);
                }
            }
            if (!fast_mode && has_ext && q >= min_ext && q <= max_ext && best.cost >= 6) {
                const std::size_t pos = lower_bound_val(sorted_ext, q);
                const std::size_t lo = (pos >= 1) ? (pos - 1) : 0;
                const std::size_t hi = std::min(sorted_ext.size(), pos + 1);
                for (std::size_t idx = lo; idx < hi; ++idx) {
                    if (rec_cost(sorted_ext[idx].recipe) == 3) {
                        push_qr(sorted_ext[idx].val, sorted_ext[idx].recipe, y, yrec);
                    }
                }
            }
        }

        // ---- Stage 1c: Symmetric D2 * (U2 U Ext3) exact-q MITM (catches 5-9 op hits!) ----
        if (best.cost >= 6) {
            const int mid_bw = std::clamp(tb / 2, 1, max_u2_bits);
            const int bw_lo = std::max(1, mid_bw - (fast_mode ? 1 : 4));
            const int bw_hi = std::min(max_u2_bits, mid_bw + (fast_mode ? 1 : 4));
            std::size_t scanned = 0;
            const std::size_t scan_cap = fast_mode ? 2500 : 150000;
            const int q_max_c = (!fast_mode && has_ext && best.cost >= 8) ? 3 : 2;
            for (int bw = bw_lo; bw <= bw_hi && scanned < scan_cap; ++bw) {
                for (const auto& e : u2_buckets[bw]) {
                    if (++scanned > scan_cap) break;
                    const uint64_t a = e.val;
                    if (a < 2 || a > T) continue;
                    const uint64_t q = T / a;
                    uint64_t qrec = 0;
                    if (find_o1_le3(q, q_max_c, avail_scratch - 1, qrec)) {
                        push_qr(a, e.recipe, q, qrec);
                    }
                    if ((T % a) > 0 && static_cast<__uint128_t>(q + 1) * a <= L128) {
                        if (find_o1_le3(q + 1, q_max_c, avail_scratch - 1, qrec)) {
                            push_qr(a, e.recipe, q + 1, qrec);
                        }
                    }
                    if (!fast_mode && best.cost >= 8 && std::abs(bw - mid_bw) <= 1) {
                        if (q >= 2 && find_u2(q - 1, qrec)) push_qr(a, e.recipe, q - 1, qrec);
                        if (static_cast<__uint128_t>(q + 2) * a <= L128 && find_u2(q + 2, qrec)) {
                            push_qr(a, e.recipe, q + 2, qrec);
                        }
                    }
                }
            }
        }

        // ---- Stage 2: Fast Level-2 Closeout on Top-K Residuals R ----
        if (!qr_pool.empty()) {
            std::sort(qr_pool.begin(), qr_pool.end(), [](const SavedQR& a, const SavedQR& b) {
                if (a.score != b.score) return a.score < b.score;
                return a.R < b.R;
            });

            std::vector<SavedQR> top_qr;
            top_qr.reserve(kMaxKeep);
            for (const auto& cand : qr_pool) {
                if (top_qr.size() >= (kMaxKeep * 3) / 4) break;
                bool dup = false;
                for (const auto& ex : top_qr) {
                    if (ex.R == cand.R && ex.prod_cost <= cand.prod_cost) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) top_qr.push_back(cand);
            }
            std::sort(qr_pool.begin(), qr_pool.end(), [](const SavedQR& a, const SavedQR& b) {
                if (a.R != b.R) return a.R < b.R;
                return a.prod_cost < b.prod_cost;
            });
            for (const auto& cand : qr_pool) {
                if (top_qr.size() >= kMaxKeep) break;
                bool dup = false;
                for (const auto& ex : top_qr) {
                    if (ex.R == cand.R && ex.prod_cost <= cand.prod_cost) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) top_qr.push_back(cand);
            }

            const auto& r_tbl = (!fast_mode && has_ext) ? sorted_ext : sorted_u2;
            const std::size_t sub_cap = fast_mode ? 4 : 44;

            for (std::size_t qi = 0; qi < top_qr.size(); ++qi) {
                const auto& qr = top_qr[qi];
                const int r_budget = best.cost - qr.prod_cost - 1;
                if (r_budget <= 2) continue;

                // 2a. Exact D3_cat check on R (once per residual!)
                if (r_budget > 3) {
                    uint64_t rec = 0, d3_u2 = 0;
                    char d3_op = '+';
                    int d3_b = 0;
                    bool d3_rev = false, is_dyn = false;
                    if (find_any_le3(qr.R, 3, avail_scratch - 1, rec,
                                     d3_u2, d3_op, d3_b, d3_rev, is_dyn, true)) {
                        std::vector<santa2026::Instruction> ops;
                        int rbase = emit_qr_base(qr, ops);
                        int rr = is_dyn ? emit_dyn_d3(d3_u2, d3_op, d3_b, d3_rev, r1, ops)
                                        : emit_recipe(rec, r1, r2, ops);
                        ops.push_back(
                            santa2026::Instruction{qr.is_sub ? '-' : '+', rbase, rr, r0});
                        consider_plan(T, std::move(ops), r0, MethodTag::SortedQR1, num_regs, best);
                        continue;
                    }
                }

                // 2b. Full Level-2 closeout of R using (r1, r2) — fast O(1) hash inner loop!
                if (avail_scratch >= 3 && r_budget >= 4 && qi < sub_cap) {
                    ExprPlan r_plan;
                    // Skip inner S1-mul unless r_budget >= 5 and qi < 16 (huge speedup!)
                    const bool do_s1 = (!fast_mode && r_budget >= 5 && qi < 16);
                    solve_subvalue(qr.R, r1, r2, -1, 2, r_budget, fast_mode, num_regs, r_plan,
                                   do_s1);
                    if (r_plan.valid && qr.prod_cost + r_plan.cost + 1 < best.cost) {
                        std::vector<santa2026::Instruction> ops;
                        int rbase = emit_qr_base(qr, ops);
                        ops.insert(ops.end(), r_plan.ops.begin(), r_plan.ops.end());
                        ops.push_back(santa2026::Instruction{
                            qr.is_sub ? '-' : '+', rbase, r_plan.result_reg, r0});
                        consider_plan(T, std::move(ops), r0, MethodTag::SortedQR2, num_regs, best);
                    }
                }

                // 2c. Associative Level-2 closeout: T = (base +- u*v) +- r2 (O(1) hash ONLY!)
                if (qr.prod_cost + 4 < best.cost) {
                    for (int bi = 0; bi < K; ++bi) {
                        const uint64_t v = bank.vals[bi];
                        if (v < 2 || v >= qr.R) continue;
                        const uint64_t q2 = qr.R / v;
                        const std::size_t pos = lower_bound_val(r_tbl, q2);
                        const std::size_t lo = (pos >= 1) ? (pos - 1) : 0;
                        const std::size_t hi = std::min(r_tbl.size(), pos + 1);
                        for (std::size_t idx = lo; idx < hi; ++idx) {
                            const uint64_t uv = r_tbl[idx].val;
                            const uint64_t urec = r_tbl[idx].recipe;
                            const int cu = rec_cost(urec);
                            if (rec_scratch(urec) > avail_scratch - 1) continue;
                            const int base_c = qr.prod_cost + cu + 2;
                            if (base_c >= best.cost) continue;
                            const __uint128_t uv128 = static_cast<__uint128_t>(uv) * v;
                            if (uv128 > L128) continue;
                            const uint64_t uv64 = static_cast<uint64_t>(uv128);
                            __uint128_t mid = 0;
                            if (qr.is_sub) {
                                if (qr.prod <= uv64) continue;
                                mid = qr.prod - uv64;
                            } else {
                                mid = static_cast<__uint128_t>(qr.prod) + uv64;
                                if (mid > L128) continue;
                            }
                            const uint64_t mid64 = static_cast<uint64_t>(mid);
                            if (mid64 == T) {
                                std::vector<santa2026::Instruction> ops;
                                int rbase = emit_qr_base(qr, ops);
                                int ru = emit_recipe(urec, r1, r2, ops);
                                ops.push_back(santa2026::Instruction{'*', ru, bi, r1});
                                ops.push_back(santa2026::Instruction{
                                    qr.is_sub ? '-' : '+', rbase, r1, r0});
                                consider_plan(T, std::move(ops), r0, MethodTag::SortedQR2, num_regs,
                                              best);
                                continue;
                            }
                            const bool sub2 = (mid64 > T);
                            const uint64_t r2_val = sub2 ? (mid64 - T) : (T - mid64);
                            const int r2_max_c = best.cost - base_c - 2;
                            if (r2_max_c < 0) continue;
                            uint64_t r2rec = 0;
                            if (find_o1_le3(r2_val, std::min(3, r2_max_c), avail_scratch - 1,
                                            r2rec)) {
                                std::vector<santa2026::Instruction> ops;
                                int rbase = emit_qr_base(qr, ops);
                                int ru = emit_recipe(urec, r1, r2, ops);
                                ops.push_back(santa2026::Instruction{'*', ru, bi, r1});
                                ops.push_back(santa2026::Instruction{
                                    qr.is_sub ? '-' : '+', rbase, r1, r0});
                                int rr2 = emit_recipe(r2rec, r1, r2, ops);
                                ops.push_back(
                                    santa2026::Instruction{sub2 ? '-' : '+', r0, rr2, r0});
                                consider_plan(T, std::move(ops), r0, MethodTag::SortedQR2, num_regs,
                                              best);
                            }
                        }
                    }
                }
            }
        }

        // ---- Path 2: 2-Level Horner / Dynamic-Radix (T = q * z +- r, then solve q!) ----
        if (best.cost >= 4) {
            struct HornerCand {
                uint64_t q = 0;
                uint64_t z_rec = 0;
                uint64_t r_rec = 0;
                uint64_t d3_u2 = 0;
                char d3_op = '+';
                int d3_b = 0;
                bool d3_rev = false;
                bool is_dyn_d3 = false;
                bool has_rem = false;
                bool is_sub = false;
                int step_cost = 0;
                double score = 0.0;
            };
            std::vector<HornerCand> h_cands;
            h_cands.reserve(fast_mode ? 64 : 512);

            auto try_horner_qr = [&](uint64_t q, uint64_t r, bool is_sub, uint64_t z_rec) {
                if (q < 2) return;
                const int cz = rec_cost(z_rec);
                if (r == 0) {
                    const int sc = cz + 1;
                    if (sc >= best.cost) return;
                    uint64_t qrec = 0;
                    if (find_o1_le3(q, std::min(3, best.cost - sc - 1), avail_scratch, qrec)) {
                        std::vector<santa2026::Instruction> ops;
                        int rq = emit_recipe(qrec, r0, r1, ops);
                        int rz = emit_recipe(z_rec, r1, r2, ops);
                        ops.push_back(santa2026::Instruction{'*', rq, rz, r0});
                        consider_plan(T, std::move(ops), r0, MethodTag::Horner2L, num_regs, best);
                        return;
                    }
                    double score = sc + static_cast<double>(std::bit_width(q)) / 10.5;
                    h_cands.push_back(HornerCand{q, z_rec, 0, 0, '+', 0, false, false, false, false,
                                                 sc, score});
                    return;
                }

                const int max_r_c = std::min((cz == 0 && !fast_mode) ? 3 : 2, best.cost - cz - 3);
                if (max_r_c < 0) return;
                uint64_t rrec = 0, r_d3u2 = 0;
                char r_op = '+';
                int r_b = 0;
                bool r_rev = false, r_dyn = false;
                if (!find_any_le3(r, max_r_c, avail_scratch - 1, rrec,
                                  r_d3u2, r_op, r_b, r_rev, r_dyn,
                                  (cz == 0 && !fast_mode && max_r_c >= 3))) {
                    return;
                }
                const int cr = r_dyn ? (rec_cost(r_d3u2) + 1) : rec_cost(rrec);
                const int sc = cz + 1 + cr + 1;
                if (sc >= best.cost) return;

                uint64_t qrec = 0;
                if (find_o1_le3(q, std::min(3, best.cost - sc - 1), avail_scratch, qrec)) {
                    std::vector<santa2026::Instruction> ops;
                    int rq = emit_recipe(qrec, r0, r1, ops);
                    int rz = emit_recipe(z_rec, r1, r2, ops);
                    ops.push_back(santa2026::Instruction{'*', rq, rz, r0});
                    int rr = r_dyn ? emit_dyn_d3(r_d3u2, r_op, r_b, r_rev, r1, ops)
                                   : emit_recipe(rrec, r1, r2, ops);
                    ops.push_back(santa2026::Instruction{is_sub ? '-' : '+', r0, rr, r0});
                    consider_plan(T, std::move(ops), r0, MethodTag::Horner2L, num_regs, best);
                    return;
                }

                const double score = sc + static_cast<double>(std::bit_width(q)) / 10.5;
                h_cands.push_back(HornerCand{q, z_rec, rrec, r_d3u2, r_op, r_b, r_rev, r_dyn, true,
                                             is_sub, sc, score});
            };

            for (int bi = 0; bi < K; ++bi) {
                const uint64_t z = bank.vals[bi];
                if (z < 2 || z >= T) continue;
                const uint64_t q0 = T / z;
                const uint64_t rem = T % z;
                try_horner_qr(q0, rem, false, pack_b(bi));
                if (rem > 0 && static_cast<__uint128_t>(q0 + 1) * z <= L128) {
                    try_horner_qr(q0 + 1, z - rem, true, pack_b(bi));
                }
            }

            const uint64_t z_lo = (tb >= 32) ? (uint64_t{1} << 10) : uint64_t{3};
            const uint64_t z_hi =
                std::min<uint64_t>(T - 1, (tb >= 36) ? (uint64_t{1} << 28) : (T - 1));
            auto it_lo = std::lower_bound(
                s1.begin(), s1.end(), z_lo,
                [](const S1Entry& e, uint64_t x) { return e.val < x; });
            auto it_hi = std::upper_bound(
                it_lo, s1.end(), z_hi,
                [](uint64_t x, const S1Entry& e) { return x < e.val; });
            const int z_cnt = static_cast<int>(it_hi - it_lo);
            const int z_stride = fast_mode ? std::max(1, z_cnt / 100) : 1;
            for (int off = 0; off < z_cnt; off += z_stride) {
                const int si = static_cast<int>((it_lo - s1.begin()) + off);
                const uint64_t z = s1[si].val;
                if (z < 2 || z >= T) continue;
                const uint64_t q0 = T / z;
                const uint64_t rem = T % z;
                try_horner_qr(q0, rem, false, pack_s1(si));
                if (rem > 0 && static_cast<__uint128_t>(q0 + 1) * z <= L128) {
                    try_horner_qr(q0 + 1, z - rem, true, pack_s1(si));
                }
            }

            if (!h_cands.empty()) {
                std::sort(h_cands.begin(), h_cands.end(),
                          [](const HornerCand& a, const HornerCand& b) { return a.score < b.score; });
                const std::size_t h_cap = fast_mode ? 4 : 56;
                std::size_t tried = 0;
                for (const auto& hc : h_cands) {
                    if (tried >= h_cap) break;
                    const int q_budget = best.cost - hc.step_cost;
                    if (q_budget <= 2) continue;
                    ++tried;

                    ExprPlan q_plan;
                    solve_subvalue(hc.q, r0, r1, r2, avail_scratch, q_budget, fast_mode, num_regs,
                                   q_plan, (!fast_mode && tried <= 24));
                    if (q_plan.valid && q_plan.cost + hc.step_cost < best.cost) {
                        std::vector<santa2026::Instruction> ops = std::move(q_plan.ops);
                        int rq = q_plan.result_reg;
                        int rz = emit_recipe(hc.z_rec, r1, r2, ops);
                        ops.push_back(santa2026::Instruction{'*', rq, rz, r0});
                        if (hc.has_rem) {
                            int rr = hc.is_dyn_d3
                                         ? emit_dyn_d3(hc.d3_u2, hc.d3_op, hc.d3_b, hc.d3_rev, r1, ops)
                                         : emit_recipe(hc.r_rec, r1, r2, ops);
                            ops.push_back(
                                santa2026::Instruction{hc.is_sub ? '-' : '+', r0, rr, r0});
                        }
                        consider_plan(T, std::move(ops), r0, MethodTag::Horner2L, num_regs, best);
                    }
                }
            }
        }
    }

    static std::pair<std::size_t, std::size_t> equal_range_rem(
        const std::vector<ModEntry>& tbl,
        uint32_t target_rem) noexcept {
        std::size_t lo = 0, hi = tbl.size();
        while (lo < hi) {
            std::size_t mid = lo + ((hi - lo) >> 1);
            if (tbl[mid].rem < target_rem) lo = mid + 1;
            else hi = mid;
        }
        std::size_t start = lo;
        hi = tbl.size();
        while (lo < hi) {
            std::size_t mid = lo + ((hi - lo) >> 1);
            if (tbl[mid].rem <= target_rem) lo = mid + 1;
            else hi = mid;
        }
        return {start, lo};
    }

    // ---- Path 4 (SUPERCHARGED): Exact Modular Inverse Beam Search ----
    // Expands x = q * b1 + r, x = q * b1 - r, AND x = r - q * b1 for ALL r in B, S1, D2
    // (NOT restricted to r < b1!) via O(log N) s1_mod_b & d2_mod_b binary search!
    void run_backward_beam(
        uint64_t T,
        int r0,
        int r1,
        int r2,
        int avail_scratch,
        bool fast_mode,
        int num_regs,
        ExprPlan& best) const {
        if (best.cost <= 5 || avail_scratch < 2) return;
        const uint64_t L = bank.limit;
        const __uint128_t L128 = static_cast<__uint128_t>(L);
        const int K = bank.K;

        // sign_mode: 0 = q*m + r, 1 = q*m - r, 2 = r - q*m, 3 = q*m (no r)
        struct BNode {
            uint64_t val = 0;
            int cost = 0;
            int parent = -1;
            uint64_t mul_rec = 0;
            uint64_t rem_rec = 0;
            uint8_t sign_mode = 3;
        };

        std::vector<BNode> pool;
        pool.reserve(fast_mode ? 512 : 4096);
        pool.push_back(BNode{T, 0, -1, 0, 0, 3});

        auto emit_from = [&](int node_idx, uint64_t leaf_rec, bool is_dyn,
                             uint64_t d3_u2, char d3_op, int d3_b, bool d3_rev) {
            std::array<int, 12> path{};
            int plen = 0;
            for (int cur = node_idx; cur > 0 && plen < 12; cur = pool[cur].parent) {
                path[plen++] = cur;
            }
            std::vector<santa2026::Instruction> ops;
            int reg = is_dyn ? emit_dyn_d3(d3_u2, d3_op, d3_b, d3_rev, r0, ops)
                             : emit_recipe(leaf_rec, r0, r1, ops);
            for (int p = 0; p < plen; ++p) {
                const auto& nd = pool[path[p]];
                int rm = emit_recipe(nd.mul_rec, r1, r2, ops);
                ops.push_back(santa2026::Instruction{'*', reg, rm, r0});
                reg = r0;
                if (nd.sign_mode != 3) {
                    int rr = emit_recipe(nd.rem_rec, r1, r2, ops);
                    if (nd.sign_mode == 0) {
                        ops.push_back(santa2026::Instruction{'+', r0, rr, r0});
                    } else if (nd.sign_mode == 1) {
                        ops.push_back(santa2026::Instruction{'-', r0, rr, r0});
                    } else {
                        ops.push_back(santa2026::Instruction{'-', rr, r0, r0});
                    }
                }
            }
            consider_plan(T, std::move(ops), reg, MethodTag::Beam, num_regs, best);
        };

        auto check_leaf_fast = [&](int node_idx, bool allow_dyn_d3) {
            const uint64_t v = pool[node_idx].val;
            const int c0 = pool[node_idx].cost;
            if (c0 >= best.cost) return;
            uint64_t rec = 0, d3_u2 = 0;
            char d3_op = '+';
            int d3_b = 0;
            bool d3_rev = false, is_dyn = false;
            if (find_any_le3(v, std::min(3, best.cost - c0 - 1), avail_scratch, rec,
                             d3_u2, d3_op, d3_b, d3_rev, is_dyn, allow_dyn_d3)) {
                emit_from(node_idx, rec, is_dyn, d3_u2, d3_op, d3_b, d3_rev);
            }
        };

        std::vector<int> frontier = {0};
        const int max_depth = fast_mode ? 2 : 4;
        const int beam_width = fast_mode ? 10 : 64;

        for (int depth = 0; depth < max_depth && !frontier.empty(); ++depth) {
            std::vector<int> next_nodes;
            next_nodes.reserve(fast_mode ? 256 : 2048);

            auto push_child = [&](uint64_t q, int nc, int pidx, uint64_t mrec,
                                  uint64_t rrec, uint8_t smode, bool check_dyn_d3) {
                if (q < 1 || nc >= best.cost) return;
                // Instant O(1) leaf check BEFORE pushing to pool!
                uint64_t lrec = 0;
                if (find_o1_le3(q, std::min(3, best.cost - nc - 1), avail_scratch, lrec)) {
                    int id = static_cast<int>(pool.size());
                    pool.push_back(BNode{q, nc, pidx, mrec, rrec, smode});
                    emit_from(id, lrec, false, 0, '+', 0, false);
                    return;
                }
                if (q < 2) return;
                if (nc + 2 >= best.cost && !check_dyn_d3) return;
                int id = static_cast<int>(pool.size());
                pool.push_back(BNode{q, nc, pidx, mrec, rrec, smode});
                if (check_dyn_d3 && nc + 3 < best.cost) {
                    check_leaf_fast(id, true);
                }
                if (nc + 2 < best.cost && depth + 1 < max_depth) {
                    next_nodes.push_back(id);
                }
            };

            for (int fi = 0; fi < static_cast<int>(frontier.size()); ++fi) {
                const int pidx = frontier[fi];
                const uint64_t x = pool[pidx].val;
                const int c0 = pool[pidx].cost;
                if (c0 + 2 >= best.cost) continue;

                // 1. Exact b_mod_b: ALL (x +- b2) % b1 == 0 and (b2 - x) % b1 == 0! (ONLY +2 ops, 1 scratch!)
                for (int bi = 0; bi < K; ++bi) {
                    const uint64_t bv = bank.vals[bi];
                    if (bv < 2) continue;
                    const uint64_t mrec = pack_b(bi);
                    const uint64_t rem = x % bv;
                    if (rem == 0 && x > bv) {
                        push_child(x / bv, c0 + 1, pidx, mrec, 0, 3, !fast_mode);
                    }
                    if (c0 + 2 < best.cost) {
                        // Also check standard r < bv in U2 if bv < x
                        if (bv < x && rem > 0) {
                            const uint64_t q0 = x / bv;
                            uint64_t rrec = 0;
                            if (find_u2(rem, rrec) && rec_cost(rrec) >= 1 &&
                                c0 + 2 + rec_cost(rrec) < best.cost) {
                                push_child(q0, c0 + 2 + rec_cost(rrec), pidx, mrec, rrec, 0, false);
                            }
                            if (static_cast<__uint128_t>(q0 + 1) * bv <= L128) {
                                const uint64_t rm = bv - rem;
                                if (find_u2(rm, rrec) && rec_cost(rrec) >= 1 &&
                                    c0 + 2 + rec_cost(rrec) < best.cost) {
                                    push_child(q0 + 1, c0 + 2 + rec_cost(rrec), pidx, mrec, rrec, 1,
                                               false);
                                }
                            }
                        }
                        // Exact (x +- b2) % bv == 0 via precomputed b_rem (ZERO inner divisions!)
                        const uint64_t rem_neg = (rem == 0) ? 0ULL : (bv - rem);
                        const auto& brow = b_rem[bi];
                        for (int b2 = 0; b2 < K; ++b2) {
                            const uint64_t r2 = brow[b2];
                            if (r2 != rem && r2 != rem_neg) continue;
                            const uint64_t rv = bank.vals[b2];
                            const uint64_t rrec = pack_b(b2);
                            if (r2 == rem) {
                                if (x > rv) {
                                    push_child((x - rv) / bv, c0 + 2, pidx, mrec, rrec, 0,
                                               !fast_mode && depth <= 1);
                                } else if (rv > x) {
                                    push_child((rv - x) / bv, c0 + 2, pidx, mrec, rrec, 2,
                                               !fast_mode && depth <= 1);
                                }
                            }
                            if (r2 == rem_neg && static_cast<__uint128_t>(x) + rv <= L128) {
                                push_child((x + rv) / bv, c0 + 2, pidx, mrec, rrec, 1,
                                           !fast_mode && depth <= 1);
                            }
                        }
                    }
                }

                // 2. Exact s1_mod_b (Full mode!): O(log N) lookup of ALL s1 with (x +- s1) % b1 == 0! (+3 ops!)
                if (!fast_mode && has_ext && c0 + 3 < best.cost &&
                    fi < (depth <= 1 ? 32 : 16)) {
                    const int max_emit_per_b = (depth == 0) ? 8 : 3;
                    const std::size_t s1_scan_cap = (depth == 0) ? 128 : 24;
                    for (int bi = 0; bi < K; ++bi) {
                        if (!has_s1_mod[bi]) continue;
                        const uint64_t bv = bank.vals[bi];
                        const uint64_t mrec = pack_b(bi);
                        const uint32_t rem0 = static_cast<uint32_t>(x % bv);
                        const uint32_t rem1 = (rem0 == 0) ? 0u : static_cast<uint32_t>(bv - rem0);
                        const auto& tbl = s1_mod_b[bi];

                        // Case 0 (x - s1) and Case 2 (s1 - x): s1 % bv == rem0
                        {
                            auto [lo, hi] = equal_range_rem(tbl, rem0);
                            const std::size_t scan_end = std::min(hi, lo + s1_scan_cap);
                            int pushed = 0;
                            for (std::size_t k = lo; k < scan_end; ++k) {
                                const uint32_t si = tbl[k].idx;
                                const uint64_t rv = s1[si].val;
                                if (rv == x) continue;
                                const bool rev_sub = (rv > x);
                                const uint64_t q = rev_sub ? ((rv - x) / bv) : ((x - rv) / bv);
                                if (q < 1) continue;
                                uint64_t lrec = 0;
                                if (find_o1_le3(q, std::min(3, best.cost - c0 - 4), avail_scratch,
                                                lrec)) {
                                    push_child(q, c0 + 3, pidx, mrec, pack_s1(si),
                                               rev_sub ? 2 : 0, false);
                                } else if (pushed < max_emit_per_b && q >= 2 &&
                                           (rv < x || rv < (x << 1))) {
                                    push_child(q, c0 + 3, pidx, mrec, pack_s1(si),
                                               rev_sub ? 2 : 0, false);
                                    ++pushed;
                                }
                            }
                        }
                        // Case 1 (x + s1 <= L): s1 % bv == rem1
                        {
                            auto [lo, hi] = equal_range_rem(tbl, rem1);
                            const std::size_t scan_end = std::min(hi, lo + s1_scan_cap);
                            int pushed = 0;
                            for (std::size_t k = lo; k < scan_end; ++k) {
                                const uint32_t si = tbl[k].idx;
                                const uint64_t rv = s1[si].val;
                                if (static_cast<__uint128_t>(x) + rv > L128) break;  // sorted by val!
                                const uint64_t q = (x + rv) / bv;
                                if (q < 1) continue;
                                uint64_t lrec = 0;
                                if (find_o1_le3(q, std::min(3, best.cost - c0 - 4), avail_scratch,
                                                lrec)) {
                                    push_child(q, c0 + 3, pidx, mrec, pack_s1(si), 1, false);
                                } else if (pushed < max_emit_per_b && q >= 2) {
                                    push_child(q, c0 + 3, pidx, mrec, pack_s1(si), 1, false);
                                    ++pushed;
                                }
                            }
                        }
                    }
                }

                // 3. Exact d2_mod_b (Full Mode!): full 256-scan at depth 0, tight 28-scan on top 10 at depth 1!
                if (!fast_mode && has_ext && c0 + 4 < best.cost &&
                    (depth == 0 || (depth == 1 && fi < 10))) {
                    const int max_emit_d2 = (depth == 0) ? 10 : 2;
                    const std::size_t d2_scan_cap = (depth == 0) ? 256 : 28;
                    for (std::size_t mi = 0; mi < d2_mod_banks.size(); ++mi) {
                        const int bi = d2_mod_banks[mi];
                        const uint64_t bv = bank.vals[bi];
                        const uint64_t mrec = pack_b(bi);
                        const uint32_t rem0 = static_cast<uint32_t>(x % bv);
                        const uint32_t rem1 = (rem0 == 0) ? 0u : static_cast<uint32_t>(bv - rem0);
                        const auto& tbl = d2_mod_tables[mi];

                        // Case 0 & 2: d2 % bv == rem0
                        {
                            auto [lo, hi] = equal_range_rem(tbl, rem0);
                            const std::size_t scan_end = std::min(hi, lo + d2_scan_cap);
                            int pushed = 0;
                            for (std::size_t k = lo; k < scan_end; ++k) {
                                const uint32_t di = tbl[k].idx;
                                const uint64_t rv = d2_list[di].val;
                                if (rv == x) continue;
                                const bool rev_sub = (rv > x);
                                const uint64_t q = rev_sub ? ((rv - x) / bv) : ((x - rv) / bv);
                                if (q < 1) continue;
                                uint64_t lrec = 0;
                                if (find_o1_le3(q, std::min(3, best.cost - c0 - 5), avail_scratch,
                                                lrec)) {
                                    push_child(q, c0 + 4, pidx, mrec, d2_list[di].recipe,
                                               rev_sub ? 2 : 0, false);
                                } else if (pushed < max_emit_d2 && q >= 2 &&
                                           (!rev_sub || rv < (x << 1))) {
                                    push_child(q, c0 + 4, pidx, mrec, d2_list[di].recipe,
                                               rev_sub ? 2 : 0, false);
                                    ++pushed;
                                }
                            }
                        }
                        // Case 1: d2 % bv == rem1 (x + d2 <= L)
                        {
                            auto [lo, hi] = equal_range_rem(tbl, rem1);
                            const std::size_t scan_end = std::min(hi, lo + d2_scan_cap);
                            int pushed = 0;
                            for (std::size_t k = lo; k < scan_end; ++k) {
                                const uint32_t di = tbl[k].idx;
                                const uint64_t rv = d2_list[di].val;
                                if (static_cast<__uint128_t>(x) + rv > L128) continue;
                                const uint64_t q = (x + rv) / bv;
                                if (q < 1) continue;
                                uint64_t lrec = 0;
                                if (find_o1_le3(q, std::min(3, best.cost - c0 - 5), avail_scratch,
                                                lrec)) {
                                    push_child(q, c0 + 4, pidx, mrec, d2_list[di].recipe, 1, false);
                                } else if (pushed < max_emit_d2 && q >= 2) {
                                    push_child(q, c0 + 4, pidx, mrec, d2_list[di].recipe, 1, false);
                                    ++pushed;
                                }
                            }
                        }
                    }
                }

                // 4. S1 divisor expansion (x = q * s1 +- {B, S1, D2})!
                if (!fast_mode && depth <= 1 && fi < 16 && c0 + 3 < best.cost) {
                    const int n_s1 = static_cast<int>(s1.size());
                    const int max_rc = (depth == 0) ? 2 : 1;
                    for (int si = 0; si < n_s1; ++si) {
                        const uint64_t sv = s1[si].val;
                        if (sv < 3 || sv >= x) continue;
                        const uint64_t q = x / sv;
                        const uint64_t rem = x % sv;
                        const uint64_t mrec = pack_s1(si);
                        if (rem == 0) {
                            push_child(q, c0 + 2, pidx, mrec, 0, 3, false);
                        } else {
                            uint64_t rrec = 0;
                            if (find_u2(rem, rrec) && rec_cost(rrec) <= max_rc &&
                                c0 + 3 + rec_cost(rrec) < best.cost) {
                                push_child(q, c0 + 3 + rec_cost(rrec), pidx, mrec, rrec, 0, false);
                            }
                            if (static_cast<__uint128_t>(q + 1) * sv <= L128) {
                                const uint64_t rm = sv - rem;
                                if (find_u2(rm, rrec) && rec_cost(rrec) <= max_rc &&
                                    c0 + 3 + rec_cost(rrec) < best.cost) {
                                    push_child(q + 1, c0 + 3 + rec_cost(rrec), pidx, mrec, rrec, 1,
                                               false);
                                }
                            }
                        }
                    }
                }
            }

            if (next_nodes.empty()) break;
            std::sort(next_nodes.begin(), next_nodes.end(), [&](int a, int b) {
                double sa = pool[a].cost + static_cast<double>(std::bit_width(pool[a].val)) / 11.5;
                double sb = pool[b].cost + static_cast<double>(std::bit_width(pool[b].val)) / 11.5;
                return sa < sb;
            });
            frontier.clear();
            for (int id : next_nodes) {
                bool dup = false;
                for (int prev : frontier) {
                    if (pool[prev].val == pool[id].val) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    frontier.push_back(id);
                    if (static_cast<int>(frontier.size()) >= beam_width) break;
                }
            }
        }
    }

    ExprPlan build_guaranteed_fallback(uint64_t T, int r0, int r1, int num_regs) const {
        ExprPlan plan;
        int one_reg = reg_of_one;
        int best_m_idx = -1;
        uint64_t best_m = 0;
        for (int bi = 0; bi < bank.K; ++bi) {
            uint64_t v = bank.vals[bi];
            if (v >= 2 && v <= T / 2 && v <= (1ULL << 18) && v > best_m) {
                best_m = v;
                best_m_idx = bi;
            }
        }
        if (best_m_idx >= 0 && r1 >= 0 && r1 != r0) {
            std::vector<uint64_t> digits;
            uint64_t x = T;
            bool ok = true;
            while (x > 0) {
                uint64_t d = x % best_m;
                uint64_t rrec = 0;
                if (d > 0 && !find_u2(d, rrec)) {
                    ok = false;
                    break;
                }
                digits.push_back(d);
                x /= best_m;
            }
            if (ok && !digits.empty()) {
                std::vector<santa2026::Instruction> mops;
                uint64_t top_rec = 0;
                find_u2(digits.back(), top_rec);
                int reg = emit_recipe(top_rec, r0, -1, mops);
                for (int k = static_cast<int>(digits.size()) - 2; k >= 0; --k) {
                    mops.push_back(santa2026::Instruction{'*', reg, best_m_idx, r0});
                    reg = r0;
                    if (digits[k] > 0) {
                        uint64_t drec = 0;
                        find_u2(digits[k], drec);
                        int rd = emit_recipe(drec, r1, -1, mops);
                        mops.push_back(santa2026::Instruction{'+', r0, rd, r0});
                    }
                }
                if (check_plan_exec(bank, mops, reg, T, num_regs)) {
                    plan.ops = std::move(mops);
                    plan.result_reg = reg;
                    plan.cost = static_cast<int>(plan.ops.size());
                    plan.valid = true;
                    plan.method = MethodTag::Fallback;
                    return plan;
                }
            }
        }

        std::vector<santa2026::Instruction> ops;
        if (one_reg < 0) {
            ops.push_back(santa2026::Instruction{'/', 0, 0, r1});
            one_reg = r1;
        }
        if (T == 1) {
            plan.ops = std::move(ops);
            plan.result_reg = one_reg;
            plan.cost = static_cast<int>(plan.ops.size());
            plan.valid = true;
            plan.method = MethodTag::Fallback;
            return plan;
        }
        int hi_bit = static_cast<int>(std::bit_width(T)) - 1;
        bool started = false;
        for (int b = hi_bit - 1; b >= 0; --b) {
            if (!started) {
                ops.push_back(santa2026::Instruction{'+', one_reg, one_reg, r0});
                started = true;
            } else {
                ops.push_back(santa2026::Instruction{'+', r0, r0, r0});
            }
            if ((T >> b) & 1ULL) {
                ops.push_back(santa2026::Instruction{'+', r0, one_reg, r0});
            }
        }
        plan.ops = std::move(ops);
        plan.result_reg = r0;
        plan.cost = static_cast<int>(plan.ops.size());
        plan.valid = check_plan_exec(bank, plan.ops, plan.result_reg, T, num_regs);
        plan.method = MethodTag::Fallback;
        return plan;
    }

    // ---- Path 3b: Exact Factor Decomposition (T = d * q and T = d1 * d2 * d3) ----
    // Uses precomputed proper divisors d | T (2 <= d <= sqrt(T), sorted descending = most balanced first).
    void run_factored_product(
        uint64_t T,
        const std::vector<uint64_t>& divs,
        int r0,
        int r1,
        int r2,
        int avail_scratch,
        bool fast_mode,
        int num_regs,
        ExprPlan& best) const {
        if (divs.empty() || avail_scratch < 2 || best.cost <= 3) return;

        struct U2Div {
            uint64_t val;
            uint64_t rec;
            int cost;
        };
        std::vector<U2Div> u2_divs;
        u2_divs.reserve(32);

        // 1. O(1) Exact 2-factor check: T = d * q where d, q in U2 U Ext3!
        for (uint64_t d : divs) {
            const uint64_t q = T / d;
            uint64_t drec = 0, qrec = 0;
            const bool d_ok = find_o1_le3(d, std::min(3, best.cost - 2), avail_scratch, drec);
            const bool q_ok = find_o1_le3(q, std::min(3, best.cost - 2), avail_scratch, qrec);
            if (d_ok && rec_cost(drec) <= 2 && rec_scratch(drec) <= 1) {
                u2_divs.push_back(U2Div{d, drec, rec_cost(drec)});
            }
            if (q_ok && q != d && rec_cost(qrec) <= 2 && rec_scratch(qrec) <= 1) {
                u2_divs.push_back(U2Div{q, qrec, rec_cost(qrec)});
            }
            if (d_ok && q_ok) {
                const int cd = rec_cost(drec);
                const int cq = rec_cost(qrec);
                if (cd + cq + 1 < best.cost) {
                    const int sd = rec_scratch(drec);
                    const int sq = rec_scratch(qrec);
                    if (sd <= avail_scratch && sq <= avail_scratch - 1) {
                        std::vector<santa2026::Instruction> ops;
                        int rd = emit_recipe(drec, r0, r1, ops);
                        int rq = emit_recipe(qrec, r1, r2, ops);
                        ops.push_back(santa2026::Instruction{'*', rd, rq, r0});
                        consider_plan(T, std::move(ops), r0, MethodTag::ExactDiv, num_regs, best);
                    } else if (sq <= avail_scratch && sd <= avail_scratch - 1) {
                        std::vector<santa2026::Instruction> ops;
                        int rq = emit_recipe(qrec, r0, r1, ops);
                        int rd = emit_recipe(drec, r1, r2, ops);
                        ops.push_back(santa2026::Instruction{'*', rq, rd, r0});
                        consider_plan(T, std::move(ops), r0, MethodTag::ExactDiv, num_regs, best);
                    }
                }
            }
        }
        if (best.cost <= 3) return;

        // 2. O(1) Exact 3-factor check: T = a * b * c where a, b in u2_divs (1-scratch) and c in U2 U Ext3!
        if (u2_divs.size() >= 2 && best.cost >= 5) {
            std::sort(u2_divs.begin(), u2_divs.end(),
                      [](const U2Div& x, const U2Div& y) { return x.val > y.val; });
            const std::size_t nu = std::min<std::size_t>(u2_divs.size(), 40);
            for (std::size_t i = 0; i < nu; ++i) {
                const auto& a = u2_divs[i];
                if (a.cost + 4 >= best.cost) continue;
                const uint64_t rem1 = T / a.val;
                for (std::size_t j = i; j < nu; ++j) {
                    const auto& b = u2_divs[j];
                    if (a.cost + b.cost + 3 >= best.cost) continue;
                    if (rem1 < b.val || (rem1 % b.val) != 0) continue;
                    const uint64_t c = rem1 / b.val;
                    if (c < 2) continue;
                    uint64_t crec = 0;
                    const int max_cc = std::min(3, best.cost - a.cost - b.cost - 3);
                    if (max_cc < 0) continue;
                    if (find_o1_le3(c, max_cc, avail_scratch, crec)) {
                        std::vector<santa2026::Instruction> ops;
                        int rc = emit_recipe(crec, r0, r1, ops);
                        int ra = emit_recipe(a.rec, r1, -1, ops);
                        ops.push_back(santa2026::Instruction{'*', rc, ra, r0});
                        int rb = emit_recipe(b.rec, r1, -1, ops);
                        ops.push_back(santa2026::Instruction{'*', r0, rb, r0});
                        consider_plan(T, std::move(ops), r0, MethodTag::ExactDiv, num_regs, best);
                    }
                }
            }
        }
        if (fast_mode || best.cost <= 4) return;

        // 3a. Full-mode: known d in U2 (<=2 ops, 1 scratch) + solve q = T / d!
        if (!u2_divs.empty()) {
            std::sort(u2_divs.begin(), u2_divs.end(), [](const U2Div& x, const U2Div& y) {
                double sx = x.cost - static_cast<double>(std::bit_width(x.val)) / 10.5;
                double sy = y.cost - static_cast<double>(std::bit_width(y.val)) / 10.5;
                return sx < sy;
            });
            const std::size_t cap = std::min<std::size_t>(u2_divs.size(), 10);
            for (std::size_t i = 0; i < cap; ++i) {
                const auto& d = u2_divs[i];
                const uint64_t q = T / d.val;
                const int q_budget = best.cost - d.cost - 1;
                if (q_budget <= 2) continue;
                ExprPlan q_plan;
                q_plan.cost = q_budget;
                solve_subvalue(q, r0, r1, r2, avail_scratch, q_budget, false, num_regs, q_plan,
                               true);
                if (i < 4 && q_plan.cost > 4 && q >= 65536 && d.cost + 4 < best.cost) {
                    run_sorted_qr_and_horner(q, r0, r1, r2, avail_scratch, true, num_regs, q_plan);
                }
                if (q_plan.valid && q_plan.cost + d.cost + 1 < best.cost) {
                    std::vector<santa2026::Instruction> ops = std::move(q_plan.ops);
                    int rq = q_plan.result_reg;
                    int rd = emit_recipe(d.rec, (rq == r0) ? r1 : r0, -1, ops);
                    ops.push_back(santa2026::Instruction{'*', rq, rd, r0});
                    consider_plan(T, std::move(ops), r0, MethodTag::ExactDiv, num_regs, best);
                }
            }
        }

        // 3b. Full-mode balanced split: T = q * d (neither in U2!) solved via two independent solve_subvalue!
        if (avail_scratch >= 3 && best.cost >= 6) {
            int tried = 0;
            for (uint64_t d : divs) {
                if (tried >= 8) break;
                const uint64_t q = T / d;
                const int bw_q = static_cast<int>(std::bit_width(q));
                const int bw_d = static_cast<int>(std::bit_width(d));
                if (bw_q > 38 || bw_d < 8) continue;
                ++tried;

                ExprPlan q_plan;
                const int max_qc = best.cost - 4;
                if (max_qc <= 2) continue;
                solve_subvalue(q, r0, r1, r2, 3, max_qc, false, num_regs, q_plan, true);
                if (!q_plan.valid || q_plan.cost + 3 >= best.cost) continue;

                // Preserve q_plan.result_reg in r0!
                int rq = q_plan.result_reg;
                int s1_r = (rq == r0) ? r1 : r0;
                int s2_r = (rq == r2) ? r1 : r2;
                if (s1_r == s2_r) s2_r = -1;

                ExprPlan d_plan;
                const int max_dc = best.cost - q_plan.cost - 1;
                solve_subvalue(d, s1_r, s2_r, -1, (s2_r >= 0) ? 2 : 1, max_dc, false, num_regs,
                               d_plan, true);
                if (d_plan.valid && q_plan.cost + d_plan.cost + 1 < best.cost) {
                    std::vector<santa2026::Instruction> ops = std::move(q_plan.ops);
                    ops.insert(ops.end(), d_plan.ops.begin(), d_plan.ops.end());
                    ops.push_back(santa2026::Instruction{'*', rq, d_plan.result_reg, r0});
                    consider_plan(T, std::move(ops), r0, MethodTag::ExactDiv, num_regs, best);
                }
            }
        }
    }

    ExprPlan match_target(
        uint64_t T,
        int r0,
        int r1,
        int r2,
        int avail_scratch,
        int cost_cap,
        bool fast_mode,
        int num_regs = 48,
        bool allow_exact_div = true,
        const std::vector<uint64_t>* precomp_divs = nullptr) const {
        ExprPlan best;
        best.cost = cost_cap + 1;
        if (T < 1 || T > bank.limit) return best;

        // Path 0: Direct <= 3 ops & 1-level direct sorted neighbor
        {
            ExprPlan sub;
            solve_subvalue(T, r0, r1, r2, avail_scratch, best.cost, fast_mode, num_regs, sub, true);
            if (sub.valid && sub.cost < best.cost) {
                best = std::move(sub);
            }
        }
        if (best.cost <= 3) return best;

        // Path 1 & 2: 2-Level Sorted-(D2+Ext3) Quotient-Residual + 2-Level Horner
        run_sorted_qr_and_horner(T, r0, r1, r2, avail_scratch, fast_mode, num_regs, best);
        if (best.cost <= 4) return best;

        // Path 3: Exact-Division Multiples (T' = d * T <= limit -> solve(T'), then / d!)
        if (allow_exact_div && best.cost >= 3 &&
            static_cast<__uint128_t>(T) * 2 <= static_cast<__uint128_t>(bank.limit)) {
            const __uint128_t L128 = static_cast<__uint128_t>(bank.limit);
            const int K = bank.K;

            std::vector<int> valid_b_divs;
            valid_b_divs.reserve(K);
            for (int bi = 0; bi < K; ++bi) {
                const uint64_t d = bank.vals[bi];
                if (d < 2) continue;
                const __uint128_t tp = static_cast<__uint128_t>(T) * d;
                if (tp > L128) continue;
                valid_b_divs.push_back(bi);
                const uint64_t t64 = static_cast<uint64_t>(tp);
                uint64_t rec = 0, d3_u2 = 0;
                char d3_op = '+';
                int d3_b = 0;
                bool d3_rev = false, is_dyn = false;
                if (find_any_le3(t64, std::min(3, best.cost - 2), avail_scratch, rec,
                                 d3_u2, d3_op, d3_b, d3_rev, is_dyn, !fast_mode)) {
                    std::vector<santa2026::Instruction> ops;
                    int rt = is_dyn ? emit_dyn_d3(d3_u2, d3_op, d3_b, d3_rev, r0, ops)
                                    : emit_recipe(rec, r0, r1, ops);
                    ops.push_back(santa2026::Instruction{'/', rt, bi, r0});
                    consider_plan(T, std::move(ops), r0, MethodTag::ExactDiv, num_regs, best);
                }
            }

            if (!fast_mode && best.cost >= 5 && avail_scratch >= 2) {
                const uint64_t max_d = bank.limit / T;
                auto it_hi = std::upper_bound(
                    s1.begin(), s1.end(), max_d,
                    [](uint64_t x, const S1Entry& e) { return x < e.val; });
                const int n_ok = static_cast<int>(it_hi - s1.begin());
                for (int si = 0; si < n_ok; ++si) {
                    const uint64_t d = s1[si].val;
                    if (d < 2) continue;
                    const uint64_t t64 = T * d;
                    uint64_t rec = 0;
                    if (find_o1_le3(t64, std::min(3, best.cost - 3), avail_scratch, rec)) {
                        std::vector<santa2026::Instruction> ops;
                        int rt = emit_recipe(rec, r0, r1, ops);
                        int rd = emit_recipe(pack_s1(si), r1, -1, ops);
                        ops.push_back(santa2026::Instruction{'/', rt, rd, r0});
                        consider_plan(T, std::move(ops), r0, MethodTag::ExactDiv, num_regs, best);
                    }
                }
            }

            // Fast recursive solve on top valid d in B (cost +1 op!)
            if (!valid_b_divs.empty() && best.cost >= 5) {
                std::sort(valid_b_divs.begin(), valid_b_divs.end(),
                          [&](int a, int b) { return bank.vals[a] < bank.vals[b]; });
                const int n_sub = std::min<int>(static_cast<int>(valid_b_divs.size()),
                                                fast_mode ? 1 : 8);
                const int n_deep = fast_mode ? 0 : std::min<int>(n_sub, 3);
                for (int k = 0; k < n_sub; ++k) {
                    const int bi = valid_b_divs[k];
                    const uint64_t t64 = T * bank.vals[bi];
                    ExprPlan sub;
                    sub.cost = best.cost - 1;
                    solve_subvalue(t64, r0, r1, r2, avail_scratch, sub.cost, fast_mode, num_regs,
                                   sub, (k < 4));
                    if (k < n_deep && sub.cost > 4) {
                        run_sorted_qr_and_horner(t64, r0, r1, r2, avail_scratch, true, num_regs,
                                                 sub);
                    }
                    if (sub.valid && sub.cost + 1 < best.cost) {
                        std::vector<santa2026::Instruction> ops = std::move(sub.ops);
                        ops.push_back(santa2026::Instruction{'/', sub.result_reg, bi, r0});
                        consider_plan(T, std::move(ops), r0, MethodTag::ExactDiv, num_regs, best);
                    }
                }
            }
        }

        // Path 3b: Exact Factor Decomposition (T = d * q and T = d1 * d2 * d3)
        if (allow_exact_div && best.cost >= 4 && T >= 16) {
            if (precomp_divs != nullptr) {
                if (!precomp_divs->empty()) {
                    run_factored_product(T, *precomp_divs, r0, r1, r2, avail_scratch, fast_mode,
                                         num_regs, best);
                }
            } else if (!fast_mode) {
                std::vector<uint64_t> tmp_divs;
                enumerate_divisors_u64(T, tmp_divs, 256);
                if (!tmp_divs.empty()) {
                    run_factored_product(T, tmp_divs, r0, r1, r2, avail_scratch, fast_mode,
                                         num_regs, best);
                }
            }
        }

        // Path 4: Supercharged Exact Modular Inverse Beam Search!
        if (best.cost >= (fast_mode ? 8 : 5)) {
            run_backward_beam(T, r0, r1, r2, avail_scratch, fast_mode, num_regs, best);
        }

        if (!best.valid) {
            best = build_guaranteed_fallback(T, r0, r1, num_regs);
        }
        return best;
    }
};

}  // namespace bbv2
