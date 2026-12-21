#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace d3wc {

__extension__ using u128 = unsigned __int128;

inline constexpr int kMaxInstructions = 4096;
inline constexpr std::size_t kMaxProgramBytes = 131072;
inline constexpr int kMaxRegisters = 64;

enum class Op : uint8_t {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
};

inline constexpr char op_to_char(Op op) noexcept {
    switch (op) {
        case Op::Add: return '+';
        case Op::Sub: return '-';
        case Op::Mul: return '*';
        case Op::Div: return '/';
    }
    return '+';
}

inline constexpr bool char_to_op(char c, Op& out) noexcept {
    switch (c) {
        case '+': out = Op::Add; return true;
        case '-': out = Op::Sub; return true;
        case '*': out = Op::Mul; return true;
        case '/': out = Op::Div; return true;
        default: return false;
    }
}

struct Instruction {
    Op op = Op::Add;
    int i = 0;
    int j = 0;
    int d = 0;
};

struct Puzzle {
    std::string id;
    std::vector<uint64_t> starting_values;
    std::vector<uint64_t> targets;
    uint64_t value_limit = 0;
    int registers = 48;
};

inline bool try_apply(Op op, uint64_t a, uint64_t b, uint64_t value_limit, uint64_t& out) noexcept {
    if (a == 0 || b == 0) return false;
    switch (op) {
        case Op::Add: {
            u128 s = static_cast<u128>(a) + static_cast<u128>(b);
            if (s == 0 || s > static_cast<u128>(value_limit)) return false;
            out = static_cast<uint64_t>(s);
            return true;
        }
        case Op::Sub: {
            if (a <= b) return false;
            uint64_t r = a - b;
            if (r > value_limit) return false;
            out = r;
            return true;
        }
        case Op::Mul: {
            u128 p = static_cast<u128>(a) * static_cast<u128>(b);
            if (p == 0 || p > static_cast<u128>(value_limit)) return false;
            out = static_cast<uint64_t>(p);
            return true;
        }
        case Op::Div: {
            if (a % b != 0) return false;
            uint64_t q = a / b;
            if (q == 0 || q > value_limit) return false;
            out = q;
            return true;
        }
    }
    return false;
}

inline constexpr int bit_len(uint64_t x) noexcept {
    return x == 0 ? 0 : (64 - std::countl_zero(x));
}

inline constexpr int log_bucket(uint64_t x) noexcept {
    int bl = bit_len(x);
    int sub = 0;
    if (bl > 5) {
        sub = static_cast<int>((x >> (bl - 5)) & 0xFU);
    } else if (bl > 1) {
        sub = static_cast<int>((x << (5 - bl)) & 0xFU);
    }
    return (bl - 1) * 16 + sub;
}

inline constexpr int kNumLogBuckets = 1024;

// Compact entries (16 bytes for D3Entry).
struct D1Entry {
    uint64_t val = 0;
    // bits [0..1]: op, [2..7]: lhs_b (0..63), [8..13]: rhs_b (0..63)
    uint32_t recipe = 0;
    uint32_t pad = 0;

    static constexpr uint32_t pack(Op op, uint32_t lhs_b, uint32_t rhs_b) noexcept {
        return (static_cast<uint32_t>(op) & 3U) | ((lhs_b & 63U) << 2) | ((rhs_b & 63U) << 8);
    }
    Op op() const noexcept { return static_cast<Op>(recipe & 3U); }
    uint32_t lhs_b() const noexcept { return (recipe >> 2) & 63U; }
    uint32_t rhs_b() const noexcept { return (recipe >> 8) & 63U; }
};

struct D2Entry {
    uint64_t val = 0;
    // bits [0..1]: op, [2]: swapped (1 => B op D1), [3..8]: b_idx (0..63), [9..28]: d1_idx (20b)
    uint64_t recipe = 0;

    static constexpr uint64_t pack(Op op, bool swapped, uint32_t d1_idx, uint32_t b_idx) noexcept {
        return (static_cast<uint64_t>(op) & 3ULL)
             | (static_cast<uint64_t>(swapped ? 1U : 0U) << 2)
             | ((static_cast<uint64_t>(b_idx) & 63ULL) << 3)
             | ((static_cast<uint64_t>(d1_idx) & 0xFFFFFULL) << 9);
    }
    Op op() const noexcept { return static_cast<Op>(recipe & 3ULL); }
    bool swapped() const noexcept { return ((recipe >> 2) & 1ULL) != 0; }
    uint32_t b_idx() const noexcept { return static_cast<uint32_t>((recipe >> 3) & 63ULL); }
    uint32_t d1_idx() const noexcept { return static_cast<uint32_t>((recipe >> 9) & 0xFFFFFULL); }
};

struct D3Entry {
    uint64_t val = 0;
    // bit [0]: kind (0 => D2 op B, 1 => D1 op D1)
    // bits [1..2]: op
    // if kind == 0: bit [3]: swapped (1 => B op D2), bits [4..9]: b_idx (6b), bits [10..33]: d2_idx (24b)
    // if kind == 1: bits [4..23]: lhs_d1 (20b), bits [24..43]: rhs_d1 (20b)
    uint64_t recipe = 0;

    static constexpr uint64_t pack_d2_b(Op op, bool swapped, uint32_t d2_idx, uint32_t b_idx) noexcept {
        return (static_cast<uint64_t>(op) << 1)
             | (static_cast<uint64_t>(swapped ? 1U : 0U) << 3)
             | ((static_cast<uint64_t>(b_idx) & 63ULL) << 4)
             | ((static_cast<uint64_t>(d2_idx) & 0xFFFFFFULL) << 10);
    }
    static constexpr uint64_t pack_d1_d1(Op op, uint32_t lhs_d1, uint32_t rhs_d1) noexcept {
        return 1ULL
             | (static_cast<uint64_t>(op) << 1)
             | ((static_cast<uint64_t>(lhs_d1) & 0xFFFFFULL) << 4)
             | ((static_cast<uint64_t>(rhs_d1) & 0xFFFFFULL) << 24);
    }
    bool is_d1_d1() const noexcept { return (recipe & 1ULL) != 0; }
    Op op() const noexcept { return static_cast<Op>((recipe >> 1) & 3ULL); }
    bool swapped() const noexcept { return ((recipe >> 3) & 1ULL) != 0; }
    uint32_t b_idx() const noexcept { return static_cast<uint32_t>((recipe >> 4) & 63ULL); }
    uint32_t d2_idx() const noexcept { return static_cast<uint32_t>((recipe >> 10) & 0xFFFFFFULL); }
    uint32_t lhs_d1() const noexcept { return static_cast<uint32_t>((recipe >> 4) & 0xFFFFFULL); }
    uint32_t rhs_d1() const noexcept { return static_cast<uint32_t>((recipe >> 24) & 0xFFFFFULL); }
};

static_assert(sizeof(D3Entry) == 16, "D3Entry must be exactly 16 bytes");

enum class ExprLevel : uint8_t {
    None = 255,
    B = 0,
    D1 = 1,
    D2 = 2,
    D3 = 3,
};

struct ExprRef {
    ExprLevel level = ExprLevel::None;
    uint32_t idx = 0;
    uint64_t val = 0;

    bool valid() const noexcept { return level != ExprLevel::None; }
    int cost() const noexcept {
        return level == ExprLevel::None ? 999 : static_cast<int>(level);
    }
};

enum class TemplateKind : uint8_t {
    A_Dedup = 0,         // 0 ops: val(u) already exists in A(u)
    A_Op_A = 1,          // 1 op: a op b directly from A(u)
    D1 = 2,              // 1 op
    D2 = 3,              // 2 ops
    D3 = 4,              // 3 ops
    D3_AddSub_B = 5,     // 4 ops
    D3_Mul_B = 6,        // 4 ops
    D3_Div_B = 7,        // 4 ops
    D2_AddSub_D1 = 8,    // 4 ops
    D2_MulDiv_D1 = 9,    // 4 ops
    D2_AddSub_D2 = 10,   // 5 ops
    D2_MulDiv_D2 = 11,   // 5 ops
    D3_AddSub_D1 = 12,   // 5 ops
    D3_MulDiv_D1 = 13,   // 5 ops
    D3_OpB_AddSub_B = 14,// 5 ops: (D3 op B) +- B
    D3_AddSub_D2 = 15,   // 6 ops
    D3_MulDiv_D2 = 16,   // 6 ops
    D2MulB_AddSub_D2 = 17,// 6 ops: (D2 * B) +- D2
    D3MulB_AddSub_D1 = 18,// 6 ops: (D3 * B) +- D1
    D3DivB_AddSub_D1 = 19,// 6 ops: (D3 / B) +- D1
    D3_AddSub_D3 = 20,   // 7 ops: two-pointer MITM
    D3_MulDiv_D3 = 21,   // 7 ops
    D3MulB_AddSub_D2 = 22,// 7 ops: (D3 * B) +- D2
    D3DivB_AddSub_D2 = 23,// 7 ops: (D3 / B) +- D2
    D3MulB_AddSub_D3 = 24,// 8 ops: (D3 * B) +- D3
    D3DivB_AddSub_D3 = 25,// 8 ops: (D3 / B) +- D3
    Count = 26
};

inline constexpr const char* template_name(TemplateKind k) noexcept {
    switch (k) {
        case TemplateKind::A_Dedup:          return "A_dedup(0)";
        case TemplateKind::A_Op_A:           return "A_op_A(1)";
        case TemplateKind::D1:               return "D1(1)";
        case TemplateKind::D2:               return "D2(2)";
        case TemplateKind::D3:               return "D3(3)";
        case TemplateKind::D3_AddSub_B:      return "D3+-B(4)";
        case TemplateKind::D3_Mul_B:         return "D3*B(4)";
        case TemplateKind::D3_Div_B:         return "D3/B(4)";
        case TemplateKind::D2_AddSub_D1:     return "D2+-D1(4)";
        case TemplateKind::D2_MulDiv_D1:     return "D2*/D1(4)";
        case TemplateKind::D2_AddSub_D2:     return "D2+-D2(5)";
        case TemplateKind::D2_MulDiv_D2:     return "D2*/D2(5)";
        case TemplateKind::D3_AddSub_D1:     return "D3+-D1(5)";
        case TemplateKind::D3_MulDiv_D1:     return "D3*/D1(5)";
        case TemplateKind::D3_OpB_AddSub_B:  return "(D3opB)+-B(5)";
        case TemplateKind::D3_AddSub_D2:     return "D3+-D2(6)";
        case TemplateKind::D3_MulDiv_D2:     return "D3*/D2(6)";
        case TemplateKind::D2MulB_AddSub_D2: return "(D2*B)+-D2(6)";
        case TemplateKind::D3MulB_AddSub_D1: return "(D3*B)+-D1(6)";
        case TemplateKind::D3DivB_AddSub_D1: return "(D3/B)+-D1(6)";
        case TemplateKind::D3_AddSub_D3:     return "D3+-D3(7)";
        case TemplateKind::D3_MulDiv_D3:     return "D3*/D3(7)";
        case TemplateKind::D3MulB_AddSub_D2: return "(D3*B)+-D2(7)";
        case TemplateKind::D3DivB_AddSub_D2: return "(D3/B)+-D2(7)";
        case TemplateKind::D3MulB_AddSub_D3: return "(D3*B)+-D3(8)";
        case TemplateKind::D3DivB_AddSub_D3: return "(D3/B)+-D3(8)";
        case TemplateKind::Count:            return "unknown";
    }
    return "unknown";
}

inline constexpr uint64_t mix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Fast 64-bit deterministic Miller-Rabin + Pollard-Rho factorization.
namespace factor {

inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t m) noexcept {
    return static_cast<uint64_t>((static_cast<u128>(a) * static_cast<u128>(b)) % m);
}

inline uint64_t pow_mod(uint64_t a, uint64_t e, uint64_t m) noexcept {
    uint64_t r = 1 % m;
    a %= m;
    while (e > 0) {
        if (e & 1ULL) r = mul_mod(r, a, m);
        a = mul_mod(a, a, m);
        e >>= 1;
    }
    return r;
}

inline bool is_prime(uint64_t n) noexcept {
    if (n < 2) return false;
    static constexpr uint64_t small_primes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : small_primes) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1ULL) == 0) {
        d >>= 1;
        ++s;
    }
    static constexpr uint64_t witnesses[] = {
        2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL
    };
    for (uint64_t a : witnesses) {
        if (a % n == 0) continue;
        uint64_t x = pow_mod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = mul_mod(x, x, n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

inline uint64_t pollard_rho_step(uint64_t n) noexcept {
    if ((n & 1ULL) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (uint64_t c = 1; c < 64; ++c) {
        uint64_t y = 2;
        uint64_t r = 1;
        uint64_t q = 1;
        uint64_t g = 1;
        uint64_t x = y;
        uint64_t ys = y;
        auto f = [&](uint64_t v) noexcept {
            uint64_t sq = mul_mod(v, v, n);
            return sq + c >= n ? (sq + c - n) : (sq + c);
        };
        int iters = 0;
        while (g == 1 && iters < 20000) {
            x = y;
            for (uint64_t i = 0; i < r; ++i) y = f(y);
            uint64_t k = 0;
            while (k < r && g == 1) {
                ys = y;
                uint64_t lim = std::min<uint64_t>(128, r - k);
                for (uint64_t i = 0; i < lim; ++i) {
                    y = f(y);
                    uint64_t diff = x > y ? (x - y) : (y - x);
                    q = mul_mod(q, diff, n);
                }
                g = std::gcd(q, n);
                k += lim;
                ++iters;
            }
            r <<= 1;
        }
        if (g == n) {
            do {
                ys = f(ys);
                uint64_t diff = x > ys ? (x - ys) : (ys - x);
                g = std::gcd(diff, n);
            } while (g == 1);
        }
        if (g > 1 && g < n) return g;
    }
    return n;
}

inline void factorize_rec(uint64_t n, std::vector<uint64_t>& factors) {
    if (n <= 1) return;
    if (is_prime(n)) {
        factors.push_back(n);
        return;
    }
    uint64_t d = pollard_rho_step(n);
    if (d == n) {
        factors.push_back(n);
        return;
    }
    factorize_rec(d, factors);
    factorize_rec(n / d, factors);
}

inline std::vector<uint64_t> enumerate_divisors(uint64_t n, std::size_t max_divs = 2048) {
    std::vector<uint64_t> pf;
    if (n <= 1) return {1};
    static constexpr uint64_t sp[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
        73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127
    };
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
    std::size_t i = 0;
    while (i < pf.size()) {
        std::size_t j = i;
        while (j < pf.size() && pf[j] == pf[i]) ++j;
        uint64_t p = pf[i];
        std::size_t cnt = j - i;
        std::size_t cur_sz = divs.size();
        uint64_t p_pow = 1;
        for (std::size_t c = 0; c < cnt; ++c) {
            p_pow *= p;
            for (std::size_t k = 0; k < cur_sz; ++k) {
                if (divs.size() >= max_divs) return divs;
                divs.push_back(divs[k] * p_pow);
            }
        }
        i = j;
    }
    return divs;
}

}  // namespace factor

}  // namespace d3wc
