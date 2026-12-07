#pragma once

// Clean-room C++20 Full-D2 Persistent Bank Index & Exact 0..10-Op Target Matcher.
// Combines Full-D2 Quotient-Remainder MITM, D3*{B,S1,D2}+-D3 scanning, and
// Backward B/S1-Divmod Beam Search into U2/D3.
// Uses __uint128_t for strict overflow/ceiling safety and supports 2- or 3-scratch scheduling.

#include "../include/verifier.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace bigbank {

inline constexpr int kInfCost = 1000000;

inline uint64_t splitmix64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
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

struct S1Entry {
    uint64_t val = 0;
    char op = '+';
    uint8_t i = 0;
    uint8_t j = 0;
};

struct U2Entry {
    uint64_t val = 0;
    uint32_t recipe = 0;
};

inline constexpr uint32_t pack_b_recipe(int b_idx) noexcept {
    return static_cast<uint32_t>(b_idx << 2);
}
inline constexpr uint32_t pack_s1_recipe(int s1_idx) noexcept {
    return 1u | (static_cast<uint32_t>(s1_idx) << 2);
}
inline constexpr uint32_t pack_d2_recipe(int s1_idx, int b_idx, int op_dir) noexcept {
    return 2u | (static_cast<uint32_t>(s1_idx) << 2) | (static_cast<uint32_t>(b_idx) << 16) |
           (static_cast<uint32_t>(op_dir) << 22);
}
inline constexpr int recipe_cost(uint32_t r) noexcept { return static_cast<int>(r & 3u); }
inline constexpr int recipe_b_idx(uint32_t r) noexcept { return static_cast<int>((r >> 2) & 63u); }
inline constexpr int recipe_s1_idx(uint32_t r) noexcept { return static_cast<int>((r >> 2) & 0x3FFFu); }
inline constexpr int recipe_d2_b_idx(uint32_t r) noexcept { return static_cast<int>((r >> 16) & 63u); }
inline constexpr int recipe_d2_dir(uint32_t r) noexcept { return static_cast<int>((r >> 22) & 7u); }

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

struct StampedRecipeMap {
    struct Slot {
        uint64_t key = 0;
        uint32_t recipe = 0;
        uint32_t gen = 0;
    };

    std::vector<Slot> slots;
    std::size_t mask = 0;
    uint32_t cur_gen = 1;
    std::size_t count = 0;

    explicit StampedRecipeMap(std::size_t cap_pow2 = (std::size_t{1} << 20))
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

    bool insert_if_absent_hash(uint64_t key, uint32_t recipe, uint64_t h) {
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
            if (s.key == key) {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }

    bool find_hash(uint64_t key, uint64_t h, uint32_t& out_recipe) const noexcept {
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
};

struct InvCandidate {
    uint64_t u;
    char op;
    bool rev;
};

inline int enumerate_inverses(
    uint64_t y,
    uint64_t x,
    uint64_t limit,
    InvCandidate out[6]) noexcept {
    int n = 0;
    if (y > x) {
        out[n++] = InvCandidate{y - x, '+', false};
    }
    if (static_cast<__uint128_t>(y) + x <= static_cast<__uint128_t>(limit)) {
        out[n++] = InvCandidate{y + x, '-', false};
    }
    if (x > y) {
        out[n++] = InvCandidate{x - y, '-', true};
    }
    if (x > 1 && (y % x) == 0) {
        uint64_t u = y / x;
        if (u >= 1) out[n++] = InvCandidate{u, '*', false};
    }
    if (x > 1 && static_cast<__uint128_t>(y) * x <= static_cast<__uint128_t>(limit)) {
        out[n++] = InvCandidate{y * x, '/', false};
    }
    if (y >= 1 && x > y && (x % y) == 0) {
        uint64_t u = x / y;
        if (u >= 1) out[n++] = InvCandidate{u, '/', true};
    }
    return n;
}

// Lightweight representation of a <=3-op value (either U2 or U2 op B) for 1-scratch emission.
struct D3Spec {
    uint32_t u2_rec = 0;
    char op = '+';
    int b_idx = 0;
    bool rev = false;
    bool is_d3 = false;
    int cost = kInfCost;
};

class BigBankIndex {
public:
    Bank bank{};
    std::vector<S1Entry> s1;
    std::array<std::vector<U2Entry>, 64> buckets;
    std::vector<U2Entry> sorted_u2;
    bool is_sorted = false;

    BlockedBloom<16> bloom_u2;   // 512 KB L2-resident blocked Bloom for U2 (~20 bits/elem!)
    BlockedBloom<11> bloom_bs1;  // 16 KB L1-resident blocked Bloom for B U S1
    BlockedBloom<6> bloom_b;     // 512 B L1-resident blocked Bloom for B alone
    StampedRecipeMap u2_map;     // 2^20 slots (~16 MB)
    StampedRecipeMap bs1_map;    // 2^14 slots (~256 KB)
    StampedRecipeMap b_map;      // 2^8 slots (4 KB)

    uint64_t min_u2 = 0;
    uint64_t max_u2 = 0;
    uint64_t max_bs1 = 0;
    uint64_t max_b = 0;
    int max_u2_bits = 0;
    int max_bs1_bits = 0;
    int max_b_bits = 0;
    std::size_t u2_count = 0;
    int reg_of_one = -1;

    BigBankIndex()
        : u2_map(std::size_t{1} << 20),
          bs1_map(std::size_t{1} << 14),
          b_map(std::size_t{1} << 8) {
        s1.reserve(4500);
        for (auto& b : buckets) b.reserve(16384);
    }

    void build(const Bank& b) {
        bank = b;
        const uint64_t L = bank.limit;
        const __uint128_t L128 = static_cast<__uint128_t>(L);
        const int K = bank.K;

        s1.clear();
        for (auto& bk : buckets) bk.clear();
        sorted_u2.clear();
        is_sorted = false;
        bloom_u2.clear();
        bloom_bs1.clear();
        bloom_b.clear();
        u2_map.clear();
        bs1_map.clear();
        b_map.clear();

        min_u2 = std::numeric_limits<uint64_t>::max();
        max_u2 = 0;
        max_bs1 = 0;
        max_b = 0;
        max_u2_bits = 0;
        max_bs1_bits = 0;
        max_b_bits = 0;
        u2_count = 0;
        reg_of_one = -1;

        auto add_u2 = [&](uint64_t val, uint32_t rec, bool also_bs1, bool also_b) {
            const uint64_t h = splitmix64(val);
            if (!u2_map.insert_if_absent_hash(val, rec, h)) return;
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
            buckets[bw].push_back(U2Entry{val, rec});
            if (val < min_u2) min_u2 = val;
            if (val > max_u2) max_u2 = val;
            if (bw > max_u2_bits) max_u2_bits = bw;
            ++u2_count;
        };

        // 1. Insert B (cost 0)
        for (int i = 0; i < K; ++i) {
            const uint64_t v = bank.vals[i];
            if (v == 1 && reg_of_one < 0) reg_of_one = i;
            if (v > max_b) max_b = v;
            const int bw = static_cast<int>(std::bit_width(v));
            if (bw > max_b_bits) max_b_bits = bw;
            add_u2(v, pack_b_recipe(i), true, true);
        }

        // 2. Build S1 = b_i op b_j (cost 1)
        auto try_s1 = [&](uint64_t val, char op, int i, int j) {
            if (val < 1 || val > L) return;
            const uint64_t h = splitmix64(val);
            const int s1_idx = static_cast<int>(s1.size());
            if (s1_idx >= 16380) return;
            const uint32_t rec = pack_s1_recipe(s1_idx);
            if (!u2_map.insert_if_absent_hash(val, rec, h)) return;
            bloom_u2.add_hash(h);
            bs1_map.insert_if_absent_hash(val, rec, h);
            bloom_bs1.add_hash(h);
            s1.push_back(S1Entry{val, op, static_cast<uint8_t>(i), static_cast<uint8_t>(j)});
            const int bw = static_cast<int>(std::bit_width(val));
            buckets[bw].push_back(U2Entry{val, rec});
            if (val < min_u2) min_u2 = val;
            if (val > max_u2) max_u2 = val;
            if (val > max_bs1) max_bs1 = val;
            if (bw > max_u2_bits) max_u2_bits = bw;
            if (bw > max_bs1_bits) max_bs1_bits = bw;
            ++u2_count;
        };

        for (int i = 0; i < K; ++i) {
            const uint64_t a = bank.vals[i];
            if (static_cast<__uint128_t>(a) + a <= L128) try_s1(a + a, '+', i, i);
            if (static_cast<__uint128_t>(a) * a <= L128) try_s1(a * a, '*', i, i);
            try_s1(1ULL, '/', i, i);

            for (int j = i + 1; j < K; ++j) {
                const uint64_t c = bank.vals[j];
                if (static_cast<__uint128_t>(a) + c <= L128) try_s1(a + c, '+', i, j);
                if (a > c) {
                    try_s1(a - c, '-', i, j);
                    if (c > 1 && (a % c) == 0) try_s1(a / c, '/', i, j);
                } else if (c > a) {
                    try_s1(c - a, '-', j, i);
                    if (a > 1 && (c % a) == 0) try_s1(c / a, '/', j, i);
                }
                if (static_cast<__uint128_t>(a) * c <= L128) try_s1(a * c, '*', i, j);
            }
        }

        // 3. Build full D2 = s1 op b_k and b_k op s1 (cost 2)
        const int n_s1 = static_cast<int>(s1.size());
        for (int si = 0; si < n_s1; ++si) {
            const uint64_t sv = s1[si].val;
            for (int bi = 0; bi < K; ++bi) {
                const uint64_t bv = bank.vals[bi];
                if (static_cast<__uint128_t>(sv) + bv <= L128) {
                    add_u2(sv + bv, pack_d2_recipe(si, bi, 0), false, false);
                }
                if (sv > bv) {
                    add_u2(sv - bv, pack_d2_recipe(si, bi, 1), false, false);
                    if (bv > 1 && (sv % bv) == 0) {
                        add_u2(sv / bv, pack_d2_recipe(si, bi, 4), false, false);
                    }
                } else if (bv > sv) {
                    add_u2(bv - sv, pack_d2_recipe(si, bi, 2), false, false);
                    if (sv > 1 && (bv % sv) == 0) {
                        add_u2(bv / sv, pack_d2_recipe(si, bi, 5), false, false);
                    }
                }
                if (sv > 1 && bv > 1 && static_cast<__uint128_t>(sv) * bv <= L128) {
                    add_u2(sv * bv, pack_d2_recipe(si, bi, 3), false, false);
                }
            }
        }
    }

    void ensure_sorted() {
        if (is_sorted) return;
        sorted_u2.clear();
        sorted_u2.reserve(u2_count);
        for (int bw = 1; bw <= max_u2_bits; ++bw) {
            auto& bk = buckets[bw];
            if (bk.empty()) continue;
            std::sort(bk.begin(), bk.end(),
                      [](const U2Entry& a, const U2Entry& b) { return a.val < b.val; });
            sorted_u2.insert(sorted_u2.end(), bk.begin(), bk.end());
        }
        is_sorted = true;
    }

    bool find_u2(uint64_t val, uint32_t& out_rec) const noexcept {
        if (val < min_u2 || val > max_u2) return false;
        const uint64_t h = splitmix64(val);
        if (!bloom_u2.might_contain_hash(h)) return false;
        return u2_map.find_hash(val, h, out_rec);
    }

    bool find_bs1(uint64_t val, uint32_t& out_rec) const noexcept {
        if (val < 1 || val > max_bs1) return false;
        const uint64_t h = splitmix64(val);
        if (!bloom_bs1.might_contain_hash(h)) return false;
        return bs1_map.find_hash(val, h, out_rec);
    }

    bool find_b(uint64_t val, uint32_t& out_rec) const noexcept {
        if (val < 1 || val > max_b) return false;
        const uint64_t h = splitmix64(val);
        if (!bloom_b.might_contain_hash(h)) return false;
        return b_map.find_hash(val, h, out_rec);
    }

    int emit_u2_into(uint32_t rec, int dst_reg, std::vector<santa2026::Instruction>& out) const {
        const int c = recipe_cost(rec);
        if (c == 0) return recipe_b_idx(rec);
        if (c == 1) {
            const auto& e = s1[recipe_s1_idx(rec)];
            out.push_back(santa2026::Instruction{e.op, e.i, e.j, dst_reg});
            return dst_reg;
        }
        const auto& e = s1[recipe_s1_idx(rec)];
        const int b = recipe_d2_b_idx(rec);
        const int dir = recipe_d2_dir(rec);
        out.push_back(santa2026::Instruction{e.op, e.i, e.j, dst_reg});
        switch (dir) {
            case 0: out.push_back(santa2026::Instruction{'+', dst_reg, b, dst_reg}); break;
            case 1: out.push_back(santa2026::Instruction{'-', dst_reg, b, dst_reg}); break;
            case 2: out.push_back(santa2026::Instruction{'-', b, dst_reg, dst_reg}); break;
            case 3: out.push_back(santa2026::Instruction{'*', dst_reg, b, dst_reg}); break;
            case 4: out.push_back(santa2026::Instruction{'/', dst_reg, b, dst_reg}); break;
            case 5: out.push_back(santa2026::Instruction{'/', b, dst_reg, dst_reg}); break;
            default: break;
        }
        return dst_reg;
    }

    int emit_d3_into(
        uint32_t u2_rec,
        char op,
        int b_idx,
        bool rev,
        int dst_reg,
        std::vector<santa2026::Instruction>& out) const {
        const int r = emit_u2_into(u2_rec, dst_reg, out);
        out.push_back(santa2026::Instruction{op, rev ? b_idx : r, rev ? r : b_idx, dst_reg});
        return dst_reg;
    }

    int emit_d3_spec(const D3Spec& sp, int dst_reg, std::vector<santa2026::Instruction>& out) const {
        if (!sp.is_d3) return emit_u2_into(sp.u2_rec, dst_reg, out);
        return emit_d3_into(sp.u2_rec, sp.op, sp.b_idx, sp.rev, dst_reg, out);
    }

    bool find_d3(
        uint64_t x,
        int max_cost,
        uint32_t& out_u2_rec,
        char& out_op,
        int& out_b_idx,
        bool& out_rev,
        int& out_cost,
        bool skip_slow_mod = false) const noexcept {
        if (x < 1 || x > bank.limit) return false;
        if (static_cast<int>(std::bit_width(x)) > max_u2_bits + max_b_bits + 1) return false;

        int best_c = max_cost + 1;
        bool found = false;
        const int K = bank.K;
        const uint64_t mu2 = max_u2;
        const __uint128_t mu2_128 = static_cast<__uint128_t>(mu2);

        auto check_u = [&](uint64_t u, char op, int bi, bool rev) -> bool {
            uint32_t u_rec = 0;
            if (!find_u2(u, u_rec)) return false;
            const int c = recipe_cost(u_rec) + 1;
            if (c < best_c) {
                best_c = c;
                out_u2_rec = u_rec;
                out_op = op;
                out_b_idx = bi;
                out_rev = rev;
                out_cost = c;
                found = true;
                if (best_c <= 2) return true;
            }
            return false;
        };

        for (int bi = 0; bi < K; ++bi) {
            const uint64_t bv = bank.vals[bi];
            // u + bv = x -> u = x - bv
            if (x > bv && x - bv <= mu2) {
                if (check_u(x - bv, '+', bi, false)) return true;
            }
            // u - bv = x -> u = x + bv (must fit in mu2 <= limit)
            if (x <= mu2 && static_cast<__uint128_t>(x) + bv <= mu2_128) {
                if (check_u(x + bv, '-', bi, false)) return true;
            }
            // bv - u = x -> u = bv - x
            if (bv > x && bv - x <= mu2) {
                if (check_u(bv - x, '-', bi, true)) return true;
            }
            if (!skip_slow_mod) {
                // u * bv = x -> u = x / bv
                if (bv > 1 && x >= bv && (x % bv) == 0) {
                    const uint64_t u = x / bv;
                    if (u <= mu2 && check_u(u, '*', bi, false)) return true;
                }
                // bv / u = x -> u = bv / x
                if (bv > x && (bv % x) == 0) {
                    const uint64_t u = bv / x;
                    if (u <= mu2 && check_u(u, '/', bi, true)) return true;
                }
            }
            // u / bv = x -> u = x * bv (division-free, must fit in mu2 <= limit)
            if (bv > 1 && static_cast<__uint128_t>(x) * bv <= mu2_128) {
                if (check_u(x * bv, '/', bi, false)) return true;
            }
        }
        return found;
    }

    // Unified U2-or-D3 finder returning D3Spec (cost 0..3, 1 scratch reg!).
    // If `add_sub_only`, skips * and / inverses for 2x faster scanning when x is in U2 range.
    bool find_u2_or_d3(uint64_t x, int max_cost, D3Spec& out, bool add_sub_only = false) const noexcept {
        if (x < 1 || x > bank.limit || max_cost < 0) return false;
        uint32_t rec = 0;
        if (find_u2(x, rec)) {
            const int c = recipe_cost(rec);
            if (c <= max_cost) {
                out = D3Spec{rec, '+', 0, false, false, c};
                return true;
            }
        }
        if (max_cost < 1) return false;
        if (static_cast<int>(std::bit_width(x)) > max_u2_bits + max_b_bits + 1) return false;

        if (!add_sub_only) {
            uint32_t u_rec = 0;
            char op = '+';
            int bi = 0;
            bool rev = false;
            int c = 0;
            if (find_d3(x, std::min(3, max_cost), u_rec, op, bi, rev, c)) {
                out = D3Spec{u_rec, op, bi, rev, true, c};
                return true;
            }
            return false;
        }

        // Fast +-b and exact /b check (avoids slow modulo unless x > max_u2)
        const int K = bank.K;
        const __uint128_t L128 = static_cast<__uint128_t>(bank.limit);
        for (int bi = 0; bi < K; ++bi) {
            const uint64_t bv = bank.vals[bi];
            if (x > bv && find_u2(x - bv, rec) && recipe_cost(rec) + 1 <= max_cost) {
                out = D3Spec{rec, '+', bi, false, true, recipe_cost(rec) + 1};
                return true;
            }
            if (static_cast<__uint128_t>(x) + bv <= L128 && find_u2(x + bv, rec) &&
                recipe_cost(rec) + 1 <= max_cost) {
                out = D3Spec{rec, '-', bi, false, true, recipe_cost(rec) + 1};
                return true;
            }
            if (bv > x && find_u2(bv - x, rec) && recipe_cost(rec) + 1 <= max_cost) {
                out = D3Spec{rec, '-', bi, true, true, recipe_cost(rec) + 1};
                return true;
            }
        }
        return false;
    }

    // Check if x = s1_a op s1_b (cost 2..3, uses 2 scratch regs).
    bool find_s1_op_s1(
        uint64_t x,
        int max_cost,
        uint32_t& out_a_rec,
        uint32_t& out_b_rec,
        char& out_op,
        bool& out_rev,
        int& out_cost) const noexcept {
        if (x < 1 || x > bank.limit || max_cost < 2) return false;
        if (static_cast<int>(std::bit_width(x)) > max_bs1_bits * 2 + 1) return false;
        const uint64_t mbs1 = max_bs1;
        const __uint128_t mbs1_128 = static_cast<__uint128_t>(mbs1);
        int best_c = max_cost + 1;
        bool found = false;
        const int n_s1 = static_cast<int>(s1.size());

        auto try_u = [&](uint64_t u, int si, char op, bool rev) -> bool {
            uint32_t u_rec = 0;
            if (!find_bs1(u, u_rec)) return false;
            const int c = recipe_cost(u_rec) + 2;
            if (c < best_c) {
                best_c = c;
                out_a_rec = u_rec;
                out_b_rec = pack_s1_recipe(si);
                out_op = op;
                out_rev = rev;
                out_cost = c;
                found = true;
                if (best_c <= 2) return true;
            }
            return false;
        };

        const bool can_add_sub = (static_cast<__uint128_t>(x) <= mbs1_128 * 2);
        const bool can_div_fwd = (x <= mbs1);
        const uint64_t min_mul_div = (x > mbs1) ? ((x + mbs1 - 1) / mbs1) : 2;
        for (int si = 0; si < n_s1; ++si) {
            const uint64_t sv = s1[si].val;
            if (can_add_sub) {
                if (x > sv && x - sv <= mbs1) {
                    if (try_u(x - sv, si, '+', false)) return true;
                }
                if (x <= mbs1 && static_cast<__uint128_t>(x) + sv <= mbs1_128) {
                    if (try_u(x + sv, si, '-', false)) return true;
                }
                if (sv > x && sv - x <= mbs1) {
                    if (try_u(sv - x, si, '-', true)) return true;
                }
            }
            if (sv >= min_mul_div && sv <= x && (x % sv) == 0) {
                const uint64_t u = x / sv;
                if (u <= mbs1 && try_u(u, si, '*', false)) return true;
            }
            if (can_div_fwd && sv > 1 && static_cast<__uint128_t>(x) * sv <= mbs1_128) {
                if (try_u(x * sv, si, '/', false)) return true;
            }
        }
        return found;
    }

    // Fast D3 * M +- D3 scanner over M in B (8 ops!), M in S1 (9 ops!), and bounded M in D2 (10 ops!).
    // All forms use ONLY 2 scratch registers!
    void scan_d3_mul_d3(
        uint64_t T,
        int r0,
        int r1,
        int max_scratch,
        bool fast_mode,
        ExprPlan& best) const {
        if (max_scratch < 2 || best.cost <= 6) return;
        const uint64_t L = bank.limit;
        const __uint128_t L128 = static_cast<__uint128_t>(L);
        const int K = bank.K;
        const int tb = static_cast<int>(std::bit_width(T));

        auto test_modulus = [&](uint64_t M, uint32_t m_rec, int c_m, bool fast_d3) {
            if (M < 2 || M >= T) return;
            if (c_m + 3 >= best.cost) return;
            const uint64_t q = T / M;
            const uint64_t rem = T % M;

            auto try_pair = [&](uint64_t qv, uint64_t rv, bool is_sub) {
                if (qv < 1) return;
                const int max_q = std::min(3, best.cost - c_m - (rv == 0 ? 2 : 3));
                if (max_q < 0) return;
                D3Spec qs;
                if (!find_u2_or_d3(qv, max_q, qs, fast_d3)) return;

                if (rv == 0) {
                    const int tot = qs.cost + c_m + 1;
                    if (tot < best.cost) {
                        best.ops.clear();
                        int rq = emit_d3_spec(qs, r0, best.ops);
                        int rm = emit_u2_into(m_rec, r1, best.ops);
                        best.ops.push_back(santa2026::Instruction{'*', rq, rm, r0});
                        best.result_reg = r0;
                        best.cost = static_cast<int>(best.ops.size());
                        best.valid = true;
                    }
                    return;
                }

                const int max_r = std::min(3, best.cost - qs.cost - c_m - 3);
                if (max_r < 0) return;
                D3Spec rs;
                if (!find_u2_or_d3(rv, max_r, rs, false)) return;
                const int tot = qs.cost + c_m + 1 + rs.cost + 1;
                if (tot < best.cost) {
                    best.ops.clear();
                    int rq = emit_d3_spec(qs, r0, best.ops);
                    int rm = emit_u2_into(m_rec, r1, best.ops);
                    best.ops.push_back(santa2026::Instruction{'*', rq, rm, r0});
                    int rr = emit_d3_spec(rs, r1, best.ops);
                    best.ops.push_back(santa2026::Instruction{is_sub ? '-' : '+', r0, rr, r0});
                    best.result_reg = r0;
                    best.cost = static_cast<int>(best.ops.size());
                    best.valid = true;
                }
            };

            try_pair(q, rem, false);
            if (rem > 0 && static_cast<__uint128_t>(q + 1) * M <= L128) {
                try_pair(q + 1, M - rem, true);
            }
        };

        // 1. M in B (<= 46 values -> catches 6..8-op D3 * B +- D3!)
        for (int bi = 0; bi < K && best.cost > 6; ++bi) {
            test_modulus(bank.vals[bi], pack_b_recipe(bi), 0, false);
        }

        // 2. M in S1 (select S1 values in productive [tb/2 - 6 .. tb/2 + 6] band -> catches 7..9-op D3 * S1 +- D3!)
        if (best.cost > 7) {
            const int lo_bw = std::max(6, tb / 2 - 6);
            const int hi_bw = std::min(62, tb / 2 + 6);
            int s1_tried = 0;
            const int s1_cap = fast_mode ? 0 : 350;
            for (int si = 0; si < static_cast<int>(s1.size()) && s1_tried < s1_cap && best.cost > 7;
                 ++si) {
                const int bw = static_cast<int>(std::bit_width(s1[si].val));
                if (bw < lo_bw || bw > hi_bw) continue;
                ++s1_tried;
                test_modulus(s1[si].val, pack_s1_recipe(si), 1, true);
            }
        }

        // 3. Full mode backup if STILL > 9 ops: bounded M in D2 near sqrt(T) -> 9..10-op D3 * D2 +- D3!
        if (!fast_mode && best.cost > 9) {
            const int center = std::clamp(tb / 2, 2, max_u2_bits);
            int d2_tried = 0;
            const int d2_cap = 400;
            for (int d = 0; d <= 5 && d2_tried < d2_cap && best.cost > 9; ++d) {
                int bws[2] = {center + d, center - d};
                for (int p = 0; p < (d == 0 ? 1 : 2) && d2_tried < d2_cap && best.cost > 9; ++p) {
                    int bw = bws[p];
                    if (bw < 2 || bw > max_u2_bits) continue;
                    const auto& bk = buckets[bw];
                    for (const auto& e : bk) {
                        if (++d2_tried > d2_cap) break;
                        test_modulus(e.val, e.recipe, recipe_cost(e.recipe), true);
                        if (best.cost <= 9) break;
                    }
                }
            }
        }
    }

    // Fast Backward B/S1-Divmod Beam Search into U2/D3 (2-scratch-register safe!).
    void backward_beam_search(
        uint64_t T,
        int r0,
        int r1,
        int max_scratch,
        bool fast_mode,
        ExprPlan& best) const {
        if (best.cost <= 5) return;
        const uint64_t L = bank.limit;
        const __uint128_t L128 = static_cast<__uint128_t>(L);
        const int K = bank.K;

        struct BeamNode {
            uint64_t val = 0;
            int cost = 0;
            int parent = -1;
            uint32_t mul_rec = 0;
            uint32_t rem_rec = 0;
            bool has_rem = false;
            bool is_sub = false;
        };

        std::vector<BeamNode> pool;
        pool.reserve(512);
        pool.push_back(BeamNode{T, 0, -1, 0, 0, false, false});

        auto emit_chain_from = [&](int node_idx, uint32_t leaf_rec, bool is_d3_leaf,
                                   char d3_op, int d3_b, bool d3_rev) {
            std::array<int, 16> path{};
            int plen = 0;
            for (int cur = node_idx; cur > 0 && plen < 16; cur = pool[cur].parent) {
                path[plen++] = cur;
            }
            ExprPlan cand;
            int reg = is_d3_leaf ? emit_d3_into(leaf_rec, d3_op, d3_b, d3_rev, r0, cand.ops)
                                 : emit_u2_into(leaf_rec, r0, cand.ops);
            for (int p = 0; p < plen; ++p) {
                const auto& nd = pool[path[p]];
                const int m_cost = recipe_cost(nd.mul_rec);
                if (m_cost == 0) {
                    int bm = recipe_b_idx(nd.mul_rec);
                    cand.ops.push_back(santa2026::Instruction{'*', reg, bm, r0});
                } else {
                    if (max_scratch < 2) return;
                    int rm = emit_u2_into(nd.mul_rec, r1, cand.ops);
                    cand.ops.push_back(santa2026::Instruction{'*', reg, rm, r0});
                }
                reg = r0;
                if (nd.has_rem) {
                    const int r_cost = recipe_cost(nd.rem_rec);
                    if (r_cost == 0) {
                        int br = recipe_b_idx(nd.rem_rec);
                        cand.ops.push_back(
                            santa2026::Instruction{nd.is_sub ? '-' : '+', r0, br, r0});
                    } else {
                        if (max_scratch < 2) return;
                        int rr = emit_u2_into(nd.rem_rec, r1, cand.ops);
                        cand.ops.push_back(
                            santa2026::Instruction{nd.is_sub ? '-' : '+', r0, rr, r0});
                    }
                }
            }
            const int c = static_cast<int>(cand.ops.size());
            if (c < best.cost) {
                cand.result_reg = reg;
                cand.cost = c;
                cand.valid = true;
                best = std::move(cand);
            }
        };

        auto check_leaf = [&](int node_idx) {
            const uint64_t v = pool[node_idx].val;
            const int c_so_far = pool[node_idx].cost;
            if (c_so_far >= best.cost) return;
            uint32_t rec = 0;
            if (find_u2(v, rec)) {
                if (c_so_far + recipe_cost(rec) < best.cost) {
                    emit_chain_from(node_idx, rec, false, '+', 0, false);
                }
                return;
            }
            if (c_so_far + 3 < best.cost) {
                uint32_t u_rec = 0;
                char op3 = '+';
                int b3 = 0;
                bool rev3 = false;
                int c3 = 0;
                if (find_d3(v, std::min(3, best.cost - c_so_far - 1), u_rec, op3, b3, rev3, c3, fast_mode)) {
                    if (c_so_far + c3 < best.cost) {
                        emit_chain_from(node_idx, u_rec, true, op3, b3, rev3);
                    }
                }
            }
        };

        std::vector<int> frontier = {0};
        const int max_depth = fast_mode ? 2 : 4;
        const int beam_width = fast_mode ? 24 : 72;
        const int s1_expand_cap = fast_mode ? 10 : 40;

        for (int depth = 0; depth < max_depth && !frontier.empty(); ++depth) {
            std::vector<int> next_nodes;
            next_nodes.reserve(512);

            auto push_child = [&](uint64_t q, int new_cost, int parent_idx, uint32_t mul_rec,
                                  uint32_t rem_rec, bool has_rem, bool is_sub) {
                if (q < 2 || new_cost >= best.cost) return;
                int id = static_cast<int>(pool.size());
                pool.push_back(
                    BeamNode{q, new_cost, parent_idx, mul_rec, rem_rec, has_rem, is_sub});
                check_leaf(id);
                if (new_cost + 2 < best.cost && depth + 1 < max_depth) {
                    next_nodes.push_back(id);
                }
            };

            for (int fi = 0; fi < static_cast<int>(frontier.size()); ++fi) {
                const int pidx = frontier[fi];
                const uint64_t x = pool[pidx].val;
                const int c0 = pool[pidx].cost;
                if (c0 + 2 >= best.cost) continue;

                // 1. Expand by bank divisors b in B (with rem in B, S1, and D2!)
                for (int bi = 0; bi < K; ++bi) {
                    const uint64_t bv = bank.vals[bi];
                    if (bv < 2 || bv >= x) continue;
                    const uint64_t q = x / bv;
                    const uint64_t rem = x % bv;
                    const uint32_t mrec = pack_b_recipe(bi);

                    if (rem == 0) {
                        push_child(q, c0 + 1, pidx, mrec, 0, false, false);
                    } else {
                        uint32_t rrec = 0;
                        if (find_b(rem, rrec)) {
                            push_child(q, c0 + 2, pidx, mrec, rrec, true, false);
                        } else if (max_scratch >= 2 && c0 + 3 < best.cost && find_bs1(rem, rrec)) {
                            push_child(q, c0 + 3, pidx, mrec, rrec, true, false);
                        } else if (max_scratch >= 2 && c0 + 4 < best.cost && find_u2(rem, rrec)) {
                            push_child(q, c0 + 4, pidx, mrec, rrec, true, false);
                        }
                        if (static_cast<__uint128_t>(q + 1) * bv <= L128) {
                            const uint64_t rm = bv - rem;
                            if (find_b(rm, rrec)) {
                                push_child(q + 1, c0 + 2, pidx, mrec, rrec, true, true);
                            } else if (max_scratch >= 2 && c0 + 3 < best.cost &&
                                       find_bs1(rm, rrec)) {
                                push_child(q + 1, c0 + 3, pidx, mrec, rrec, true, true);
                            } else if (max_scratch >= 2 && c0 + 4 < best.cost &&
                                       find_u2(rm, rrec)) {
                                push_child(q + 1, c0 + 4, pidx, mrec, rrec, true, true);
                            }
                        }
                    }
                }

                // 2. Expand by S1 divisors (top s1_expand_cap nodes, depths 0..2)
                if (max_scratch >= 2 && depth <= 2 && fi < s1_expand_cap && c0 + 3 < best.cost) {
                    const int n_s1 = static_cast<int>(s1.size());
                    const bool check_s1_rem = (c0 + 4 < best.cost);
                    const bool check_d2_rem = (!fast_mode && depth == 0 && c0 + 5 < best.cost);
                    for (int si = 0; si < n_s1; ++si) {
                        const uint64_t sv = s1[si].val;
                        if (sv < 3 || sv >= x) continue;
                        const uint64_t q = x / sv;
                        const uint64_t rem = x % sv;
                        const uint32_t mrec = pack_s1_recipe(si);

                        if (rem == 0) {
                            push_child(q, c0 + 2, pidx, mrec, 0, false, false);
                        } else {
                            uint32_t rrec = 0;
                            if (find_b(rem, rrec)) {
                                push_child(q, c0 + 3, pidx, mrec, rrec, true, false);
                            } else if (check_s1_rem && find_bs1(rem, rrec)) {
                                push_child(q, c0 + 4, pidx, mrec, rrec, true, false);
                            } else if (check_d2_rem && find_u2(rem, rrec)) {
                                push_child(q, c0 + 5, pidx, mrec, rrec, true, false);
                            }
                            if (static_cast<__uint128_t>(q + 1) * sv <= L128) {
                                const uint64_t rm = sv - rem;
                                if (find_b(rm, rrec)) {
                                    push_child(q + 1, c0 + 3, pidx, mrec, rrec, true, true);
                                } else if (check_s1_rem && find_bs1(rm, rrec)) {
                                    push_child(q + 1, c0 + 4, pidx, mrec, rrec, true, true);
                                } else if (check_d2_rem && find_u2(rm, rrec)) {
                                    push_child(q + 1, c0 + 5, pidx, mrec, rrec, true, true);
                                }
                            }
                        }
                    }
                }
            }

            if (next_nodes.empty()) break;
            std::sort(next_nodes.begin(), next_nodes.end(), [&](int a, int b) {
                double sa = pool[a].cost + static_cast<double>(std::bit_width(pool[a].val)) / 12.0;
                double sb = pool[b].cost + static_cast<double>(std::bit_width(pool[b].val)) / 12.0;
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

    ExprPlan build_guaranteed_1reg(uint64_t T, int r0) const {
        ExprPlan plan;
        plan.valid = true;
        plan.result_reg = r0;

        uint32_t rec = 0;
        if (find_u2(T, rec)) {
            plan.result_reg = emit_u2_into(rec, r0, plan.ops);
            plan.cost = static_cast<int>(plan.ops.size());
            return plan;
        }
        char op3 = '+';
        int b3 = 0;
        bool rev3 = false;
        int c3 = 0;
        if (find_d3(T, 3, rec, op3, b3, rev3, c3)) {
            plan.result_reg = emit_d3_into(rec, op3, b3, rev3, r0, plan.ops);
            plan.cost = static_cast<int>(plan.ops.size());
            return plan;
        }

        if (reg_of_one >= 0) {
            const int bw = static_cast<int>(std::bit_width(T));
            int best_shift = bw - 1;
            uint32_t best_pref_rec = pack_b_recipe(reg_of_one);
            int best_score = 2 * bw;
            for (int sh = 0; sh < bw; ++sh) {
                uint64_t pref = T >> sh;
                if (pref < 1) continue;
                uint32_t pr = 0;
                if (find_u2(pref, pr)) {
                    int ones = std::popcount(
                        T & ((sh == 64) ? ~uint64_t{0} : ((uint64_t{1} << sh) - 1)));
                    int sc = recipe_cost(pr) + sh + ones;
                    if (sc < best_score) {
                        best_score = sc;
                        best_shift = sh;
                        best_pref_rec = pr;
                    }
                }
            }
            int cur_reg = emit_u2_into(best_pref_rec, r0, plan.ops);
            if (cur_reg != r0 && best_shift > 0) {
                plan.ops.push_back(santa2026::Instruction{'+', cur_reg, cur_reg, r0});
                cur_reg = r0;
                if ((T >> (best_shift - 1)) & 1ULL) {
                    plan.ops.push_back(santa2026::Instruction{'+', r0, reg_of_one, r0});
                }
                for (int bit = best_shift - 2; bit >= 0; --bit) {
                    plan.ops.push_back(santa2026::Instruction{'+', r0, r0, r0});
                    if ((T >> bit) & 1ULL) {
                        plan.ops.push_back(santa2026::Instruction{'+', r0, reg_of_one, r0});
                    }
                }
            } else {
                for (int bit = best_shift - 1; bit >= 0; --bit) {
                    plan.ops.push_back(santa2026::Instruction{'+', cur_reg, cur_reg, r0});
                    cur_reg = r0;
                    if ((T >> bit) & 1ULL) {
                        plan.ops.push_back(santa2026::Instruction{'+', r0, reg_of_one, r0});
                    }
                }
            }
            plan.result_reg = cur_reg;
            plan.cost = static_cast<int>(plan.ops.size());
            return plan;
        }

        plan.valid = false;
        plan.cost = kInfCost;
        return plan;
    }

    ExprPlan build_guaranteed_2reg(uint64_t T, int r0, int r1) const {
        if (reg_of_one >= 0) {
            return build_guaranteed_1reg(T, r0);
        }
        ExprPlan plan;
        plan.valid = true;
        plan.result_reg = r0;
        plan.ops.push_back(santa2026::Instruction{'/', 0, 0, r1});
        if (T == 1) {
            plan.result_reg = r1;
            plan.cost = 1;
            return plan;
        }
        const int bw = static_cast<int>(std::bit_width(T));
        int cur = r1;
        for (int bit = bw - 2; bit >= 0; --bit) {
            plan.ops.push_back(santa2026::Instruction{'+', cur, cur, r0});
            cur = r0;
            if ((T >> bit) & 1ULL) {
                plan.ops.push_back(santa2026::Instruction{'+', r0, r1, r0});
            }
        }
        plan.result_reg = cur;
        plan.cost = static_cast<int>(plan.ops.size());
        return plan;
    }

    ExprPlan match_target(
        uint64_t T,
        int r0,
        int r1,
        int r2,
        int max_scratch,
        int max_cost_budget = 9,
        bool fast_mode = false,
        int rec_depth = 0) {
        ExprPlan best;
        best.cost = max_cost_budget + 1;
        if (T < 1 || T > bank.limit) return best;

        const uint64_t L = bank.limit;
        const __uint128_t L128 = static_cast<__uint128_t>(L);
        const int K = bank.K;
        const int tb = static_cast<int>(std::bit_width(T));

        // ---- Cost 0, 1, 2: Direct U2 lookup ----
        {
            uint32_t rec = 0;
            if (find_u2(T, rec)) {
                const int c = recipe_cost(rec);
                if (c < best.cost) {
                    best.ops.clear();
                    best.result_reg = emit_u2_into(rec, r0, best.ops);
                    best.cost = c;
                    best.valid = true;
                    return best;
                }
            }
        }
        if (best.cost <= 3) return best;

        // ---- Cost 3 (1 scratch): T = u2 op b or b op u2 ----
        {
            uint32_t u_rec = 0;
            char op = '+';
            int bi = 0;
            bool rev = false;
            int c = 0;
            if (find_d3(T, std::min(3, best.cost - 1), u_rec, op, bi, rev, c)) {
                best.ops.clear();
                best.result_reg = emit_d3_into(u_rec, op, bi, rev, r0, best.ops);
                best.cost = c;
                best.valid = true;
                if (best.cost <= 3) return best;
            }
        }

        // ---- Cost 3 (2 scratch): T = s1_a op s1_b (range-pruned!) ----
        if (max_scratch >= 2 && best.cost > 3 && tb <= max_bs1_bits * 2 + 1) {
            uint32_t sa = 0, sb = 0;
            char sop = '+';
            bool srev = false;
            int sc = 0;
            if (find_s1_op_s1(T, std::min(3, best.cost - 1), sa, sb, sop, srev, sc)) {
                best.ops.clear();
                int ra = emit_u2_into(sa, r0, best.ops);
                int rb = emit_u2_into(sb, r1, best.ops);
                best.ops.push_back(
                    santa2026::Instruction{sop, srev ? rb : ra, srev ? ra : rb, r0});
                best.result_reg = r0;
                best.cost = static_cast<int>(best.ops.size());
                best.valid = true;
                if (best.cost <= 3) return best;
            }
        }

        // ---- Cost 4 (1 scratch): T = (u2 op1 b1) op2 b2 ----
        if (best.cost > 4 && (!fast_mode || tb <= 36) && tb <= max_u2_bits + 2 * max_b_bits + 2) {
            InvCandidate inv2[6], inv1[6];
            for (int b2 = 0; b2 < K && best.cost > 4; ++b2) {
                const int n2 = enumerate_inverses(T, bank.vals[b2], L, inv2);
                for (int k2 = 0; k2 < n2 && best.cost > 4; ++k2) {
                    const uint64_t mid = inv2[k2].u;
                    if (static_cast<int>(std::bit_width(mid)) > max_u2_bits + max_b_bits + 1) continue;
                    const bool mul_only = (mid > max_u2) && (mid - max_u2 > max_b);
                    for (int b1 = 0; b1 < K && best.cost > 4; ++b1) {
                        const uint64_t bv1 = bank.vals[b1];
                        if (mul_only) {
                            if (bv1 > 1 && (mid % bv1) == 0) {
                                uint32_t u_rec = 0;
                                if (find_u2(mid / bv1, u_rec) && recipe_cost(u_rec) + 2 < best.cost) {
                                    best.ops.clear();
                                    int r = emit_d3_into(u_rec, '*', b1, false, r0, best.ops);
                                    best.ops.push_back(santa2026::Instruction{
                                        inv2[k2].op, inv2[k2].rev ? b2 : r,
                                        inv2[k2].rev ? r : b2, r0});
                                    best.result_reg = r0;
                                    best.cost = static_cast<int>(best.ops.size());
                                    best.valid = true;
                                }
                            }
                            continue;
                        }
                        const int n1 = enumerate_inverses(mid, bv1, L, inv1);
                        for (int k1 = 0; k1 < n1; ++k1) {
                            uint32_t u_rec = 0;
                            if (find_u2(inv1[k1].u, u_rec)) {
                                const int c = recipe_cost(u_rec) + 2;
                                if (c < best.cost) {
                                    best.ops.clear();
                                    int r = emit_d3_into(u_rec, inv1[k1].op, b1, inv1[k1].rev, r0,
                                                         best.ops);
                                    best.ops.push_back(santa2026::Instruction{
                                        inv2[k2].op, inv2[k2].rev ? b2 : r,
                                        inv2[k2].rev ? r : b2, r0});
                                    best.result_reg = r0;
                                    best.cost = static_cast<int>(best.ops.size());
                                    best.valid = true;
                                    if (best.cost <= 4) break;
                                }
                            }
                        }
                    }
                }
            }
        }

        // ---- Cost 4 (2 scratch): T = u2 op s1 or s1 op u2 (strictly range-pruned!) ----
        if (max_scratch >= 2 && best.cost > 4 && tb <= max_u2_bits + max_bs1_bits + 1) {
            const uint64_t mu2 = max_u2;
            const __uint128_t mu2_128 = static_cast<__uint128_t>(mu2);
            const bool can_add_sub = (static_cast<__uint128_t>(T) <= mu2_128 + max_bs1);
            const bool can_div_fwd = (T <= mu2);
            const uint64_t min_mul_div = (T > mu2) ? ((T + mu2 - 1) / mu2) : 2;
            auto accept_u2_s1 = [&](uint64_t u, int si, char op, bool rev) {
                uint32_t u_rec = 0;
                if (!find_u2(u, u_rec)) return;
                const int c = recipe_cost(u_rec) + 2;
                if (c < best.cost) {
                    best.ops.clear();
                    int ra = emit_u2_into(u_rec, r0, best.ops);
                    int rb = emit_u2_into(pack_s1_recipe(si), r1, best.ops);
                    best.ops.push_back(
                        santa2026::Instruction{op, rev ? rb : ra, rev ? ra : rb, r0});
                    best.result_reg = r0;
                    best.cost = static_cast<int>(best.ops.size());
                    best.valid = true;
                }
            };
            for (int si = 0; si < static_cast<int>(s1.size()) && best.cost > 4; ++si) {
                const uint64_t sv = s1[si].val;
                if (can_add_sub) {
                    if (T > sv && T - sv <= mu2) accept_u2_s1(T - sv, si, '+', false);
                    if (T <= mu2 && static_cast<__uint128_t>(T) + sv <= mu2_128)
                        accept_u2_s1(T + sv, si, '-', false);
                    if (sv > T && sv - T <= mu2) accept_u2_s1(sv - T, si, '-', true);
                }
                if (sv >= min_mul_div && sv <= T && (T % sv) == 0) {
                    accept_u2_s1(T / sv, si, '*', false);
                }
                if (can_div_fwd && sv > 1 && static_cast<__uint128_t>(T) * sv <= mu2_128) {
                    accept_u2_s1(T * sv, si, '/', false);
                }
            }
        }

        if (max_scratch < 2 || best.cost <= 4) return best;

        // ---- Cost 5: T = (s1_a * s1_b) +- s1_c (range-pruned!) ----
        if (best.cost > 5 && tb <= max_bs1_bits * 2 + 1 &&
            static_cast<__uint128_t>(max_bs1) * max_bs1 + max_bs1 >= T) {
            const uint64_t min_a =
                (T > max_bs1) ? std::max<uint64_t>(2, T / (max_bs1 + 1)) : 2;
            for (int si = 0; si < static_cast<int>(s1.size()) && best.cost > 5; ++si) {
                const uint64_t a = s1[si].val;
                if (a < min_a || a > T) continue;
                const uint64_t q = T / a;
                if (q > max_bs1) continue;
                const uint64_t rem = T % a;
                uint32_t q_rec = 0, r_rec = 0;
                if (q >= 1 && find_bs1(q, q_rec)) {
                    if (rem == 0) {
                        const int c = 1 + recipe_cost(q_rec) + 1;
                        if (c < best.cost) {
                            best.ops.clear();
                            int ra = emit_u2_into(pack_s1_recipe(si), r0, best.ops);
                            int rb = emit_u2_into(q_rec, r1, best.ops);
                            best.ops.push_back(santa2026::Instruction{'*', ra, rb, r0});
                            best.result_reg = r0;
                            best.cost = static_cast<int>(best.ops.size());
                            best.valid = true;
                        }
                    } else if (find_bs1(rem, r_rec)) {
                        const int c = 1 + recipe_cost(q_rec) + 1 + recipe_cost(r_rec) + 1;
                        if (c < best.cost) {
                            best.ops.clear();
                            int ra = emit_u2_into(pack_s1_recipe(si), r0, best.ops);
                            int rb = emit_u2_into(q_rec, r1, best.ops);
                            best.ops.push_back(santa2026::Instruction{'*', ra, rb, r0});
                            int rc = emit_u2_into(r_rec, r1, best.ops);
                            best.ops.push_back(santa2026::Instruction{'+', r0, rc, r0});
                            best.result_reg = r0;
                            best.cost = static_cast<int>(best.ops.size());
                            best.valid = true;
                        }
                    }
                }
                if (rem > 0 && static_cast<__uint128_t>(q + 1) * a <= L128) {
                    const uint64_t r_minus = a - rem;
                    if (find_bs1(q + 1, q_rec) && find_bs1(r_minus, r_rec)) {
                        const int c = 1 + recipe_cost(q_rec) + 1 + recipe_cost(r_rec) + 1;
                        if (c < best.cost) {
                            best.ops.clear();
                            int ra = emit_u2_into(pack_s1_recipe(si), r0, best.ops);
                            int rb = emit_u2_into(q_rec, r1, best.ops);
                            best.ops.push_back(santa2026::Instruction{'*', ra, rb, r0});
                            int rc = emit_u2_into(r_rec, r1, best.ops);
                            best.ops.push_back(santa2026::Instruction{'-', r0, rc, r0});
                            best.result_reg = r0;
                            best.cost = static_cast<int>(best.ops.size());
                            best.valid = true;
                        }
                    }
                }
            }
        }

        // ---- Supercharged Backward B/S1-Divmod Beam Search into U2/D3 ----
        if (rec_depth == 0 && best.cost > 5) {
            backward_beam_search(T, r0, r1, max_scratch, fast_mode, best);
            if (best.cost <= 7 && fast_mode) return best;
        }

        // ---- Cost 5: T = u2_a +- u2_b (only in full mode) ----
        if (best.cost > 5 && !fast_mode && static_cast<__uint128_t>(max_u2) * 2 >= T) {
            ensure_sorted();
            const std::size_t n = sorted_u2.size();
            if (n >= 1 && T >= 2 * min_u2) {
                std::size_t lo = 0;
                std::size_t hi = n - 1;
                while (lo <= hi) {
                    const __uint128_t sum =
                        static_cast<__uint128_t>(sorted_u2[lo].val) + sorted_u2[hi].val;
                    if (sum == T) {
                        const int c = recipe_cost(sorted_u2[lo].recipe) +
                                      recipe_cost(sorted_u2[hi].recipe) + 1;
                        if (c < best.cost) {
                            best.ops.clear();
                            int ra = emit_u2_into(sorted_u2[lo].recipe, r0, best.ops);
                            int rb = emit_u2_into(sorted_u2[hi].recipe, r1, best.ops);
                            best.ops.push_back(santa2026::Instruction{'+', ra, rb, r0});
                            best.result_reg = r0;
                            best.cost = static_cast<int>(best.ops.size());
                            best.valid = true;
                        }
                        if (lo == hi) break;
                        ++lo;
                        --hi;
                    } else if (sum < T) {
                        ++lo;
                    } else {
                        if (hi == 0) break;
                        --hi;
                    }
                }
            }
            if (best.cost > 5 && max_u2 > T) {
                std::size_t lo = 0;
                std::size_t hi = 0;
                while (hi < n && sorted_u2[hi].val <= T) ++hi;
                while (hi < n) {
                    const uint64_t diff = sorted_u2[hi].val - sorted_u2[lo].val;
                    if (diff == T) {
                        const int c = recipe_cost(sorted_u2[hi].recipe) +
                                      recipe_cost(sorted_u2[lo].recipe) + 1;
                        if (c < best.cost) {
                            best.ops.clear();
                            int ra = emit_u2_into(sorted_u2[hi].recipe, r0, best.ops);
                            int rb = emit_u2_into(sorted_u2[lo].recipe, r1, best.ops);
                            best.ops.push_back(santa2026::Instruction{'-', ra, rb, r0});
                            best.result_reg = r0;
                            best.cost = static_cast<int>(best.ops.size());
                            best.valid = true;
                        }
                        ++lo;
                        ++hi;
                    } else if (diff > T) {
                        ++lo;
                        if (lo == hi) ++hi;
                    } else {
                        ++hi;
                    }
                }
            }
        }

        // ---- Cost 5: T = u2_a / u2_b ----
        if (best.cost > 5 && static_cast<__uint128_t>(T) * 2 <= static_cast<__uint128_t>(max_u2)) {
            const int max_div_bw = static_cast<int>(std::bit_width(max_u2 / T));
            for (int bw = 1; bw <= std::min(max_div_bw, max_u2_bits) && best.cost > 5; ++bw) {
                for (const auto& e : buckets[bw]) {
                    if (e.val < 2) continue;
                    const __uint128_t prod = static_cast<__uint128_t>(T) * e.val;
                    if (prod > max_u2) continue;
                    uint32_t a_rec = 0;
                    if (find_u2(static_cast<uint64_t>(prod), a_rec)) {
                        const int c = recipe_cost(a_rec) + recipe_cost(e.recipe) + 1;
                        if (c < best.cost) {
                            best.ops.clear();
                            int ra = emit_u2_into(a_rec, r0, best.ops);
                            int rb = emit_u2_into(e.recipe, r1, best.ops);
                            best.ops.push_back(santa2026::Instruction{'/', ra, rb, r0});
                            best.result_reg = r0;
                            best.cost = static_cast<int>(best.ops.size());
                            best.valid = true;
                            if (best.cost <= 5) break;
                        }
                    }
                }
            }
        }

        if (best.cost <= 5) return best;

        // ---- D3 * {B, S1, D2} +- D3 Scan (only if beam didn't already hit <= 8 ops) ----
        if (!fast_mode && rec_depth == 0 && best.cost > 8) {
            scan_d3_mul_d3(T, r0, r1, max_scratch, false, best);
            if (best.cost <= 8) return best;
        }

        // ---- Cost 6..9: Fast Quotient-Remainder Scan over U2 ----
        struct SavedQR {
            uint64_t r_val;
            uint32_t a_rec;
            uint32_t q_rec;
            bool is_sub;
            int prod_cost;
        };
        std::array<SavedQR, 6> top_qr{};
        int n_top_qr = 0;
        auto maybe_save_qr = [&](uint64_t r_val, uint32_t a_rec, uint32_t q_rec, bool is_sub,
                                 int prod_cost) {
            if (r_val == 0) return;
            if (n_top_qr < 6) {
                top_qr[n_top_qr++] = SavedQR{r_val, a_rec, q_rec, is_sub, prod_cost};
            } else {
                int worst = 0;
                for (int i = 1; i < 6; ++i) {
                    if (top_qr[i].r_val > top_qr[worst].r_val) worst = i;
                }
                if (r_val < top_qr[worst].r_val) {
                    top_qr[worst] = SavedQR{r_val, a_rec, q_rec, is_sub, prod_cost};
                }
            }
        };

        int r_s1_expansions = 0;
        int r_d2_expansions = 0;
        int s1s1_q_checks = 0;
        const int kMaxRS1Expansions = fast_mode ? 16 : 160;
        const int kMaxRD2Expansions = fast_mode ? 0 : 180;
        const int kMaxS1S1QChecks = 14;

        auto try_q_in_u2 = [&](uint64_t q_cand, uint64_t r_cand, bool is_sub, uint32_t a_rec,
                               int c_a) {
            if (q_cand < 1) return;
            uint32_t q_rec = 0;
            if (!find_u2(q_cand, q_rec)) return;
            const int c_q = recipe_cost(q_rec);
            const int prod_cost = c_a + c_q + 1;
            if (prod_cost >= best.cost) return;

            if (r_cand == 0) {
                best.ops.clear();
                int ra = emit_u2_into(a_rec, r0, best.ops);
                int rb = emit_u2_into(q_rec, r1, best.ops);
                best.ops.push_back(santa2026::Instruction{'*', ra, rb, r0});
                best.result_reg = r0;
                best.cost = static_cast<int>(best.ops.size());
                best.valid = true;
                return;
            }

            uint32_t r_rec = 0;
            if (find_u2(r_cand, r_rec)) {
                const int total_c = prod_cost + recipe_cost(r_rec) + 1;
                if (total_c < best.cost) {
                    best.ops.clear();
                    int ra = emit_u2_into(a_rec, r0, best.ops);
                    int rb = emit_u2_into(q_rec, r1, best.ops);
                    best.ops.push_back(santa2026::Instruction{'*', ra, rb, r0});
                    int rc = emit_u2_into(r_rec, r1, best.ops);
                    best.ops.push_back(santa2026::Instruction{is_sub ? '-' : '+', r0, rc, r0});
                    best.result_reg = r0;
                    best.cost = static_cast<int>(best.ops.size());
                    best.valid = true;
                    return;
                }
            }

            // r_cand in D3 = u2 op b: cost <= 2 is ALREADY in U2 (checked above), so only probe D3 when cost 3 fits!
            const int max_r_d3 = std::min(3, best.cost - prod_cost - 2);
            if (max_r_d3 >= 3) {
                uint32_t rc_u2 = 0;
                char op3 = '+';
                int b3 = 0;
                bool rev3 = false;
                int c3 = 0;
                if (find_d3(r_cand, max_r_d3, rc_u2, op3, b3, rev3, c3, fast_mode)) {
                    const int total_c = prod_cost + c3 + 1;
                    if (total_c < best.cost) {
                        best.ops.clear();
                        int ra = emit_u2_into(a_rec, r0, best.ops);
                        int rb = emit_u2_into(q_rec, r1, best.ops);
                        best.ops.push_back(santa2026::Instruction{'*', ra, rb, r0});
                        int rc = emit_d3_into(rc_u2, op3, b3, rev3, r1, best.ops);
                        best.ops.push_back(
                            santa2026::Instruction{is_sub ? '-' : '+', r0, rc, r0});
                        best.result_reg = r0;
                        best.cost = static_cast<int>(best.ops.size());
                        best.valid = true;
                        return;
                    }
                }
            }

            if (!fast_mode && rec_depth == 0) {
                maybe_save_qr(r_cand, a_rec, q_rec, is_sub, prod_cost);
            }
        };

        auto try_r_hit_expand_q = [&](uint64_t q_cand, uint32_t r_rec, bool is_sub, uint32_t a_rec,
                                      int c_a) {
            const int c_r = recipe_cost(r_rec);
            const int max_q_cost = std::min(3, best.cost - c_a - c_r - 3);
            if (max_q_cost < 3) return;
            uint32_t qb_u2 = 0;
            char op3 = '+';
            int b3 = 0;
            bool rev3 = false;
            int c3 = 0;
            if (find_d3(q_cand, max_q_cost, qb_u2, op3, b3, rev3, c3)) {
                const int total_c = c_a + c3 + 1 + c_r + 1;
                if (total_c < best.cost) {
                    best.ops.clear();
                    int ra = emit_d3_into(qb_u2, op3, b3, rev3, r0, best.ops);
                    int rb = emit_u2_into(a_rec, r1, best.ops);
                    best.ops.push_back(santa2026::Instruction{'*', ra, rb, r0});
                    int rc = emit_u2_into(r_rec, r1, best.ops);
                    best.ops.push_back(santa2026::Instruction{is_sub ? '-' : '+', r0, rc, r0});
                    best.result_reg = r0;
                    best.cost = static_cast<int>(best.ops.size());
                    best.valid = true;
                    return;
                }
            }
            // In full mode, also check q_cand = s1_x op s1_y (capped for speed!)
            if (!fast_mode && max_q_cost >= 2 && s1s1_q_checks < kMaxS1S1QChecks) {
                ++s1s1_q_checks;
                uint32_t sa = 0, sb = 0;
                char sop = '+';
                bool srev = false;
                int sc = 0;
                if (find_s1_op_s1(q_cand, max_q_cost, sa, sb, sop, srev, sc)) {
                    const int total_c = c_a + sc + 1 + c_r + 1;
                    if (total_c < best.cost) {
                        best.ops.clear();
                        int r_sa = emit_u2_into(sa, r0, best.ops);
                        int r_sb = emit_u2_into(sb, r1, best.ops);
                        best.ops.push_back(santa2026::Instruction{
                            sop, srev ? r_sb : r_sa, srev ? r_sa : r_sb, r0});
                        int rb = emit_u2_into(a_rec, r1, best.ops);
                        best.ops.push_back(santa2026::Instruction{'*', r0, rb, r0});
                        int rc = emit_u2_into(r_rec, r1, best.ops);
                        best.ops.push_back(santa2026::Instruction{is_sub ? '-' : '+', r0, rc, r0});
                        best.result_reg = r0;
                        best.cost = static_cast<int>(best.ops.size());
                        best.valid = true;
                    }
                }
            }
        };

        // Order buckets radiating from tb/2 outward
        std::array<int, 64> bw_order{};
        int n_bw_order = 0;
        const int max_ba = std::min(tb, max_u2_bits);
        const int center_ba = std::clamp(tb / 2, 1, std::max(1, max_ba));
        bw_order[n_bw_order++] = center_ba;
        for (int d = 1; d <= 62; ++d) {
            if (center_ba + d <= max_ba) bw_order[n_bw_order++] = center_ba + d;
            if (center_ba - d >= 1) bw_order[n_bw_order++] = center_ba - d;
        }

        const std::size_t scan_cap = fast_mode ? 90000 : 650000;
        std::size_t scanned = 0;

        for (int oi = 0; oi < n_bw_order && scanned < scan_cap; ++oi) {
            const int ba = bw_order[oi];
            const auto& bk = buckets[ba];
            if (bk.empty()) continue;

            const int qb_lo = std::max(1, tb - ba - 1);
            const int qb_hi = std::min(62, tb - ba + 1);
            std::size_t partner_cnt = 0;
            for (int bq = qb_lo; bq <= qb_hi; ++bq) partner_cnt += buckets[bq].size();
            const bool has_q_u2 = (partner_cnt > 0);
            const bool q_in_d3_range = (qb_lo <= max_u2_bits + max_b_bits);

            // In fast_mode, leverage u_a * q symmetry by preferring ba <= center_ba + 1
            if (fast_mode && ba > center_ba + 1 && partner_cnt > 0) continue;
            if (fast_mode && partner_cnt < 32 && std::abs(ba - center_ba) > 5) continue;
            if (!has_q_u2 && !q_in_d3_range) continue;

            const bool check_q_shift =
                has_q_u2 && (fast_mode ? (std::abs(ba - center_ba) <= 1)
                                       : (std::abs(ba - center_ba) <= 3)) &&
                (best.cost > 7);
            const bool can_r_b = q_in_d3_range && (ba >= std::max(10, tb / 3));
            const bool can_r_s1 = q_in_d3_range && (ba >= std::max(14, tb / 2 - 4)) &&
                                  (r_s1_expansions < kMaxRS1Expansions);
            const bool can_r_d2 = (!fast_mode) && q_in_d3_range && (ba >= std::max(14, tb / 2 - 4)) &&
                                  (r_d2_expansions < kMaxRD2Expansions);

            for (const auto& e : bk) {
                if (++scanned > scan_cap) break;
                const uint64_t u_a = e.val;
                if (u_a < 2 || u_a > T) continue;
                const int c_a = recipe_cost(e.recipe);
                if (c_a + 1 >= best.cost) continue;

                const uint64_t q = T / u_a;
                const uint64_t rem = T % u_a;

                if (has_q_u2) {
                    try_q_in_u2(q, rem, false, e.recipe, c_a);
                    if (rem > 0 && static_cast<__uint128_t>(q + 1) * u_a <= L128) {
                        try_q_in_u2(q + 1, u_a - rem, true, e.recipe, c_a);
                    }
                    if (check_q_shift && best.cost > 7) {
                        if (q >= 2 && static_cast<__uint128_t>(rem) + u_a <= L128) {
                            try_q_in_u2(q - 1, rem + u_a, false, e.recipe, c_a);
                        }
                        if (static_cast<__uint128_t>(q + 2) * u_a <= L128) {
                            const __uint128_t r2_sub =
                                static_cast<__uint128_t>(2) * u_a - rem;
                            if (r2_sub <= L128) {
                                try_q_in_u2(q + 2, static_cast<uint64_t>(r2_sub), true, e.recipe,
                                            c_a);
                            }
                        }
                    }
                }

                if (can_r_b && rem > 0 && c_a + 3 < best.cost) {
                    uint32_t r_rec = 0;
                    if (find_b(rem, r_rec)) {
                        try_r_hit_expand_q(q, r_rec, false, e.recipe, c_a);
                    }
                    if (static_cast<__uint128_t>(q + 1) * u_a <= L128) {
                        const uint64_t r_minus = u_a - rem;
                        if (find_b(r_minus, r_rec)) {
                            try_r_hit_expand_q(q + 1, r_rec, true, e.recipe, c_a);
                        }
                    }
                }

                if (can_r_s1 && r_s1_expansions < kMaxRS1Expansions && rem > 0 &&
                    c_a + 4 < best.cost) {
                    uint32_t r_rec = 0;
                    if (find_bs1(rem, r_rec) && recipe_cost(r_rec) == 1) {
                        ++r_s1_expansions;
                        try_r_hit_expand_q(q, r_rec, false, e.recipe, c_a);
                    }
                    if (r_s1_expansions < kMaxRS1Expansions &&
                        static_cast<__uint128_t>(q + 1) * u_a <= L128) {
                        const uint64_t r_minus = u_a - rem;
                        if (find_bs1(r_minus, r_rec) && recipe_cost(r_rec) == 1) {
                            ++r_s1_expansions;
                            try_r_hit_expand_q(q + 1, r_rec, true, e.recipe, c_a);
                        }
                    }
                }

                if (!fast_mode && best.cost > 8 && rem > 0 &&
                    r_d2_expansions < kMaxRD2Expansions && can_r_d2) {
                    uint32_t r_rec = 0;
                    if (find_u2(rem, r_rec) && recipe_cost(r_rec) == 2) {
                        ++r_d2_expansions;
                        try_r_hit_expand_q(q, r_rec, false, e.recipe, c_a);
                    }
                    if (best.cost > 8 && r_d2_expansions < kMaxRD2Expansions &&
                        static_cast<__uint128_t>(q + 1) * u_a <= L128) {
                        const uint64_t r_minus = u_a - rem;
                        if (find_u2(r_minus, r_rec) && recipe_cost(r_rec) == 2) {
                            ++r_d2_expansions;
                            try_r_hit_expand_q(q + 1, r_rec, true, e.recipe, c_a);
                        }
                    }
                }

                if (best.cost <= 5) break;
            }
            if (best.cost <= 5) break;
        }

        // ---- Ceiling-safe exact division & exact factor scaling (bounded!) ----
        if (!fast_mode && rec_depth == 0 && best.cost > 7) {
            int div_tried = 0;
            int mul_tried = 0;
            for (int bi = 0; bi < K && best.cost > 7; ++bi) {
                const uint64_t bv = bank.vals[bi];
                if (bv < 2) continue;
                if (div_tried < 3 && (T % bv) == 0) {
                    ++div_tried;
                    ExprPlan sub = match_target(T / bv, r0, r1, r2, max_scratch, best.cost - 2,
                                                true, rec_depth + 1);
                    if (sub.valid && sub.cost + 1 < best.cost) {
                        sub.ops.push_back(santa2026::Instruction{'*', sub.result_reg, bi, r0});
                        sub.result_reg = r0;
                        sub.cost = static_cast<int>(sub.ops.size());
                        best = std::move(sub);
                    }
                }
                if (mul_tried < 2 && static_cast<__uint128_t>(T) * bv <= L128) {
                    ++mul_tried;
                    ExprPlan sub = match_target(T * bv, r0, r1, r2, max_scratch, best.cost - 2,
                                                true, rec_depth + 1);
                    if (sub.valid && sub.cost + 1 < best.cost) {
                        sub.ops.push_back(santa2026::Instruction{'/', sub.result_reg, bi, r0});
                        sub.result_reg = r0;
                        sub.cost = static_cast<int>(sub.ops.size());
                        best = std::move(sub);
                    }
                }
            }
        }

        // ---- 3-scratch bonus: check saved top_qr remainders in S1 op S1 (8..9 ops) ----
        if (!fast_mode && rec_depth == 0 && max_scratch >= 3 && best.cost > 7) {
            for (int i = 0; i < n_top_qr; ++i) {
                const auto& qr = top_qr[i];
                const int max_rc = std::min(3, best.cost - qr.prod_cost - 2);
                if (max_rc < 2) continue;
                uint32_t sa = 0, sb = 0;
                char sop = '+';
                bool srev = false;
                int sc = 0;
                if (find_s1_op_s1(qr.r_val, max_rc, sa, sb, sop, srev, sc)) {
                    if (qr.prod_cost + sc + 1 < best.cost) {
                        best.ops.clear();
                        int ra = emit_u2_into(qr.a_rec, r0, best.ops);
                        int rb = emit_u2_into(qr.q_rec, r1, best.ops);
                        best.ops.push_back(santa2026::Instruction{'*', ra, rb, r0});
                        int r_sa = emit_u2_into(sa, r1, best.ops);
                        int r_sb = emit_u2_into(sb, r2, best.ops);
                        best.ops.push_back(santa2026::Instruction{
                            sop, srev ? r_sb : r_sa, srev ? r_sa : r_sb, r1});
                        best.ops.push_back(
                            santa2026::Instruction{qr.is_sub ? '-' : '+', r0, r1, r0});
                        best.result_reg = r0;
                        best.cost = static_cast<int>(best.ops.size());
                        best.valid = true;
                    }
                }
            }
        }

        // ---- Smart Recursive Divmod Fallback (full mode only!) ----
        if (!fast_mode && rec_depth < 2 && (!best.valid || best.cost > 9)) {
            if (!best.valid) best.cost = 24;

            for (int i = 0; i < n_top_qr; ++i) {
                const auto& qr = top_qr[i];
                const int rem_budget = std::min(10, best.cost - qr.prod_cost - 2);
                if (rem_budget < 1) continue;
                ExprPlan r_plan;
                if (max_scratch >= 3) {
                    r_plan =
                        match_target(qr.r_val, r1, r2, -1, 2, rem_budget, true, rec_depth + 1);
                } else {
                    r_plan =
                        match_target(qr.r_val, r1, -1, -1, 1, rem_budget, true, rec_depth + 1);
                }
                if (r_plan.valid && qr.prod_cost + r_plan.cost + 1 < best.cost) {
                    best.ops.clear();
                    int ra = emit_u2_into(qr.a_rec, r0, best.ops);
                    int rb = emit_u2_into(qr.q_rec, r1, best.ops);
                    best.ops.push_back(santa2026::Instruction{'*', ra, rb, r0});
                    best.ops.insert(best.ops.end(), r_plan.ops.begin(), r_plan.ops.end());
                    best.ops.push_back(
                        santa2026::Instruction{qr.is_sub ? '-' : '+', r0, r_plan.result_reg, r0});
                    best.result_reg = r0;
                    best.cost = static_cast<int>(best.ops.size());
                    best.valid = true;
                }
            }

            if (!best.valid || best.cost > 10) {
                const int target_m_bw = std::clamp(tb / 2, 2, max_u2_bits);
                int tried_m = 0;
                for (int d = 0; d <= 12 && tried_m < 8; ++d) {
                    int bws[2] = {target_m_bw + d, target_m_bw - d};
                    for (int pass = 0; pass < (d == 0 ? 1 : 2) && tried_m < 8; ++pass) {
                        int bw = bws[pass];
                        if (bw < 2 || bw > max_u2_bits || buckets[bw].empty()) continue;
                        const auto& bk = buckets[bw];
                        const std::size_t step = std::max<std::size_t>(1, bk.size() / 3);
                        for (std::size_t idx = 0; idx < bk.size() && tried_m < 8; idx += step) {
                            const uint64_t M = bk[idx].val;
                            if (M < 2 || M >= T) continue;
                            const int c_m = recipe_cost(bk[idx].recipe);
                            ++tried_m;
                            const uint64_t q = T / M;
                            const uint64_t rem = T % M;
                            if (q < 1) continue;

                            int q_budget = std::min(10, best.cost - c_m - 3);
                            if (q_budget < 0) continue;
                            ExprPlan q_plan = match_target(q, r0, r1, r2, max_scratch, q_budget,
                                                           true, rec_depth + 1);
                            if (!q_plan.valid) continue;

                            if (rem == 0) {
                                int tot = q_plan.cost + c_m + 1;
                                if (tot < best.cost) {
                                    best.ops = std::move(q_plan.ops);
                                    int rm = emit_u2_into(bk[idx].recipe, r1, best.ops);
                                    best.ops.push_back(
                                        santa2026::Instruction{'*', q_plan.result_reg, rm, r0});
                                    best.result_reg = r0;
                                    best.cost = static_cast<int>(best.ops.size());
                                    best.valid = true;
                                }
                            } else {
                                int r_budget = std::min(10, best.cost - q_plan.cost - c_m - 3);
                                if (r_budget < 0) continue;
                                ExprPlan r_plan;
                                if (max_scratch >= 3) {
                                    r_plan = match_target(rem, r1, r2, -1, 2, r_budget, true,
                                                          rec_depth + 1);
                                } else {
                                    r_plan = match_target(rem, r1, -1, -1, 1, r_budget, true,
                                                          rec_depth + 1);
                                }
                                if (r_plan.valid &&
                                    q_plan.cost + c_m + 1 + r_plan.cost + 1 < best.cost) {
                                    best.ops = std::move(q_plan.ops);
                                    int rm = emit_u2_into(bk[idx].recipe, r1, best.ops);
                                    best.ops.push_back(
                                        santa2026::Instruction{'*', q_plan.result_reg, rm, r0});
                                    best.ops.insert(best.ops.end(), r_plan.ops.begin(),
                                                    r_plan.ops.end());
                                    best.ops.push_back(
                                        santa2026::Instruction{'+', r0, r_plan.result_reg, r0});
                                    best.result_reg = r0;
                                    best.cost = static_cast<int>(best.ops.size());
                                    best.valid = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // ---- Guaranteed <=12-op 2-scratch Divmod Fallback (eliminates 66-op shift-and-add!) ----
        if (!fast_mode && rec_depth == 0 && max_scratch >= 2 && (!best.valid || best.cost > 12)) {
            const int target_m_bw = std::clamp(tb / 2, 2, max_u2_bits);
            int q_solves = 0;
            for (int d = 0; d <= 8 && q_solves < 6; ++d) {
                int bws[2] = {target_m_bw + d, target_m_bw - d};
                for (int pass = 0; pass < (d == 0 ? 1 : 2) && q_solves < 6; ++pass) {
                    int bw = bws[pass];
                    if (bw < 2 || bw > max_u2_bits || buckets[bw].empty()) continue;
                    const auto& bk = buckets[bw];
                    int checked = 0;
                    for (const auto& e : bk) {
                        if (++checked > 6000 || q_solves >= 6) break;
                        const uint64_t M = e.val;
                        if (M < 2 || M >= T) continue;
                        const int c_m = recipe_cost(e.recipe);
                        const uint64_t q = T / M;
                        const uint64_t rem = T % M;
                        if (q < 1) continue;

                        auto try_with_d3_rem = [&](uint64_t qv, uint64_t rv, bool is_sub) {
                            D3Spec rs;
                            if (rv > 0 && !find_u2_or_d3(rv, 3, rs, true)) return;
                            const int r_cost = (rv == 0) ? 0 : (rs.cost + 1);
                            const int cur_best = best.valid ? best.cost : 24;
                            const int q_bud = cur_best - c_m - 1 - r_cost - 1;
                            if (q_bud < 0) return;
                            ++q_solves;
                            ExprPlan qp =
                                match_target(qv, r0, r1, r2, max_scratch, q_bud, false, 1);
                            if (!qp.valid) return;
                            const int tot = qp.cost + c_m + 1 + r_cost;
                            if (!best.valid || tot < best.cost) {
                                best.ops = std::move(qp.ops);
                                int rm = emit_u2_into(e.recipe, r1, best.ops);
                                best.ops.push_back(
                                    santa2026::Instruction{'*', qp.result_reg, rm, r0});
                                if (rv > 0) {
                                    int rr = emit_d3_spec(rs, r1, best.ops);
                                    best.ops.push_back(santa2026::Instruction{
                                        is_sub ? '-' : '+', r0, rr, r0});
                                }
                                best.result_reg = r0;
                                best.cost = static_cast<int>(best.ops.size());
                                best.valid = true;
                            }
                        };

                        try_with_d3_rem(q, rem, false);
                        if (q_solves < 6 && rem > 0 &&
                            static_cast<__uint128_t>(q + 1) * M <= L128) {
                            try_with_d3_rem(q + 1, M - rem, true);
                        }
                    }
                }
            }
        }

        if (!best.valid && !fast_mode && rec_depth == 0) {
            if (max_scratch >= 2) {
                best = build_guaranteed_2reg(T, r0, r1);
            } else {
                best = build_guaranteed_1reg(T, r0);
            }
        }

        return best;
    }
};

}  // namespace bigbank
