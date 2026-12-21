#pragma once

// Clean-room core types, 128-bit safe arithmetic, FastDiv64, generation-stamped hash map,
// 128-bit target reachability mask, and L2 Bloom filter for cpp/dag_sa_lns.

#include "../include/verifier.hpp"
#include "../scheduler/reg_sched.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace dag_sa {

__extension__ using u128 = unsigned __int128;

enum class Op : uint8_t { Add = 0, Sub = 1, Mul = 2, Div = 3 };

inline constexpr char op_to_char(Op op) noexcept {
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
        default:  return Op::Add;
    }
}

inline constexpr reg_sched::Op to_rs_op(Op op) noexcept {
    switch (op) {
        case Op::Add: return reg_sched::Op::Add;
        case Op::Sub: return reg_sched::Op::Sub;
        case Op::Mul: return reg_sched::Op::Mul;
        case Op::Div: return reg_sched::Op::Div;
    }
    return reg_sched::Op::Add;
}

inline bool eval_op(Op op, uint64_t a, uint64_t b, uint64_t value_limit, uint64_t& out) noexcept {
    if (a == 0ULL || b == 0ULL || a > value_limit || b > value_limit) return false;
    switch (op) {
        case Op::Add: {
            const u128 s = static_cast<u128>(a) + static_cast<u128>(b);
            if (s == 0 || s > value_limit) return false;
            out = static_cast<uint64_t>(s);
            return true;
        }
        case Op::Sub: {
            if (a <= b) return false;
            out = a - b;
            return out <= value_limit;
        }
        case Op::Mul: {
            const u128 p = static_cast<u128>(a) * static_cast<u128>(b);
            if (p == 0 || p > value_limit) return false;
            out = static_cast<uint64_t>(p);
            return true;
        }
        case Op::Div: {
            if ((a % b) != 0ULL) return false;
            out = a / b;
            return out >= 1ULL && out <= value_limit;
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

struct FastRng {
    uint64_t s;
    explicit FastRng(uint64_t seed = 1) noexcept : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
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

inline uint64_t isqrt_u64(uint64_t n) noexcept {
    if (n == 0ULL) return 0ULL;
    uint64_t x = static_cast<uint64_t>(std::sqrt(static_cast<long double>(n)));
    while (static_cast<u128>(x + 1ULL) * static_cast<u128>(x + 1ULL) <= n) ++x;
    while (static_cast<u128>(x) * static_cast<u128>(x) > n) --x;
    return x;
}

inline uint64_t gcd_u64(uint64_t a, uint64_t b) noexcept {
    while (b != 0ULL) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline int bit_len(uint64_t v) noexcept {
    return (v == 0ULL) ? 0 : (64 - std::countl_zero(v));
}

// ============================================================================
// Granlund-Montgomery Exact 64-bit Divisibility Oracle (0 hardware divs)
// ============================================================================

struct FastDiv64 {
    uint64_t val = 1ULL;
    uint64_t low_mask = 0ULL;
    uint64_t odd_inv = 1ULL;
    uint64_t max_quot = std::numeric_limits<uint64_t>::max();
    int shift = 0;

    static FastDiv64 make(uint64_t v) noexcept {
        FastDiv64 fd;
        if (v == 0ULL) return fd;
        fd.val = v;
        fd.shift = std::countr_zero(v);
        fd.low_mask = (fd.shift >= 64) ? ~0ULL : ((1ULL << static_cast<unsigned>(fd.shift)) - 1ULL);
        const uint64_t odd = v >> static_cast<unsigned>(fd.shift);
        uint64_t inv = 1ULL;
        for (int k = 0; k < 6; ++k) {
            inv *= (2ULL - odd * inv);
        }
        fd.odd_inv = inv;
        fd.max_quot = std::numeric_limits<uint64_t>::max() / v;
        return fd;
    }

    inline bool divides(uint64_t q, uint64_t& out_quot) const noexcept {
        if ((q & low_mask) != 0ULL) return false;
        const uint64_t d = (q >> static_cast<unsigned>(shift)) * odd_inv;
        if (d <= max_quot) {
            out_quot = d;
            return true;
        }
        return false;
    }
};

// ============================================================================
// 128-bit Target Reachability Bitmask (supports up to 128 unique targets)
// ============================================================================

struct TargetMask {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;

    inline void clear() noexcept { lo = 0ULL; hi = 0ULL; }
    inline bool empty() const noexcept { return (lo | hi) == 0ULL; }
    inline void set(int bit) noexcept {
        if (bit < 64) lo |= (1ULL << static_cast<unsigned>(bit));
        else if (bit < 128) hi |= (1ULL << static_cast<unsigned>(bit - 64));
    }
    inline bool test(int bit) const noexcept {
        if (bit < 64) return ((lo >> static_cast<unsigned>(bit)) & 1ULL) != 0ULL;
        if (bit < 128) return ((hi >> static_cast<unsigned>(bit - 64)) & 1ULL) != 0ULL;
        return false;
    }
    inline int popcount() const noexcept {
        return std::popcount(lo) + std::popcount(hi);
    }
    inline TargetMask operator|(const TargetMask& o) const noexcept {
        return TargetMask{lo | o.lo, hi | o.hi};
    }
    inline TargetMask operator&(const TargetMask& o) const noexcept {
        return TargetMask{lo & o.lo, hi & o.hi};
    }
    inline TargetMask operator~() const noexcept {
        return TargetMask{~lo, ~hi};
    }
    inline TargetMask& operator|=(const TargetMask& o) noexcept {
        lo |= o.lo;
        hi |= o.hi;
        return *this;
    }
    inline bool is_subset_of(const TargetMask& o) const noexcept {
        return ((lo & ~o.lo) | (hi & ~o.hi)) == 0ULL;
    }
    inline bool operator==(const TargetMask& o) const noexcept {
        return lo == o.lo && hi == o.hi;
    }
};

// ============================================================================
// Generation-Stamped Flat Open-Addressed Hash Map (O(1) clear)
// ============================================================================

struct StampedU64Map {
    std::vector<uint64_t> keys;
    std::vector<uint64_t> vals;
    std::vector<uint32_t> stamps;
    uint32_t epoch = 1U;
    std::size_t mask = 0;
    std::size_t count = 0;

    static inline std::size_t hash_key(uint64_t k) noexcept {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        return static_cast<std::size_t>(k);
    }

    void init(std::size_t expected_items) {
        std::size_t cap = 64;
        while (cap < expected_items * 2 + 32) cap <<= 1;
        if (keys.size() < cap) {
            keys.assign(cap, 0ULL);
            vals.assign(cap, 0ULL);
            stamps.assign(cap, 0U);
            epoch = 1U;
            mask = cap - 1;
            count = 0;
        } else {
            clear();
        }
    }

    void clear() noexcept {
        count = 0;
        ++epoch;
        if (epoch == 0U) {
            std::fill(stamps.begin(), stamps.end(), 0U);
            epoch = 1U;
        }
    }

    void grow() {
        const std::size_t old_cap = keys.size();
        const std::size_t new_cap = (old_cap == 0) ? 64 : (old_cap << 1);
        std::vector<uint64_t> nkeys(new_cap, 0ULL);
        std::vector<uint64_t> nvals(new_cap, 0ULL);
        std::vector<uint32_t> nstamps(new_cap, 0U);
        const std::size_t nmask = new_cap - 1;
        for (std::size_t i = 0; i < old_cap; ++i) {
            if (stamps[i] == epoch) {
                std::size_t idx = hash_key(keys[i]) & nmask;
                while (nstamps[idx] == 1U) idx = (idx + 1) & nmask;
                nkeys[idx] = keys[i];
                nvals[idx] = vals[i];
                nstamps[idx] = 1U;
            }
        }
        keys = std::move(nkeys);
        vals = std::move(nvals);
        stamps = std::move(nstamps);
        epoch = 1U;
        mask = nmask;
    }

    bool insert_if_absent(uint64_t k, uint64_t v) {
        if (keys.empty() || (count + 1) * 2 >= keys.size()) grow();
        std::size_t idx = hash_key(k) & mask;
        while (stamps[idx] == epoch) {
            if (keys[idx] == k) return false;
            idx = (idx + 1) & mask;
        }
        keys[idx] = k;
        vals[idx] = v;
        stamps[idx] = epoch;
        ++count;
        return true;
    }

    void insert_or_assign(uint64_t k, uint64_t v) {
        if (keys.empty() || (count + 1) * 2 >= keys.size()) grow();
        std::size_t idx = hash_key(k) & mask;
        while (stamps[idx] == epoch) {
            if (keys[idx] == k) {
                vals[idx] = v;
                return;
            }
            idx = (idx + 1) & mask;
        }
        keys[idx] = k;
        vals[idx] = v;
        stamps[idx] = epoch;
        ++count;
    }

    inline bool find(uint64_t k, uint64_t& out_v) const noexcept {
        if (mask == 0) return false;
        std::size_t idx = hash_key(k) & mask;
        while (stamps[idx] == epoch) {
            if (keys[idx] == k) {
                out_v = vals[idx];
                return true;
            }
            idx = (idx + 1) & mask;
        }
        return false;
    }

    inline bool contains(uint64_t k) const noexcept {
        if (mask == 0) return false;
        std::size_t idx = hash_key(k) & mask;
        while (stamps[idx] == epoch) {
            if (keys[idx] == k) return true;
            idx = (idx + 1) & mask;
        }
        return false;
    }
};

// ============================================================================
// Compact 64 KiB L2-Resident 2-Hash Bloom Filter for D1(V) Fast Rejection
// ============================================================================

struct Bloom64K {
    static constexpr std::size_t kWords = 8192;  // 64 KiB = 524,288 bits
    static constexpr uint64_t kBitMask = (kWords * 64ULL) - 1ULL;
    std::array<uint64_t, kWords> bits{};

    inline void clear() noexcept {
        std::memset(bits.data(), 0, sizeof(bits));
    }
    inline void add(uint64_t v) noexcept {
        const uint64_t h1 = splitmix64(v);
        const uint64_t h2 = (h1 >> 23) ^ (h1 * 0x9e3779b97f4a7c15ULL);
        const uint64_t b1 = h1 & kBitMask;
        const uint64_t b2 = h2 & kBitMask;
        bits[static_cast<std::size_t>(b1 >> 6)] |= (1ULL << static_cast<unsigned>(b1 & 63ULL));
        bits[static_cast<std::size_t>(b2 >> 6)] |= (1ULL << static_cast<unsigned>(b2 & 63ULL));
    }
    inline bool maybe_contains(uint64_t v) const noexcept {
        const uint64_t h1 = splitmix64(v);
        const uint64_t b1 = h1 & kBitMask;
        if ((bits[static_cast<std::size_t>(b1 >> 6)] & (1ULL << static_cast<unsigned>(b1 & 63ULL))) == 0ULL) {
            return false;
        }
        const uint64_t h2 = (h1 >> 23) ^ (h1 * 0x9e3779b97f4a7c15ULL);
        const uint64_t b2 = h2 & kBitMask;
        return (bits[static_cast<std::size_t>(b2 >> 6)] & (1ULL << static_cast<unsigned>(b2 & 63ULL))) != 0ULL;
    }
};

// ============================================================================
// Puzzle Context
// ============================================================================

struct PuzzleData {
    std::string id;
    std::vector<uint64_t> starting_values;
    std::vector<uint64_t> unique_targets;  // sorted unique targets
    uint64_t value_limit = 0ULL;
    int num_registers = 48;
    int max_target_bits = 0;

    santa2026::Puzzle verifier_puzzle;
    reg_sched::PuzzleSpec sched_spec;

    // Fast lookup for target index [0..num_targets-1], or -1
    int target_index(uint64_t v) const noexcept {
        auto it = std::lower_bound(unique_targets.begin(), unique_targets.end(), v);
        if (it != unique_targets.end() && *it == v) {
            return static_cast<int>(it - unique_targets.begin());
        }
        return -1;
    }

    int num_targets() const noexcept {
        return static_cast<int>(unique_targets.size());
    }
};

// Packed 1-op recipe for D1 table: (op:2, a_idx:15, b_idx:15) packed into uint64_t
inline constexpr uint64_t pack_d1(Op op, uint32_t ia, uint32_t ib) noexcept {
    return (static_cast<uint64_t>(op) << 32) |
           (static_cast<uint64_t>(ia) << 16) |
           static_cast<uint64_t>(ib);
}

inline constexpr Op unpack_d1_op(uint64_t packed) noexcept {
    return static_cast<Op>((packed >> 32) & 3ULL);
}
inline constexpr uint32_t unpack_d1_a(uint64_t packed) noexcept {
    return static_cast<uint32_t>((packed >> 16) & 0xFFFFULL);
}
inline constexpr uint32_t unpack_d1_b(uint64_t packed) noexcept {
    return static_cast<uint32_t>(packed & 0xFFFFULL);
}

// ============================================================================
// Recipe Step (value-based, for building/appending sub-DAGs cleanly)
// ============================================================================

struct ValueStep {
    uint64_t val = 0ULL;
    Op op = Op::Add;
    uint64_t a = 0ULL;
    uint64_t b = 0ULL;
    bool is_unit_div = false;  // true if computed as any_start / any_start == 1
};

}  // namespace dag_sa
