#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace elf {

constexpr int MAX_REGS = 48;
constexpr size_t MAX_INSTRS = 4096;
constexpr size_t MAX_JSON_BYTES = 131072;

enum Op : uint8_t {
    OP_ADD = 0,
    OP_SUB = 1,
    OP_MUL = 2,
    OP_DIV = 3
};

inline char op_char(uint8_t op) noexcept {
    static constexpr char kChars[4] = {'+', '-', '*', '/'};
    return kChars[op & 3];
}

struct Instr {
    uint8_t op;
    uint8_t i;
    uint8_t j;
    uint8_t d;
};

struct Puzzle {
    std::string id;
    std::vector<uint64_t> starting_values;
    std::vector<uint64_t> targets;
    uint64_t value_limit = 0;
    int registers = 48;
    // Optional metadata (present in practice_puzzles.csv)
    std::string family;
    std::string design_tier;
    int lower_bound = 0;
};

using Program = std::vector<Instr>;

struct Candidate {
    Program prog;
    std::string strategy;
};

inline bool apply_op(uint8_t op, uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) noexcept {
    switch (op) {
        case OP_ADD: {
            __uint128_t s = static_cast<__uint128_t>(a) + b;
            if (s == 0 || s > limit) return false;
            out = static_cast<uint64_t>(s);
            return true;
        }
        case OP_SUB: {
            if (a <= b) return false;
            out = a - b;
            return out <= limit;
        }
        case OP_MUL: {
            __uint128_t p = static_cast<__uint128_t>(a) * b;
            if (p == 0 || p > limit) return false;
            out = static_cast<uint64_t>(p);
            return true;
        }
        case OP_DIV: {
            if (b == 0 || (a % b) != 0) return false;
            out = a / b;
            return out >= 1 && out <= limit;
        }
        default:
            return false;
    }
}

inline uint64_t isqrt_u64(uint64_t x) noexcept {
    if (x == 0) return 0;
    uint64_t s = static_cast<uint64_t>(std::sqrt(static_cast<long double>(x)));
    while (static_cast<__uint128_t>(s + 1) * (s + 1) <= x) ++s;
    while (static_cast<__uint128_t>(s) * s > x) --s;
    return s;
}

inline int bit_len(uint64_t x) noexcept {
    return x == 0 ? 0 : (64 - std::countl_zero(x));
}

inline uint64_t hash_u64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed = 0x123456789abcdef0ULL) : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    size_t next_idx(size_t n) noexcept {
        return static_cast<size_t>(next() % n);
    }
};

// Fast open-addressing hash map for positive uint64_t keys (0 = empty sentinel).
template <typename V>
class FlatHashMap {
public:
    static constexpr uint32_t NOT_FOUND = std::numeric_limits<uint32_t>::max();

    FlatHashMap() = default;
    explicit FlatHashMap(size_t expected) { reserve(expected); }

    void clear() {
        std::fill(keys_.begin(), keys_.end(), 0ULL);
        size_ = 0;
    }

    void reserve(size_t expected) {
        size_t cap = 16;
        while (cap < expected * 2 + 8) cap <<= 1;
        if (cap <= keys_.size()) {
            clear();
            return;
        }
        keys_.assign(cap, 0ULL);
        vals_.resize(cap);
        mask_ = cap - 1;
        size_ = 0;
    }

    bool insert_if_absent(uint64_t key, const V& val) {
        if ((size_ + 1) * 10 >= keys_.size() * 6) {
            rehash(keys_.empty() ? 64 : keys_.size() * 2);
        }
        size_t idx = hash_u64(key) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == 0ULL) {
                keys_[idx] = key;
                vals_[idx] = val;
                ++size_;
                return true;
            }
            if (k == key) return false;
            idx = (idx + 1) & mask_;
        }
    }

    void insert_or_assign(uint64_t key, const V& val) {
        if ((size_ + 1) * 10 >= keys_.size() * 6) {
            rehash(keys_.empty() ? 64 : keys_.size() * 2);
        }
        size_t idx = hash_u64(key) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == 0ULL) {
                keys_[idx] = key;
                vals_[idx] = val;
                ++size_;
                return;
            }
            if (k == key) {
                vals_[idx] = val;
                return;
            }
            idx = (idx + 1) & mask_;
        }
    }

    const V* find(uint64_t key) const noexcept {
        if (keys_.empty() || key == 0ULL) return nullptr;
        size_t idx = hash_u64(key) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == key) return &vals_[idx];
            if (k == 0ULL) return nullptr;
            idx = (idx + 1) & mask_;
        }
    }

    V* find(uint64_t key) noexcept {
        if (keys_.empty() || key == 0ULL) return nullptr;
        size_t idx = hash_u64(key) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == key) return &vals_[idx];
            if (k == 0ULL) return nullptr;
            idx = (idx + 1) & mask_;
        }
    }

    bool contains(uint64_t key) const noexcept {
        return find(key) != nullptr;
    }

    size_t size() const noexcept { return size_; }

private:
    void rehash(size_t new_cap) {
        std::vector<uint64_t> old_k = std::move(keys_);
        std::vector<V> old_v = std::move(vals_);
        keys_.assign(new_cap, 0ULL);
        vals_.resize(new_cap);
        mask_ = new_cap - 1;
        size_ = 0;
        for (size_t i = 0; i < old_k.size(); ++i) {
            if (old_k[i] != 0ULL) {
                size_t idx = hash_u64(old_k[i]) & mask_;
                while (keys_[idx] != 0ULL) idx = (idx + 1) & mask_;
                keys_[idx] = old_k[i];
                vals_[idx] = old_v[i];
                ++size_;
            }
        }
    }

    std::vector<uint64_t> keys_;
    std::vector<V> vals_;
    size_t mask_ = 0;
    size_t size_ = 0;
};

// Compact 2-hash Bloom filter for fast negative rejection before hash map probes.
class BloomFilter {
public:
    explicit BloomFilter(size_t pow2_bits = 23) { init(pow2_bits); }

    void init(size_t pow2_bits) {
        num_bits_ = 1ULL << pow2_bits;
        mask_ = num_bits_ - 1;
        words_.assign(num_bits_ >> 6, 0ULL);
    }

    void clear() {
        std::fill(words_.begin(), words_.end(), 0ULL);
    }

    inline void add(uint64_t key) noexcept {
        uint64_t h = hash_u64(key);
        uint64_t b1 = h & mask_;
        uint64_t b2 = (h >> 32) & mask_;
        words_[b1 >> 6] |= (1ULL << (b1 & 63));
        words_[b2 >> 6] |= (1ULL << (b2 & 63));
    }

    inline bool may_contain(uint64_t key) const noexcept {
        uint64_t h = hash_u64(key);
        uint64_t b1 = h & mask_;
        uint64_t b2 = (h >> 32) & mask_;
        return ((words_[b1 >> 6] >> (b1 & 63)) & 1ULL) &&
               ((words_[b2 >> 6] >> (b2 & 63)) & 1ULL);
    }

private:
    size_t num_bits_ = 0;
    size_t mask_ = 0;
    std::vector<uint64_t> words_;
};

} // namespace elf
