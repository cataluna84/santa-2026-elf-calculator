#pragma once

// Clean-room C++20 arithmetic, bit utilities, and flat open-addressed hash map
// for Wave 45B SM-Hub-LNS.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sm_hub {

__extension__ using uint128_t = unsigned __int128;

inline constexpr uint8_t OP_ADD = 0U;
inline constexpr uint8_t OP_SUB = 1U;
inline constexpr uint8_t OP_MUL = 2U;
inline constexpr uint8_t OP_DIV = 3U;

inline constexpr char op_to_char(uint8_t op) noexcept {
    switch (op) {
        case OP_ADD: return '+';
        case OP_SUB: return '-';
        case OP_MUL: return '*';
        case OP_DIV: return '/';
        default: return '?';
    }
}

inline constexpr uint8_t char_to_op(char c) noexcept {
    switch (c) {
        case '+': return OP_ADD;
        case '-': return OP_SUB;
        case '*': return OP_MUL;
        case '/': return OP_DIV;
        default: return 255U;
    }
}

inline bool eval_op(uint8_t op, uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) noexcept {
    if (a == 0ULL || b == 0ULL) return false;
    switch (op) {
        case OP_ADD: {
            const uint128_t s = static_cast<uint128_t>(a) + static_cast<uint128_t>(b);
            if (s < 1U || s > static_cast<uint128_t>(limit)) return false;
            out = static_cast<uint64_t>(s);
            return true;
        }
        case OP_SUB: {
            if (a <= b) return false;
            const uint64_t d = a - b;
            if (d < 1ULL || d > limit) return false;
            out = d;
            return true;
        }
        case OP_MUL: {
            const uint128_t p = static_cast<uint128_t>(a) * static_cast<uint128_t>(b);
            if (p < 1U || p > static_cast<uint128_t>(limit)) return false;
            out = static_cast<uint64_t>(p);
            return true;
        }
        case OP_DIV: {
            if (b == 0ULL || (a % b) != 0ULL) return false;
            const uint64_t q = a / b;
            if (q < 1ULL || q > limit) return false;
            out = q;
            return true;
        }
        default:
            return false;
    }
}

inline constexpr int bit_len(uint64_t x) noexcept {
    return (x == 0ULL) ? 0 : (64 - std::countl_zero(x));
}

inline uint64_t u64_gcd(uint64_t a, uint64_t b) noexcept {
    while (b != 0ULL) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline uint64_t isqrt_u64(uint64_t n) noexcept {
    if (n == 0ULL) return 0ULL;
    uint64_t x = static_cast<uint64_t>(std::sqrt(static_cast<double>(n)));
    while (static_cast<uint128_t>(x + 1ULL) * static_cast<uint128_t>(x + 1ULL) <= static_cast<uint128_t>(n)) {
        ++x;
    }
    while (static_cast<uint128_t>(x) * static_cast<uint128_t>(x) > static_cast<uint128_t>(n)) {
        --x;
    }
    return x;
}

inline constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

struct OpStep {
    uint8_t op = OP_ADD;
    uint64_t a = 0ULL;
    uint64_t b = 0ULL;
    uint64_t out = 0ULL;
};

// Fast power-of-2 open-addressed flat hash table for non-zero uint64_t keys (0ULL = empty slot).
template <typename Val>
class FlatU64Map {
public:
    struct Entry {
        uint64_t key = 0ULL;
        Val val{};
    };

    FlatU64Map() = default;

    void init_capacity(std::size_t expected_items) {
        std::size_t cap = 64U;
        const std::size_t need = std::max<std::size_t>(expected_items * 2U + 16U, 64U);
        while (cap < need) cap <<= 1U;
        table_.assign(cap, Entry{});
        mask_ = cap - 1U;
        size_ = 0U;
    }

    void clear() {
        for (auto& e : table_) e.key = 0ULL;
        size_ = 0U;
    }

    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0U; }

    bool contains(uint64_t key) const noexcept {
        if (key == 0ULL || table_.empty()) return false;
        std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & mask_;
        while (true) {
            const uint64_t k = table_[idx].key;
            if (k == key) return true;
            if (k == 0ULL) return false;
            idx = (idx + 1U) & mask_;
        }
    }

    const Val* find(uint64_t key) const noexcept {
        if (key == 0ULL || table_.empty()) return nullptr;
        std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & mask_;
        while (true) {
            const uint64_t k = table_[idx].key;
            if (k == key) return &table_[idx].val;
            if (k == 0ULL) return nullptr;
            idx = (idx + 1U) & mask_;
        }
    }

    bool insert_if_absent(uint64_t key, const Val& val) {
        if (key == 0ULL) return false;
        if (table_.empty()) {
            init_capacity(64U);
        } else if ((size_ + 1U) * 10U >= table_.size() * 6U) {
            rehash(table_.size() * 2U);
        }
        std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & mask_;
        while (true) {
            const uint64_t k = table_[idx].key;
            if (k == key) return false;
            if (k == 0ULL) {
                table_[idx].key = key;
                table_[idx].val = val;
                ++size_;
                return true;
            }
            idx = (idx + 1U) & mask_;
        }
    }

    void insert_or_assign(uint64_t key, const Val& val) {
        if (key == 0ULL) return;
        if (table_.empty()) {
            init_capacity(64U);
        } else if ((size_ + 1U) * 10U >= table_.size() * 6U) {
            rehash(table_.size() * 2U);
        }
        std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & mask_;
        while (true) {
            const uint64_t k = table_[idx].key;
            if (k == key) {
                table_[idx].val = val;
                return;
            }
            if (k == 0ULL) {
                table_[idx].key = key;
                table_[idx].val = val;
                ++size_;
                return;
            }
            idx = (idx + 1U) & mask_;
        }
    }

    const std::vector<Entry>& entries() const noexcept { return table_; }

private:
    void rehash(std::size_t new_cap) {
        std::vector<Entry> old = std::move(table_);
        table_.assign(new_cap, Entry{});
        mask_ = new_cap - 1U;
        size_ = 0U;
        for (const auto& e : old) {
            if (e.key != 0ULL) {
                std::size_t idx = static_cast<std::size_t>(splitmix64(e.key)) & mask_;
                while (table_[idx].key != 0ULL) idx = (idx + 1U) & mask_;
                table_[idx] = e;
                ++size_;
            }
        }
    }

    std::vector<Entry> table_;
    std::size_t mask_ = 0U;
    std::size_t size_ = 0U;
};

}  // namespace sm_hub
