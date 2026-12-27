#pragma once

// Clean-room exact C0/C1/C2/C3 open-addressing hash table for DensePool-First synthesis.
// Stores 12 bytes/slot (8B key + 4B compact reconstruction meta) with lock-free OpenMP C3 build.

#include "verifier.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace dense_pool {

using santa2026::Instruction;
using santa2026::int128_t;

inline constexpr uint32_t kMetaTagMask = 3u << 30;
inline constexpr uint32_t kMetaTagSmall = 0u << 30;
inline constexpr uint32_t kMetaTagC3Chain = 1u << 30;
inline constexpr uint32_t kMetaTagC3Tree = 2u << 30;
inline constexpr uint32_t kMetaInvalid = 0xFFFFFFFFu;

inline constexpr uint32_t kMaxSmallNodes = 1048575u;  // 20-bit index in C3_chain
inline constexpr uint32_t kMaxC1Nodes = 8191u;        // 13-bit index in C3_tree
inline constexpr int kMaxPoolRegs = 60;               // 6-bit index in C3_chain

// Opcode encoding for C3_chain (a = c2, b = p) and C3_tree (a = c1_a, b = c1_b):
// 0: a + b, 1: a - b, 2: b - a, 3: a * b, 4: a / b, 5: b / a
inline constexpr uint32_t kOpAdd = 0;
inline constexpr uint32_t kOpSubAB = 1;
inline constexpr uint32_t kOpSubBA = 2;
inline constexpr uint32_t kOpMul = 3;
inline constexpr uint32_t kOpDivAB = 4;
inline constexpr uint32_t kOpDivBA = 5;

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline int bit_width_u64(int64_t v) noexcept {
    if (v <= 0) return 0;
    return static_cast<int>(std::bit_width(static_cast<uint64_t>(v)));
}

inline bool safe_add(int64_t a, int64_t b, int64_t limit, int64_t& out) noexcept {
    const int128_t s = static_cast<int128_t>(a) + static_cast<int128_t>(b);
    if (s < 1 || s > static_cast<int128_t>(limit)) return false;
    out = static_cast<int64_t>(s);
    return true;
}

inline bool safe_mul(int64_t a, int64_t b, int64_t limit, int64_t& out) noexcept {
    const int128_t p = static_cast<int128_t>(a) * static_cast<int128_t>(b);
    if (p < 1 || p > static_cast<int128_t>(limit)) return false;
    out = static_cast<int64_t>(p);
    return true;
}

inline bool safe_sub(int64_t a, int64_t b, int64_t& out) noexcept {
    if (a <= b) return false;
    out = a - b;
    return true;
}

inline bool safe_div_nontrivial(int64_t a, int64_t b, int64_t& out) noexcept {
    if (b <= 1 || a <= b || (a % b) != 0) return false;
    out = a / b;
    return true;
}

struct SmallNode {
    int64_t val = 0;
    uint32_t left = 0;
    uint32_t right = 0;
    uint8_t cost = 0;  // 0, 1, or 2
    char op = '+';
    uint8_t reg = 0;   // physical register index (valid when cost == 0)
};

struct LookupResult {
    bool found = false;
    uint8_t cost = 255;
    uint32_t meta = kMetaInvalid;
};

class ExactC3Table {
public:
    int64_t value_limit = 0;
    int64_t c3_max_val = 0;
    int pool_size = 0;
    std::vector<int64_t> pool_vals;
    std::vector<int> pool_regs;

    // small_nodes[0 .. pool_size-1]        : C0
    // small_nodes[pool_size .. c1_end-1]   : C1
    // small_nodes[c1_end .. c2_end-1]      : C2
    std::vector<SmallNode> small_nodes;
    uint32_t c1_begin = 0;
    uint32_t c1_end = 0;
    uint32_t c2_begin = 0;
    uint32_t c2_end = 0;

    std::size_t table_cap = 0;
    std::size_t table_mask = 0;
    std::size_t total_entries = 0;
    std::size_t c3_entries = 0;

    std::vector<uint64_t> keys;
    std::vector<uint32_t> meta;

    void allocate(int table_bits) {
        if (table_bits < 16) table_bits = 16;
        if (table_bits > 28) table_bits = 28;
        const std::size_t want_cap = std::size_t{1} << static_cast<unsigned>(table_bits);
        if (table_cap != want_cap) {
            table_cap = want_cap;
            table_mask = table_cap - 1;
            keys.assign(table_cap, 0ULL);
            meta.assign(table_cap, 0u);
        }
    }

    void clear_table() {
        if (!keys.empty()) {
            std::memset(keys.data(), 0, keys.size() * sizeof(uint64_t));
        }
        small_nodes.clear();
        c1_begin = c1_end = c2_begin = c2_end = 0;
        total_entries = 0;
        c3_entries = 0;
    }

    bool insert_serial(int64_t val, uint32_t m) noexcept {
        if (val < 1 || val > value_limit) return false;
        const uint64_t k = static_cast<uint64_t>(val);
        std::size_t slot = static_cast<std::size_t>(splitmix64(k)) & table_mask;
        for (std::size_t probe = 0; probe < 1024; ++probe) {
            const uint64_t cur = keys[slot];
            if (cur == k) return false;
            if (cur == 0ULL) {
                keys[slot] = k;
                meta[slot] = m;
                ++total_entries;
                return true;
            }
            slot = (slot + 1) & table_mask;
        }
        return false;
    }

    // Lock-free C3 insertion: only the thread winning CAS(0 -> k) writes meta[slot].
    bool insert_c3_atomic(int64_t val, uint32_t m, std::atomic<std::size_t>& inserted_c3,
                          std::size_t max_c3_allowed) noexcept {
        if (val < 1 || val > value_limit) return false;
        if (inserted_c3.load(std::memory_order_relaxed) >= max_c3_allowed) return false;
        const uint64_t k = static_cast<uint64_t>(val);
        std::size_t slot = static_cast<std::size_t>(splitmix64(k)) & table_mask;
        for (std::size_t probe = 0; probe < 64; ++probe) {
            std::atomic_ref<uint64_t> cell(keys[slot]);
            uint64_t cur = cell.load(std::memory_order_relaxed);
            if (cur == k) return false;
            if (cur == 0ULL) {
                if (cell.compare_exchange_strong(cur, k, std::memory_order_relaxed,
                                                 std::memory_order_relaxed)) {
                    meta[slot] = m;
                    inserted_c3.fetch_add(1, std::memory_order_relaxed);
                    return true;
                }
                if (cur == k) return false;
            }
            slot = (slot + 1) & table_mask;
        }
        return false;
    }

    LookupResult find(int64_t val) const noexcept {
        LookupResult res;
        if (val < 1 || val > value_limit || table_cap == 0) return res;
        const uint64_t k = static_cast<uint64_t>(val);
        std::size_t slot = static_cast<std::size_t>(splitmix64(k)) & table_mask;
        while (true) {
            const uint64_t cur = keys[slot];
            if (cur == k) {
                const uint32_t m = meta[slot];
                res.found = true;
                res.meta = m;
                res.cost = cost_of_meta(m);
                return res;
            }
            if (cur == 0ULL) return res;
            slot = (slot + 1) & table_mask;
        }
    }

    uint8_t cost_of_meta(uint32_t m) const noexcept {
        const uint32_t tag = m & kMetaTagMask;
        if (tag == kMetaTagSmall) {
            return small_nodes[m & 0x3FFFFFFFu].cost;
        }
        return 3;
    }

    // How many scratch registers are needed to evaluate `m` (0 for C0, 1 for C1/C2/C3_chain, 2 for C3_tree).
    int scratch_width_of_meta(uint32_t m) const noexcept {
        const uint32_t tag = m & kMetaTagMask;
        if (tag == kMetaTagSmall) {
            return small_nodes[m & 0x3FFFFFFFu].cost == 0 ? 0 : 1;
        }
        if (tag == kMetaTagC3Chain) return 1;
        return 2;  // C3_tree
    }

    void build(const std::vector<int64_t>& p_vals,
               const std::vector<int>& p_regs,
               int64_t limit,
               int table_bits,
               bool build_c3 = true,
               bool build_c3_tree = true,
               int64_t c3_cap_val = 0) {
        allocate(table_bits);
        clear_table();
        value_limit = limit;
        c3_max_val = (c3_cap_val > 0 && c3_cap_val < limit) ? c3_cap_val : limit;
        pool_vals = p_vals;
        pool_regs = p_regs;
        pool_size = static_cast<int>(p_vals.size());
        if (pool_size > kMaxPoolRegs) pool_size = kMaxPoolRegs;

        small_nodes.reserve(600000);

        // C0
        for (int i = 0; i < pool_size; ++i) {
            const uint32_t idx = static_cast<uint32_t>(small_nodes.size());
            SmallNode n;
            n.val = pool_vals[static_cast<std::size_t>(i)];
            n.cost = 0;
            n.reg = static_cast<uint8_t>(pool_regs[static_cast<std::size_t>(i)]);
            small_nodes.push_back(n);
            insert_serial(n.val, kMetaTagSmall | idx);
        }

        // C1
        c1_begin = static_cast<uint32_t>(small_nodes.size());
        auto try_add_small = [&](int64_t v, char op, uint32_t l, uint32_t r, uint8_t cost,
                                 uint32_t max_count) {
            if (small_nodes.size() >= max_count) return;
            const uint32_t idx = static_cast<uint32_t>(small_nodes.size());
            if (insert_serial(v, kMetaTagSmall | idx)) {
                SmallNode n;
                n.val = v;
                n.left = l;
                n.right = r;
                n.cost = cost;
                n.op = op;
                small_nodes.push_back(n);
            }
        };

        const uint32_t c1_cap = c1_begin + kMaxC1Nodes;
        for (int i = 0; i < pool_size; ++i) {
            const int64_t a = pool_vals[static_cast<std::size_t>(i)];
            // Self-ops: a + a, a * a, and a / a = 1
            int64_t v = 0;
            if (safe_add(a, a, value_limit, v)) {
                try_add_small(v, '+', static_cast<uint32_t>(i), static_cast<uint32_t>(i), 1, c1_cap);
            }
            if (safe_mul(a, a, value_limit, v)) {
                try_add_small(v, '*', static_cast<uint32_t>(i), static_cast<uint32_t>(i), 1, c1_cap);
            }
            try_add_small(1, '/', static_cast<uint32_t>(i), static_cast<uint32_t>(i), 1, c1_cap);

            for (int j = i + 1; j < pool_size; ++j) {
                const int64_t b = pool_vals[static_cast<std::size_t>(j)];
                const uint32_t ui = static_cast<uint32_t>(i);
                const uint32_t uj = static_cast<uint32_t>(j);
                if (safe_add(a, b, value_limit, v)) try_add_small(v, '+', ui, uj, 1, c1_cap);
                if (safe_mul(a, b, value_limit, v)) try_add_small(v, '*', ui, uj, 1, c1_cap);
                if (safe_sub(a, b, v)) try_add_small(v, '-', ui, uj, 1, c1_cap);
                if (safe_sub(b, a, v)) try_add_small(v, '-', uj, ui, 1, c1_cap);
                if (safe_div_nontrivial(a, b, v)) try_add_small(v, '/', ui, uj, 1, c1_cap);
                if (safe_div_nontrivial(b, a, v)) try_add_small(v, '/', uj, ui, 1, c1_cap);
            }
        }
        c1_end = static_cast<uint32_t>(small_nodes.size());

        // C2: c1 op p (or p op c1) PLUS c1+c1 and c1*c1 (cost == 2, 1 scratch reg!)
        c2_begin = c1_end;
        const uint32_t c2_cap = std::min<uint32_t>(
            kMaxSmallNodes,
            static_cast<uint32_t>(std::min<std::size_t>(table_cap / 4, kMaxSmallNodes)));
        for (uint32_t ci = c1_begin; ci < c1_end && small_nodes.size() < c2_cap; ++ci) {
            const int64_t a = small_nodes[ci].val;
            int64_t v = 0;
            if (safe_add(a, a, value_limit, v)) try_add_small(v, '+', ci, ci, 2, c2_cap);
            if (safe_mul(a, a, value_limit, v)) try_add_small(v, '*', ci, ci, 2, c2_cap);
            for (int pj = 0; pj < pool_size; ++pj) {
                const int64_t b = pool_vals[static_cast<std::size_t>(pj)];
                const uint32_t up = static_cast<uint32_t>(pj);
                if (safe_add(a, b, value_limit, v)) try_add_small(v, '+', ci, up, 2, c2_cap);
                if (safe_mul(a, b, value_limit, v)) try_add_small(v, '*', ci, up, 2, c2_cap);
                if (safe_sub(a, b, v)) try_add_small(v, '-', ci, up, 2, c2_cap);
                if (safe_sub(b, a, v)) try_add_small(v, '-', up, ci, 2, c2_cap);
                if (safe_div_nontrivial(a, b, v)) try_add_small(v, '/', ci, up, 2, c2_cap);
                if (safe_div_nontrivial(b, a, v)) try_add_small(v, '/', up, ci, 2, c2_cap);
            }
        }
        c2_end = static_cast<uint32_t>(small_nodes.size());

        if (!build_c3) return;

        // C3: parallel lock-free insert up to 58% total table load factor.
        // Insert high-entropy 4-operand C3_tree FIRST (up to 30% of budget),
        // then shuffle C2 order before C3_chain so ALL bit-scales enter uniformly!
        const std::size_t max_total = (table_cap * 58) / 100;
        if (total_entries >= max_total) return;
        const std::size_t max_c3 = max_total - total_entries;
        std::atomic<std::size_t> inserted_c3{0};

        // 1) C3_tree FIRST: c1_a op c1_b with ia < ib strictly (cost == 3, 2 scratch regs)
        if (build_c3_tree) {
            const std::size_t max_tree = (max_c3 * 35) / 100;
            const int n_c1 = static_cast<int>(c1_end - c1_begin);
            std::vector<int> c1_order(static_cast<std::size_t>(n_c1));
            for (int i = 0; i < n_c1; ++i) c1_order[static_cast<std::size_t>(i)] = i;
            for (int i = n_c1 - 1; i > 0; --i) {
                const int j = static_cast<int>(
                    splitmix64(static_cast<uint64_t>(i) ^ 0x12345678ULL) % static_cast<uint64_t>(i + 1));
                std::swap(c1_order[static_cast<std::size_t>(i)], c1_order[static_cast<std::size_t>(j)]);
            }
            #pragma omp parallel for schedule(dynamic, 16)
            for (int oi = 0; oi < n_c1; ++oi) {
                if (inserted_c3.load(std::memory_order_relaxed) >= max_tree) continue;
                const int ia = c1_order[static_cast<std::size_t>(oi)];
                const int64_t a = small_nodes[c1_begin + static_cast<uint32_t>(ia)].val;
                for (int ib = ia + 1; ib < n_c1; ++ib) {
                    const int64_t b = small_nodes[c1_begin + static_cast<uint32_t>(ib)].val;
                    const uint32_t base_m =
                        kMetaTagC3Tree |
                        (static_cast<uint32_t>(ib) << 13) |
                        static_cast<uint32_t>(ia);
                    int64_t v = 0;
                    if (safe_add(a, b, c3_max_val, v)) {
                        insert_c3_atomic(v, base_m | (kOpAdd << 26), inserted_c3, max_tree);
                    }
                    if (safe_mul(a, b, c3_max_val, v)) {
                        insert_c3_atomic(v, base_m | (kOpMul << 26), inserted_c3, max_tree);
                    }
                    if (safe_sub(a, b, v) && v <= c3_max_val) {
                        insert_c3_atomic(v, base_m | (kOpSubAB << 26), inserted_c3, max_tree);
                    }
                    if (safe_sub(b, a, v) && v <= c3_max_val) {
                        insert_c3_atomic(v, base_m | (kOpSubBA << 26), inserted_c3, max_tree);
                    }
                    if (safe_div_nontrivial(a, b, v) && v <= c3_max_val) {
                        insert_c3_atomic(v, base_m | (kOpDivAB << 26), inserted_c3, max_tree);
                    }
                    if (safe_div_nontrivial(b, a, v) && v <= c3_max_val) {
                        insert_c3_atomic(v, base_m | (kOpDivBA << 26), inserted_c3, max_tree);
                    }
                }
            }
        }

        // 2) C3_chain in shuffled C2 order: c2 op p (1 scratch reg, concentrated in [1, c3_max_val]!)
        const int n_c2 = static_cast<int>(c2_end - c2_begin);
        std::vector<uint32_t> c2_order(static_cast<std::size_t>(n_c2));
        for (int i = 0; i < n_c2; ++i) {
            c2_order[static_cast<std::size_t>(i)] = c2_begin + static_cast<uint32_t>(i);
        }
        for (int i = n_c2 - 1; i > 0; --i) {
            const int j = static_cast<int>(
                splitmix64(static_cast<uint64_t>(i) ^ 0x9e3779b9ULL) % static_cast<uint64_t>(i + 1));
            std::swap(c2_order[static_cast<std::size_t>(i)], c2_order[static_cast<std::size_t>(j)]);
        }
        #pragma omp parallel for schedule(dynamic, 64)
        for (int idx = 0; idx < n_c2; ++idx) {
            if (inserted_c3.load(std::memory_order_relaxed) >= max_c3) continue;
            const uint32_t ci = c2_order[static_cast<std::size_t>(idx)];
            const int64_t a = small_nodes[ci].val;
            for (int pj = 0; pj < pool_size; ++pj) {
                const int64_t b = pool_vals[static_cast<std::size_t>(pj)];
                const uint32_t base_m =
                    kMetaTagC3Chain | (static_cast<uint32_t>(pj) << 20) | ci;
                int64_t v = 0;
                if (safe_add(a, b, c3_max_val, v)) {
                    insert_c3_atomic(v, base_m | (kOpAdd << 26), inserted_c3, max_c3);
                }
                if (safe_sub(a, b, v) && v <= c3_max_val) {
                    insert_c3_atomic(v, base_m | (kOpSubAB << 26), inserted_c3, max_c3);
                }
                if (safe_sub(b, a, v) && v <= c3_max_val) {
                    insert_c3_atomic(v, base_m | (kOpSubBA << 26), inserted_c3, max_c3);
                }
                if (safe_mul(a, b, c3_max_val, v)) {
                    insert_c3_atomic(v, base_m | (kOpMul << 26), inserted_c3, max_c3);
                }
                if (safe_div_nontrivial(a, b, v) && v <= c3_max_val) {
                    insert_c3_atomic(v, base_m | (kOpDivAB << 26), inserted_c3, max_c3);
                }
                if (safe_div_nontrivial(b, a, v) && v <= c3_max_val) {
                    insert_c3_atomic(v, base_m | (kOpDivBA << 26), inserted_c3, max_c3);
                }
            }
        }

        c3_entries = inserted_c3.load(std::memory_order_relaxed);
        total_entries += c3_entries;
    }

    // Emit instructions for small_nodes[idx], using tmp_reg for intermediate C1 and dst_reg ONLY on the final op.
    int emit_small(uint32_t idx, int tmp_reg, int dst_reg, std::vector<Instruction>& out) const {
        const SmallNode& n = small_nodes[idx];
        if (n.cost == 0) return static_cast<int>(n.reg);
        if (n.cost == 1) {
            const int rl = static_cast<int>(small_nodes[n.left].reg);
            const int rr = static_cast<int>(small_nodes[n.right].reg);
            out.push_back(Instruction{n.op, rl, rr, dst_reg});
            return dst_reg;
        }
        // cost == 2: either c1 op c1 (same child) or c1 op c0 / c0 op c1
        if (n.left == n.right && small_nodes[n.left].cost == 1) {
            const int r = emit_small(n.left, tmp_reg, tmp_reg, out);
            out.push_back(Instruction{n.op, r, r, dst_reg});
        } else if (small_nodes[n.left].cost == 1) {
            const int rl = emit_small(n.left, tmp_reg, tmp_reg, out);
            const int rr = static_cast<int>(small_nodes[n.right].reg);
            out.push_back(Instruction{n.op, rl, rr, dst_reg});
        } else {
            const int rr = emit_small(n.right, tmp_reg, tmp_reg, out);
            const int rl = static_cast<int>(small_nodes[n.left].reg);
            out.push_back(Instruction{n.op, rl, rr, dst_reg});
        }
        return dst_reg;
    }

    static void emit_opcode(uint32_t opcode, int ra, int rb, int dst,
                            std::vector<Instruction>& out) {
        switch (opcode) {
            case kOpAdd:   out.push_back(Instruction{'+', ra, rb, dst}); break;
            case kOpSubAB: out.push_back(Instruction{'-', ra, rb, dst}); break;
            case kOpSubBA: out.push_back(Instruction{'-', rb, ra, dst}); break;
            case kOpMul:   out.push_back(Instruction{'*', ra, rb, dst}); break;
            case kOpDivAB: out.push_back(Instruction{'/', ra, rb, dst}); break;
            case kOpDivBA: out.push_back(Instruction{'/', rb, ra, dst}); break;
            default: break;
        }
    }

    // Emit instructions for any table meta into scratch[s_off] (or final_dst if >= 0 and cost > 0).
    // Uses scratch[s_off] (and scratch[s_off+1] if C3_tree). Returns register holding the value.
    int emit_meta(uint32_t m,
                  const std::vector<int>& scratch,
                  int s_off,
                  int final_dst,
                  std::vector<Instruction>& out) const {
        const uint32_t tag = m & kMetaTagMask;
        if (tag == kMetaTagSmall) {
            const uint32_t idx = m & 0x3FFFFFFFu;
            if (small_nodes[idx].cost == 0) {
                return static_cast<int>(small_nodes[idx].reg);
            }
            const int tmp = scratch[static_cast<std::size_t>(s_off)];
            const int dst = (final_dst >= 0) ? final_dst : tmp;
            return emit_small(idx, tmp, dst, out);
        }
        if (tag == kMetaTagC3Chain) {
            const uint32_t c2_idx = m & 0xFFFFFu;
            const uint32_t p_idx = (m >> 20) & 0x3Fu;
            const uint32_t opcode = (m >> 26) & 0xFu;
            const int tmp = scratch[static_cast<std::size_t>(s_off)];
            const int dst = (final_dst >= 0) ? final_dst : tmp;
            const int r_c2 = emit_small(c2_idx, tmp, tmp, out);
            const int r_p = static_cast<int>(small_nodes[p_idx].reg);
            emit_opcode(opcode, r_c2, r_p, dst, out);
            return dst;
        }
        // kMetaTagC3Tree
        const uint32_t ia = m & 0x1FFFu;
        const uint32_t ib = (m >> 13) & 0x1FFFu;
        const uint32_t opcode = (m >> 26) & 0xFu;
        const int s0 = scratch[static_cast<std::size_t>(s_off)];
        const int dst = (final_dst >= 0) ? final_dst : s0;
        if (ia == ib) {
            const int ra = emit_small(c1_begin + ia, s0, s0, out);
            emit_opcode(opcode, ra, ra, dst, out);
            return dst;
        }
        const int s1 = scratch[static_cast<std::size_t>(s_off + 1)];
        const int ra = emit_small(c1_begin + ia, s0, s0, out);
        const int rb = emit_small(c1_begin + ib, s1, s1, out);
        emit_opcode(opcode, ra, rb, dst, out);
        return dst;
    }

    // Collect pool indices and C1 node indices used by `m` (for Arm B hub extraction & utility scoring).
    void collect_usage(uint32_t m,
                       std::vector<int>& pool_hits,
                       std::vector<uint32_t>& c1_indices_out) const {
        auto visit_small = [&](auto&& self, uint32_t idx) -> void {
            const SmallNode& n = small_nodes[idx];
            if (n.cost == 0) {
                if (idx < pool_hits.size()) ++pool_hits[idx];
                return;
            }
            if (n.cost == 1) {
                c1_indices_out.push_back(idx);
            }
            self(self, n.left);
            if (n.right != n.left) self(self, n.right);
        };
        const uint32_t tag = m & kMetaTagMask;
        if (tag == kMetaTagSmall) {
            visit_small(visit_small, m & 0x3FFFFFFFu);
        } else if (tag == kMetaTagC3Chain) {
            const uint32_t c2_idx = m & 0xFFFFFu;
            const uint32_t p_idx = (m >> 20) & 0x3Fu;
            visit_small(visit_small, c2_idx);
            if (p_idx < pool_hits.size()) ++pool_hits[p_idx];
        } else if (tag == kMetaTagC3Tree) {
            const uint32_t ia = m & 0x1FFFu;
            const uint32_t ib = (m >> 13) & 0x1FFFu;
            visit_small(visit_small, c1_begin + ia);
            if (ib != ia) visit_small(visit_small, c1_begin + ib);
        }
    }
};

}  // namespace dense_pool
