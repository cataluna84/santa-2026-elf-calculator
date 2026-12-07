#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "math_utils.hpp"
#include "value_pool.hpp"
#include "steiner_mult.hpp"
#include "shared_solver.hpp"

namespace struct_solver {

// ============================================================================
// Fast Open-Addressed Hash Tables for u64 (Zero Pointer Chasing, ~3ns Lookup)
// ============================================================================
struct FlatU64Set {
    std::vector<u64> keys;
    size_t mask = 0;
    size_t count_ = 0;

    static inline size_t hash_u64(u64 x) noexcept {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return static_cast<size_t>(x);
    }

    void init(size_t expected) {
        size_t cap = 64;
        while (cap < expected * 2 + 16) cap <<= 1;
        keys.assign(cap, 0);
        mask = cap - 1;
        count_ = 0;
    }

    void grow() {
        std::vector<u64> old = std::move(keys);
        size_t cap = std::max<size_t>(64, old.size() * 2);
        keys.assign(cap, 0);
        mask = cap - 1;
        count_ = 0;
        for (u64 k : old) {
            if (k != 0) insert(k);
        }
    }

    bool insert(u64 k) {
        if (k == 0) return false;
        if (keys.empty() || (count_ + 1) * 10 >= keys.size() * 6) grow();
        size_t idx = hash_u64(k) & mask;
        while (true) {
            u64 cur = keys[idx];
            if (cur == 0) {
                keys[idx] = k;
                ++count_;
                return true;
            }
            if (cur == k) return false;
            idx = (idx + 1) & mask;
        }
    }

    inline bool contains(u64 k) const noexcept {
        if (k == 0 || keys.empty()) return false;
        size_t idx = hash_u64(k) & mask;
        while (true) {
            u64 cur = keys[idx];
            if (cur == k) return true;
            if (cur == 0) return false;
            idx = (idx + 1) & mask;
        }
    }
};

struct Off1Recipe {
    u64 a = 0;
    u64 b = 0;
    char op = '+';  // '+', '-', '*', '/'
};

struct FlatOff1Map {
    struct Slot {
        u64 key = 0;
        Off1Recipe val;
    };
    std::vector<Slot> slots;
    size_t mask = 0;
    size_t count_ = 0;

    void init(size_t expected) {
        size_t cap = 128;
        while (cap < expected * 2 + 32) cap <<= 1;
        slots.assign(cap, Slot{});
        mask = cap - 1;
        count_ = 0;
    }

    void grow() {
        std::vector<Slot> old = std::move(slots);
        size_t cap = std::max<size_t>(128, old.size() * 2);
        slots.assign(cap, Slot{});
        mask = cap - 1;
        count_ = 0;
        for (const auto& s : old) {
            if (s.key != 0) insert_if_absent(s.key, s.val);
        }
    }

    bool insert_if_absent(u64 k, const Off1Recipe& r) {
        if (k == 0) return false;
        if (slots.empty() || (count_ + 1) * 10 >= slots.size() * 6) grow();
        size_t idx = FlatU64Set::hash_u64(k) & mask;
        while (true) {
            u64 cur = slots[idx].key;
            if (cur == 0) {
                slots[idx].key = k;
                slots[idx].val = r;
                ++count_;
                return true;
            }
            if (cur == k) return false;
            idx = (idx + 1) & mask;
        }
    }

    inline const Off1Recipe* find(u64 k) const noexcept {
        if (k == 0 || slots.empty()) return nullptr;
        size_t idx = FlatU64Set::hash_u64(k) & mask;
        while (true) {
            u64 cur = slots[idx].key;
            if (cur == k) return &slots[idx].val;
            if (cur == 0) return nullptr;
            idx = (idx + 1) & mask;
        }
    }
};

struct DirectHit {
    int cost = 99;
    u64 a = 0;
    u64 b = 0;
    char op = 0;  // 0: direct free_set/off1; '+', '-', 'r' (b-a), '*', '/'
};

// ============================================================================
// Backwards Bank-Beam Synthesizer (Register-Bounded, Ceiling-Safe, 3-op MitM)
// ============================================================================
struct BankContext {
    u64 limit = 0;
    std::vector<u64> bank;           // sorted ascending, unique core values
    std::vector<u64> big_divs;       // sorted descending, bank values >= 8
    std::vector<u64> small_shifts;   // sorted ascending, bank values <= 8192
    std::vector<u64> live_anchors;   // dynamically added anchors (strictly capped!)
    std::vector<u64> off1_vals;      // ALL keys in off1 (for 3-op MitM u +- v / u * v!)
    std::vector<u64> off1_divs;      // sorted off1 divisors for MitM cur = q*m +- r

    FlatU64Set free_set;             // bank U live_anchors U promoted_off1 (cost 0!)
    FlatOff1Map off1;                // 1-op closure of core bank (cost 1 if not in free_set!)
    size_t promoted_cnt = 0;
    size_t max_promoted_cap = 6;
    u64 max_off1_val = 0;
    u64 max_bank_val = 1;
    u64 max_direct2_cap = 0;

    static std::vector<u64> select_core_subset(const std::vector<u64>& cur_bank, size_t target_sz) {
        if (cur_bank.size() <= target_sz) return cur_bank;
        // Priority order for micro-core bank: maximizes Off1(B) coverage per register!
        static constexpr u64 kCorePrio[] = {
            1, 2, 3, 4, 8, 16, 64, 256, 1024, 4096, 6, 5, 10, 12, 32, 16384,
            7, 9, 24, 48, 128, 512, 65536, 262144, 2048, 8192
        };
        std::unordered_set<u64> avail(cur_bank.begin(), cur_bank.end());
        std::vector<u64> out;
        out.reserve(target_sz);
        std::unordered_set<u64> picked;
        for (u64 v : kCorePrio) {
            if (out.size() >= target_sz) break;
            if (avail.count(v) && picked.insert(v).second) out.push_back(v);
        }
        for (u64 v : cur_bank) {
            if (out.size() >= target_sz) break;
            if (picked.insert(v).second) out.push_back(v);
        }
        return out;
    }

    void retire_to_core(const std::vector<u64>& core_subset, size_t new_max_promoted = 0) {
        build(core_subset, limit, new_max_promoted);
    }

    void build(const std::vector<u64>& core_vals, u64 value_limit, size_t max_promoted = 6) {
        limit = value_limit;
        max_promoted_cap = max_promoted;
        bank.clear();
        live_anchors.clear();
        off1_vals.clear();
        off1_divs.clear();
        promoted_cnt = 0;
        max_off1_val = 0;
        max_bank_val = 1;
        max_direct2_cap = 0;

        free_set.init(core_vals.size() * 2 + 64);
        for (u64 v : core_vals) {
            if (v >= 1 && v <= limit && free_set.insert(v)) {
                bank.push_back(v);
            }
        }
        std::sort(bank.begin(), bank.end());

        big_divs.clear();
        small_shifts.clear();
        for (u64 v : bank) {
            if (v >= 8) big_divs.push_back(v);
            if (v <= 8192) small_shifts.push_back(v);
        }
        std::sort(big_divs.rbegin(), big_divs.rend());

        const size_t nb = bank.size();
        off1.init(nb * nb * 2 + 64);

        auto reg_off1 = [&](u64 res, u64 a, u64 b, char op) {
            if (res == 0 || res > limit || free_set.contains(res)) return;
            if (off1.insert_if_absent(res, Off1Recipe{a, b, op})) {
                off1_vals.push_back(res);
                if (res >= 64 && res <= 100000000ULL) {
                    off1_divs.push_back(res);
                }
            }
        };

        for (size_t i = 0; i < nb; ++i) {
            u64 a = bank[i];
            for (size_t j = i; j < nb; ++j) {
                u64 b = bank[j];
                u64 r = 0;
                if (safe_add(a, b, limit, r)) reg_off1(r, a, b, '+');
                if (b > a && safe_sub(b, a, limit, r)) reg_off1(r, b, a, '-');
                if (safe_mul(a, b, limit, r)) reg_off1(r, a, b, '*');
                if (a > 0 && b % a == 0 && safe_div(b, a, limit, r)) reg_off1(r, b, a, '/');
            }
        }
        std::sort(off1_vals.begin(), off1_vals.end());
        std::sort(off1_divs.rbegin(), off1_divs.rend());
        max_bank_val = bank.empty() ? 1 : bank.back();
        max_off1_val = off1_vals.empty() ? max_bank_val : off1_vals.back();
        u128 cap128 = static_cast<u128>(max_off1_val) * max_bank_val;
        max_direct2_cap = (cap128 > limit) ? limit : static_cast<u64>(cap128);
        if (off1_divs.size() > 300) {
            std::vector<u64> sampled;
            sampled.reserve(300);
            for (size_t i = 0; i < 100; ++i) sampled.push_back(off1_divs[i]);
            size_t rem = off1_divs.size() - 100;
            for (size_t i = 0; i < 200; ++i) {
                sampled.push_back(off1_divs[100 + (i * rem) / 200]);
            }
            off1_divs = std::move(sampled);
        }
    }

    void add_live_anchor(u64 v, size_t max_anchors) {
        if (v == 0 || v > limit || live_anchors.size() >= max_anchors) return;
        if (free_set.contains(v)) return;
        free_set.insert(v);
        live_anchors.push_back(v);
    }

    void promote_emitted_off1(u64 v) {
        if (v == 0 || v > limit || promoted_cnt >= max_promoted_cap) return;
        if (!free_set.contains(v) && off1.find(v) != nullptr) {
            free_set.insert(v);
            ++promoted_cnt;
        }
    }

    // Ultra-fast 0/1/2-op terminal check (~0.08us)
    DirectHit direct_cost_2(u64 x) const noexcept {
        if (free_set.contains(x)) return DirectHit{0, 0, 0, 0};
        if (off1.find(x) != nullptr) return DirectHit{1, 0, 0, 0};

        for (u64 a : live_anchors) {
            if (a == x) return DirectHit{0, 0, 0, 0};
            u64 diff = (x > a) ? (x - a) : (a - x);
            if (free_set.contains(diff)) {
                return DirectHit{1, a, diff, (x > a) ? '+' : '-'};
            }
            if (a > 1 && x % a == 0 && free_set.contains(x / a)) {
                return DirectHit{1, a, x / a, '*'};
            }
            if (x > 0 && a % x == 0 && free_set.contains(a / x)) {
                return DirectHit{1, a, a / x, '/'};
            }
        }

        if (x <= max_direct2_cap) {
            const bool can_add_o1 = (x <= max_off1_val + max_bank_val);
            for (u64 b : bank) {
                if (can_add_o1) {
                    u64 u = 0;
                    if (safe_add(x, b, limit, u) && off1.find(u) != nullptr) {
                        return DirectHit{2, u, b, '-'};  // x = u - b
                    }
                    if (safe_sub(x, b, limit, u) && off1.find(u) != nullptr) {
                        return DirectHit{2, u, b, '+'};  // x = u + b
                    }
                    if (b > x && safe_sub(b, x, limit, u) && off1.find(u) != nullptr) {
                        return DirectHit{2, u, b, 'r'};  // x = b - u
                    }
                }
                if (b > 1 && x % b == 0 && off1.find(x / b) != nullptr) {
                    return DirectHit{2, x / b, b, '*'};
                }
                if (x <= max_off1_val) {
                    u128 p = static_cast<u128>(x) * b;
                    if (b > 1 && p <= max_off1_val && p <= limit && off1.find(static_cast<u64>(p)) != nullptr) {
                        return DirectHit{2, static_cast<u64>(p), b, '/'};
                    }
                }
            }
        }
        for (u64 a : live_anchors) {
            u64 diff = (x > a) ? (x - a) : (a - x);
            if (diff > 0 && diff <= max_off1_val && off1.find(diff) != nullptr) {
                return DirectHit{2, diff, a, (x > a) ? '+' : 'r'};
            }
        }
        return DirectHit{99, 0, 0, 0};
    }

    // 3-op Meet-in-the-Middle terminal check: x = u +- v, u * v, v / u for u, v in Off1(B)!
    // Covers ~45% of all 20-bit integers and exact Off1*Off1 products up to 10^14 in ~1.5us!
    DirectHit direct_cost_3(u64 x) const noexcept {
        DirectHit best = direct_cost_2(x);
        if (best.cost <= 2) return best;

        // Only scan off1_vals for u +- v if x <= 2 * max_off1_val (overflow-safe)
        if (static_cast<u128>(x) <= static_cast<u128>(max_off1_val) * 2) {
            for (u64 u : off1_vals) {
                int cu = free_set.contains(u) ? 0 : 1;
                if (u < x) {
                    u64 v = x - u;
                    if (v >= u && v <= max_off1_val && off1.find(v) != nullptr) {
                        int c = cu + (free_set.contains(v) ? 0 : 1) + 1;
                        if (c < best.cost) {
                            best = DirectHit{c, u, v, '+'};
                            if (c <= 2) return best;
                        }
                    }
                } else if (u > x) {
                    u64 v = u - x;
                    if (v <= max_off1_val && off1.find(v) != nullptr) {
                        int c = cu + (free_set.contains(v) ? 0 : 1) + 1;
                        if (c < best.cost) {
                            best = DirectHit{c, u, v, '-'};
                            if (c <= 2) return best;
                        }
                    }
                }
                u64 vsum = 0;
                if (safe_add(x, u, limit, vsum) && vsum <= max_off1_val && off1.find(vsum) != nullptr) {
                    int c = cu + (free_set.contains(vsum) ? 0 : 1) + 1;
                    if (c < best.cost) {
                        best = DirectHit{c, vsum, u, '-'};  // x = vsum - u
                        if (c <= 2) return best;
                    }
                }
            }
        }
        // Separate tight sqrt-bounded product check (avoids 64-bit div on huge x!)
        if (x <= 1000000000ULL) {
            u64 sx = isqrt_u64(x);
            for (u64 u : off1_vals) {
                if (u > sx) break;
                if (u >= 2 && x % u == 0) {
                    u64 v = x / u;
                    if (off1.find(v) != nullptr) {
                        int c = (free_set.contains(u) ? 0 : 1) + (free_set.contains(v) ? 0 : 1) + 1;
                        if (c < best.cost) {
                            best = DirectHit{c, u, v, '*'};
                            if (c <= 2) return best;
                        }
                    }
                }
            }
        }
        return best;
    }

    void emit_bank_or_off1(ValuePool& pool, u64 v) const {
        if (pool.has(v)) return;
        const Off1Recipe* rec = off1.find(v);
        if (rec != nullptr) {
            if (rec->op == '+') pool.emit_add(rec->a, rec->b);
            else if (rec->op == '-') pool.emit_sub(rec->a, rec->b);
            else if (rec->op == '*') pool.emit_mul(rec->a, rec->b);
            else if (rec->op == '/') pool.emit_div(rec->a, rec->b);
        }
    }

    void emit_direct(ValuePool& pool, u64 target, const DirectHit& h) {
        if (pool.has(target) || h.cost == 0) return;
        if (h.op == 0) {
            emit_bank_or_off1(pool, target);
            promote_emitted_off1(target);
            return;
        }
        if (h.a > 0 && !pool.has(h.a)) {
            emit_bank_or_off1(pool, h.a);
            promote_emitted_off1(h.a);
        }
        if (h.b > 0 && !pool.has(h.b)) {
            emit_bank_or_off1(pool, h.b);
            promote_emitted_off1(h.b);
        }
        if (h.op == '+') pool.emit_add(h.a, h.b);
        else if (h.op == '-') pool.emit_sub(h.a, h.b);
        else if (h.op == 'r') pool.emit_sub(h.b, h.a);
        else if (h.op == '*') pool.emit_mul(h.a, h.b);
        else if (h.op == '/') pool.emit_div(h.a, h.b);
    }

    // Ultra-fast estimated cost of a number x from current context
    double quick_est_cost(u64 x) const noexcept {
        if (x == 0) return 0.0;
        if (free_set.contains(x)) return 0.0;
        if (off1.find(x) != nullptr) return 1.0;
        auto h2 = direct_cost_2(x);
        if (h2.cost <= 2) return static_cast<double>(h2.cost);
        return 1.3 + 0.165 * std::log2(static_cast<double>(x));
    }
};

struct BeamStep {
    u64 cur = 0;
    u64 child = 0;
    u64 d = 1;       // multiplier in bank/off1/anchors (0 => square child*child!)
    u64 r = 0;       // offset in {0} U free_set U off1 (or neighbor_hint when d==1)
    int sgn = 0;     // +1: val + r, -1: val - r, -2: r - val, 0: exact
    u64 div_b = 1;
    int parent_node = -1;
    int ops_so_far = 0;
};

inline int synthesize_via_bank_beam(ValuePool& pool,
                                    BankContext& ctx,
                                    const SmallCostTable& tbl,
                                    u64 X,
                                    int beam_width = 24,
                                    int max_depth = 13,
                                    bool dry_run = false,
                                    u64 neighbor_hint = 0) {
    if (X == 0 || X > ctx.limit) return -1;
    if (pool.has(X)) return 0;
    if (!dry_run && pool.add_checked(X)) return 1;

    // Quick 0/1/2/3-op terminal check on X!
    {
        DirectHit dh = ctx.direct_cost_3(X);
        if (dh.cost <= 3) {
            if (dry_run) return dh.cost;
            ctx.emit_direct(pool, X, dh);
            if (pool.has(X)) return dh.cost;
        }
    }

    std::vector<BeamStep> arena;
    arena.reserve(static_cast<size_t>(beam_width) * (max_depth + 2) * 2);
    arena.push_back(BeamStep{X, X, 1, 0, 0, 1, -1, 0});

    std::vector<int> frontier = {0};
    std::unordered_map<u64, int> best_seen_cost;
    best_seen_cost.reserve(4096);
    best_seen_cost[X] = 0;

    int best_total_ops = 1000000;
    int best_term_node = -1;
    DirectHit best_term_hit;

    auto h_rem = [](u64 v) -> double {
        if (v <= 1) return 0.0;
        return 0.155 * std::log2(static_cast<double>(v));
    };

    std::vector<u64> mod_divs;
    mod_divs.reserve(48);
    for (u64 d : ctx.big_divs) {
        if (d >= 16) mod_divs.push_back(d);
        if (mod_divs.size() >= 28) break;
    }
    for (u64 a : ctx.live_anchors) {
        if (a >= 16) mod_divs.push_back(a);
    }

    std::vector<u64> strip_divs;
    strip_divs.reserve(ctx.bank.size());
    for (auto it = ctx.bank.rbegin(); it != ctx.bank.rend(); ++it) {
        if (*it >= 2 && *it <= (1ULL << 30)) strip_divs.push_back(*it);
    }

    for (int depth = 0; depth < max_depth && !frontier.empty(); ++depth) {
        // Check 3-op Meet-in-the-Middle terminal on ALL surviving frontier nodes!
        if (depth >= 1) {
            for (int pnode : frontier) {
                int base_ops = arena[static_cast<size_t>(pnode)].ops_so_far;
                if (base_ops + 3 >= best_total_ops) continue;
                u64 cur = arena[static_cast<size_t>(pnode)].child;
                if (cur > 100000000000000ULL) continue;
                DirectHit dh = ctx.direct_cost_3(cur);
                if (dh.cost <= 3 && base_ops + dh.cost < best_total_ops) {
                    best_total_ops = base_ops + dh.cost;
                    best_term_node = pnode;
                    best_term_hit = dh;
                }
            }
        }

        struct CandNext {
            double priority;
            BeamStep step;
        };
        std::vector<CandNext> next_cands;
        next_cands.reserve(frontier.size() * 96);

        auto consider = [&](int pnode, u64 cur_val, u64 child_val, u64 d, u64 r, int sgn, u64 div_b, int add_ops) {
            if (child_val == 0 || child_val > ctx.limit) return;
            int ncost = arena[static_cast<size_t>(pnode)].ops_so_far + add_ops;
            if (ncost >= best_total_ops) return;
            auto it = best_seen_cost.find(child_val);
            if (it != best_seen_cost.end() && it->second <= ncost) return;

            // Ultra-fast O(1) 0/1-op check ALWAYS; full 2-op check ONLY when child_val is in direct2 range!
            DirectHit dh{99, 0, 0, 0};
            if (ctx.free_set.contains(child_val)) {
                dh = DirectHit{0, 0, 0, 0};
            } else if (ctx.off1.find(child_val) != nullptr) {
                dh = DirectHit{1, 0, 0, 0};
            } else if (child_val <= ctx.max_direct2_cap || !ctx.live_anchors.empty()) {
                dh = ctx.direct_cost_2(child_val);
            }
            if (dh.cost <= 2 && ncost + dh.cost < best_total_ops) {
                int nid = static_cast<int>(arena.size());
                arena.push_back(BeamStep{cur_val, child_val, d, r, sgn, div_b, pnode, ncost});
                best_seen_cost[child_val] = ncost;
                best_total_ops = ncost + dh.cost;
                best_term_node = nid;
                best_term_hit = dh;
                return;
            }
            if (ncost + 3 >= best_total_ops) return;

            double prio = static_cast<double>(ncost) + h_rem(child_val);
            next_cands.push_back({prio, BeamStep{cur_val, child_val, d, r, sgn, div_b, pnode, ncost}});
        };

        for (size_t fi = 0; fi < frontier.size(); ++fi) {
            int pnode = frontier[fi];
            u64 cur = arena[static_cast<size_t>(pnode)].child;
            int base_ops = arena[static_cast<size_t>(pnode)].ops_so_far;
            if (base_ops + 1 >= best_total_ops) continue;

            // Optional 1-register rolling neighbor jump ONLY at root!
            if (depth == 0 && neighbor_hint > 0 && neighbor_hint != cur && pool.has(neighbor_hint)) {
                u64 diff = (cur > neighbor_hint) ? (cur - neighbor_hint) : (neighbor_hint - cur);
                if (diff > 0 && diff <= cur / 8) {
                    if (cur > neighbor_hint) consider(pnode, cur, diff, 1, neighbor_hint, +1, 1, 1);
                    else consider(pnode, cur, diff, 1, neighbor_hint, -2, 1, 1);
                }
            }

            // === MOVE FAMILY 1: Exact division by bank & anchor divisors (+1 op!) ===
            for (u64 d : ctx.big_divs) {
                if (d >= cur) continue;
                if (cur % d == 0) consider(pnode, cur, cur / d, d, 0, 0, 1, 1);
            }
            for (u64 a : ctx.live_anchors) {
                if (a >= 2 && a < cur && cur % a == 0) {
                    consider(pnode, cur, cur / a, a, 0, 0, 1, 1);
                }
            }
            for (u64 d : ctx.bank) {
                if (d < 2) continue;
                if (d >= 8) break;
                if (cur > d && cur % d == 0) consider(pnode, cur, cur / d, d, 0, 0, 1, 1);
            }

            // === MOVE FAMILY 2: O(1) Modulo Lookup against free divisors ===
            for (u64 d : mod_divs) {
                if (d >= cur * 2) continue;
                u64 q = cur / d;
                u64 rem = cur - q * d;
                if (q >= 1 && rem > 0) {
                    if (ctx.free_set.contains(rem)) {
                        consider(pnode, cur, q, d, rem, +1, 1, 2);
                    } else if (ctx.off1.find(rem) != nullptr) {
                        consider(pnode, cur, q, d, rem, +1, 1, 3);
                    }
                }
                if (rem > 0) {
                    u64 rem2 = d - rem;
                    u128 prod_hi = static_cast<u128>(q + 1) * d;
                    if (prod_hi <= ctx.limit) {
                        if (ctx.free_set.contains(rem2)) {
                            consider(pnode, cur, q + 1, d, rem2, -1, 1, 2);
                        } else if (ctx.off1.find(rem2) != nullptr) {
                            consider(pnode, cur, q + 1, d, rem2, -1, 1, 3);
                        }
                    }
                }
            }

            // === MOVE FAMILY 2B: Meet-in-the-Middle Modulo Lookup against Off1(B) divisors! ===
            if (cur >= 256 && fi < 8) {
                for (u64 m : ctx.off1_divs) {
                    if (m >= cur * 2) continue;
                    int m_cost = ctx.free_set.contains(m) ? 0 : 1;
                    u64 q = cur / m;
                    u64 rem = cur - q * m;
                    if (rem == 0) {
                        if (q >= 1) consider(pnode, cur, q, m, 0, 0, 1, 1 + m_cost);
                        continue;
                    }
                    if (q >= 1) {
                        if (ctx.free_set.contains(rem)) {
                            consider(pnode, cur, q, m, rem, +1, 1, 2 + m_cost);
                        } else if (m >= 1024 && ctx.off1.find(rem) != nullptr) {
                            consider(pnode, cur, q, m, rem, +1, 1, 3 + m_cost);
                        }
                    }
                    u64 rem2 = m - rem;
                    u128 prod_hi = static_cast<u128>(q + 1) * m;
                    if (prod_hi <= ctx.limit) {
                        if (ctx.free_set.contains(rem2)) {
                            consider(pnode, cur, q + 1, m, rem2, -1, 1, 2 + m_cost);
                        } else if (m >= 1024 && ctx.off1.find(rem2) != nullptr) {
                            consider(pnode, cur, q + 1, m, rem2, -1, 1, 3 + m_cost);
                        }
                    }
                }
            }

            // === MOVE FAMILY 3: Exact affine/diff jumps to big bank values & live anchors ===
            auto check_anchor_diff = [&](u64 h) {
                if (h < cur / 8 || h > cur * 2) return;
                u64 diff = (cur > h) ? (cur - h) : (h - cur);
                if (diff == 0 || diff >= cur / 3) return;
                if (cur > h) consider(pnode, cur, diff, 1, h, +1, 1, 1);
                else consider(pnode, cur, diff, 1, h, -2, 1, 1);
            };
            for (u64 h : ctx.big_divs) check_anchor_diff(h);
            for (u64 h : ctx.live_anchors) check_anchor_diff(h);

            // === MOVE FAMILY 3B: Near-Square Reduction cur = s^2 +- r ===
            if (cur >= 64) {
                u64 s = isqrt_u64(cur);
                if (s >= 4) {
                    u64 r1 = cur - s * s;
                    if (r1 == 0) consider(pnode, cur, s, 0, 0, 0, 1, 1);
                    else if (ctx.free_set.contains(r1)) consider(pnode, cur, s, 0, r1, +1, 1, 2);
                    else if (ctx.off1.find(r1) != nullptr) consider(pnode, cur, s, 0, r1, +1, 1, 3);
                    u128 sq2 = static_cast<u128>(s + 1) * (s + 1);
                    if (sq2 <= ctx.limit) {
                        u64 r2 = static_cast<u64>(sq2) - cur;
                        if (r2 > 0) {
                            if (ctx.free_set.contains(r2)) consider(pnode, cur, s + 1, 0, r2, -1, 1, 2);
                            else if (ctx.off1.find(r2) != nullptr) consider(pnode, cur, s + 1, 0, r2, -1, 1, 3);
                        }
                    }
                }
            }

            // === MOVE FAMILY 4: Small bank shifts cur +- r + largest bank divisor strip ===
            for (u64 r : ctx.small_shifts) {
                if (r >= cur) break;
                u64 u_sub = cur - r;
                for (u64 d : strip_divs) {
                    if (d >= u_sub) continue;
                    if (u_sub % d == 0) {
                        consider(pnode, cur, u_sub / d, d, r, +1, 1, 2);
                        break;
                    }
                }
                if (cur <= ctx.limit - r) {
                    u64 u_add = cur + r;
                    for (u64 d : strip_divs) {
                        if (d >= u_add) continue;
                        if (u_add % d == 0) {
                            consider(pnode, cur, u_add / d, d, r, -1, 1, 2);
                            break;
                        }
                    }
                }
            }

            // === MOVE FAMILY 5: Exact division lift cur = (q * d) / dv ===
            if (cur <= ctx.limit / 2 && depth <= 3) {
                static constexpr u64 kLift[] = {2, 3, 4, 5, 6, 8, 9, 10, 12};
                for (u64 dv : kLift) {
                    if (!ctx.free_set.contains(dv)) continue;
                    u128 up = static_cast<u128>(cur) * dv;
                    if (up > ctx.limit) break;
                    u64 lifted = static_cast<u64>(up);
                    for (u64 d : mod_divs) {
                        if (d <= dv * 4 || d >= lifted) continue;
                        if (lifted % d == 0) {
                            consider(pnode, cur, lifted / d, d, 0, 0, dv, 2);
                            break;
                        }
                    }
                }
            }
        }

        if (next_cands.empty()) break;

        std::sort(next_cands.begin(), next_cands.end(), [](const CandNext& a, const CandNext& b) {
            if (std::fabs(a.priority - b.priority) > 1e-9) return a.priority < b.priority;
            return a.step.child < b.step.child;
        });

        frontier.clear();
        frontier.reserve(static_cast<size_t>(beam_width));
        for (auto& cn : next_cands) {
            if (static_cast<int>(frontier.size()) >= beam_width) break;
            u64 ch = cn.step.child;
            auto it = best_seen_cost.find(ch);
            if (it != best_seen_cost.end() && it->second <= cn.step.ops_so_far) continue;
            if (cn.step.ops_so_far + 2 >= best_total_ops) continue;
            best_seen_cost[ch] = cn.step.ops_so_far;
            int nid = static_cast<int>(arena.size());
            arena.push_back(std::move(cn.step));
            frontier.push_back(nid);
        }
    }

    if (best_term_node < 0) {
        if (!dry_run) pool.ensure_value(X, tbl);
        return -1;
    }
    if (dry_run) return best_total_ops;

    std::vector<BeamStep> chain;
    for (int idx = best_term_node; idx > 0; idx = arena[static_cast<size_t>(idx)].parent_node) {
        chain.push_back(arena[static_cast<size_t>(idx)]);
    }

    u64 base_val = arena[static_cast<size_t>(best_term_node)].child;
    ctx.emit_direct(pool, base_val, best_term_hit);
    if (!pool.has(base_val)) pool.ensure_value(base_val, tbl);

    for (const auto& st : chain) {
        if (pool.has(st.cur)) continue;
        if (st.r > 0 && !pool.has(st.r)) {
            ctx.emit_bank_or_off1(pool, st.r);
            ctx.promote_emitted_off1(st.r);
            if (!pool.has(st.r)) pool.ensure_value(st.r, tbl);
        }
        u64 val = st.child;
        if (st.d == 0) {
            pool.emit_mul(val, val);
            val = val * val;
        } else if (st.d > 1) {
            if (!pool.has(st.d)) {
                ctx.emit_bank_or_off1(pool, st.d);
                ctx.promote_emitted_off1(st.d);
                if (!pool.has(st.d)) pool.ensure_value(st.d, tbl);
            }
            pool.emit_mul(val, st.d);
            val *= st.d;
        }
        if (st.div_b > 1) {
            if (!pool.has(st.div_b)) pool.ensure_value(st.div_b, tbl);
            pool.emit_div(val, st.div_b);
            val /= st.div_b;
        }
        if (st.sgn == +1 && st.r > 0) pool.emit_add(val, st.r);
        else if (st.sgn == -1 && st.r > 0) pool.emit_sub(val, st.r);
        else if (st.sgn == -2 && st.r > 0) pool.emit_sub(st.r, val);
        if (!pool.has(st.cur)) pool.ensure_value(st.cur, tbl);
    }

    return pool.has(X) ? best_total_ops : -1;
}

// ============================================================================
// Adaptive Compact Bank Builders (Guaranteed Register Hygiene!)
// ============================================================================
inline void init_smooth_bank(ValuePool& pool,
                             const SmallCostTable& tbl,
                             const std::vector<u64>& extra_seeds,
                             const std::vector<u64>& targets,
                             int variant,
                             int max_bank,
                             size_t max_promoted,
                             BankContext& ctx) {
    std::vector<u64> core;
    for (u64 sv : pool.starts) core.push_back(sv);
    for (u64 ev : extra_seeds) core.push_back(ev);

    if (variant == 0) {
        // Variant 0: Smooth + Power-of-2 Bank
        std::vector<u64> vals = {
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 24, 25, 32, 48, 64,
            100, 128, 256, 360, 512, 1000, 1024, 2048, 4096, 8192
        };
        for (u64 v : vals) core.push_back(v);
    } else if (variant == 1) {
        // Variant 1: Start-Amplified Bank
        std::vector<u64> vals = {
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 64, 128, 256, 512, 1024, 2048, 4096
        };
        for (u64 v : vals) core.push_back(v);
        for (size_t i = 0; i < pool.starts.size() && i < 4; ++i) {
            u64 s = pool.starts[i];
            if (s >= 32) {
                for (u64 m : {2ULL, 4ULL, 8ULL, 16ULL}) {
                    if (static_cast<u128>(s) * m <= pool.limit) core.push_back(s * m);
                }
            }
            for (size_t j = i; j < pool.starts.size() && j < 4; ++j) {
                u128 p = static_cast<u128>(s) * pool.starts[j];
                if (p >= 256 && p <= pool.limit) core.push_back(static_cast<u64>(p));
            }
        }
    } else if (variant == 2) {
        // Variant 2: Tight Smooth Bank (rock-bottom register pressure <= 38!)
        std::vector<u64> vals = {
            1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 32, 64, 256, 1024, 4096, 16384
        };
        for (u64 v : vals) core.push_back(v);
    } else {
        // Variant 3: High-Span Log-Spaced Bank (extends up to 262144 for 50-60 bit MitM!)
        std::vector<u64> vals = {
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 48, 64,
            128, 256, 512, 1024, 4096, 16384, 65536, 262144
        };
        for (u64 v : vals) core.push_back(v);
        // Add top 3 target-adaptive smooth divisors
        BankContext tmp_ctx;
        tmp_ctx.build(core, pool.limit, 0);
        static constexpr u64 kCandDivs[] = {
            72, 81, 100, 125, 144, 180, 216, 288, 360, 500, 720, 1000, 1728, 2048, 3600, 8192, 10000, 32768
        };
        std::vector<std::pair<double, u64>> scored_d;
        for (u64 d : kCandDivs) {
            if (d > pool.limit || tmp_ctx.free_set.contains(d)) continue;
            double hits = 0.0;
            for (u64 t : targets) {
                if (t < d) continue;
                u64 rem = t % d;
                u64 rem2 = d - rem;
                if (rem == 0) hits += 3.0;
                else if (tmp_ctx.free_set.contains(rem) || tmp_ctx.free_set.contains(rem2)) hits += 2.0;
                else if (tmp_ctx.off1.find(rem) != nullptr || tmp_ctx.off1.find(rem2) != nullptr) hits += 0.8;
            }
            scored_d.emplace_back(hits * std::log2(static_cast<double>(d)), d);
        }
        std::sort(scored_d.rbegin(), scored_d.rend());
        for (size_t i = 0; i < scored_d.size() && i < 3 && static_cast<int>(core.size()) < max_bank; ++i) {
            core.push_back(scored_d[i].second);
        }
    }

    std::vector<u64> final_bank;
    std::unordered_set<u64> seen;
    for (u64 v : core) {
        if (v >= 1 && v <= pool.limit && seen.insert(v).second) {
            final_bank.push_back(v);
            if (static_cast<int>(final_bank.size()) >= max_bank) break;
        }
    }

    pool.ensure_joint_set(final_bank, tbl);

    std::vector<u64> live_bank;
    for (u64 v : final_bank) {
        if (pool.has(v)) live_bank.push_back(v);
    }
    ctx.build(live_bank, pool.limit, max_promoted);
}

inline void solve_targets_bank_beam(ValuePool& pool,
                                    const SmallCostTable& tbl,
                                    const std::vector<u64>& targets,
                                    int variant,
                                    int max_bank = 26,
                                    size_t max_promoted = 6,
                                    size_t max_anchors = 4,
                                    int beam_width = 24,
                                    const std::vector<u64>& extra_seeds = {},
                                    int num_regs = 48,
                                    int already_locked_targets = 0,
                                    bool phased_retire = false) {
    BankContext ctx;
    init_smooth_bank(pool, tbl, extra_seeds, targets, variant, max_bank, max_promoted, ctx);

    std::vector<u64> sorted_t = targets;
    std::sort(sorted_t.begin(), sorted_t.end());
    sorted_t.erase(std::unique(sorted_t.begin(), sorted_t.end()), sorted_t.end());

    const int total_T = static_cast<int>(sorted_t.size()) + already_locked_targets;
    const bool use_phased_retire = (phased_retire && total_T >= 18);
    if (use_phased_retire) {
        std::reverse(sorted_t.begin(), sorted_t.end());
    }

    int done_cnt = already_locked_targets;
    u64 prev_t = 0;
    for (u64 t : sorted_t) {
        if (use_phased_retire && done_cnt >= 14) {
            int free_after_t = num_regs - (done_cnt + 5);
            int target_live = (free_after_t >= 18) ? 18 : std::max(9, free_after_t);
            int cur_live = static_cast<int>(ctx.bank.size() + ctx.promoted_cnt + ctx.live_anchors.size());
            if (cur_live > target_live) {
                auto sub = BankContext::select_core_subset(ctx.bank, static_cast<size_t>(target_live));
                ctx.retire_to_core(sub, 0);
            }
        }
        if (!pool.has(t)) {
            synthesize_via_bank_beam(pool, ctx, tbl, t, beam_width, 13, false, prev_t);
        }
        if (pool.has(t)) {
            ++done_cnt;
            prev_t = t;
            int cur_live = static_cast<int>(ctx.bank.size() + ctx.promoted_cnt + ctx.live_anchors.size());
            if (max_anchors > 0 && (!use_phased_retire || done_cnt + cur_live + 6 < num_regs)) {
                ctx.add_live_anchor(t, max_anchors);
            }
        }
    }
}

// ============================================================================
// Fast Shared-Factor Decomposition (< 1ms on 32x 60-bit composites!)
// ============================================================================
struct FastSharedFactorization {
    std::vector<std::vector<std::pair<u64, int>>> factors;
    std::unordered_map<u64, int> pfreq;
    int shared_prime_hits = 0;
};

inline FastSharedFactorization factorize_shared_fast(const std::vector<u64>& targets) {
    FastSharedFactorization out;
    const size_t n = targets.size();
    out.factors.resize(n);
    std::vector<u64> rem = targets;

    // 1. Trial divide all primes <= 257 (54 primes, < 0.03ms!)
    static constexpr u64 kSmallPrimes[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79,
        83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167,
        173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257
    };
    for (size_t i = 0; i < n; ++i) {
        u64 x = rem[i];
        for (u64 p : kSmallPrimes) {
            if (p * p > x) break;
            if (x % p == 0) {
                int e = 0;
                while (x % p == 0) { x /= p; ++e; }
                out.factors[i].push_back({p, e});
            }
        }
        rem[i] = x;
    }

    // 2. Pairwise GCDs across ALL remaining cofactors -> catches 100% of shared primes of ANY size!
    std::unordered_set<u64> shared_big;
    for (size_t i = 0; i < n; ++i) {
        if (rem[i] <= 1) continue;
        for (size_t j = i + 1; j < n; ++j) {
            if (rem[j] <= 1) continue;
            u64 g = std::gcd(rem[i], rem[j]);
            if (g > 1) {
                auto gfac = factorize(g);
                for (auto& [p, e] : gfac) {
                    (void)e;
                    shared_big.insert(p);
                }
            }
        }
    }
    for (u64 p : shared_big) {
        for (size_t i = 0; i < n; ++i) {
            if (rem[i] >= p && rem[i] % p == 0) {
                int e = 0;
                while (rem[i] % p == 0) { rem[i] /= p; ++e; }
                out.factors[i].push_back({p, e});
            }
        }
    }

    // 3. For any remaining cofactor <= 1e9, factor quickly; larger unshared cofactors stay intact!
    for (size_t i = 0; i < n; ++i) {
        if (rem[i] > 1) {
            if (rem[i] <= 1000000000ULL) {
                auto rf = factorize(rem[i]);
                for (auto& pe : rf) out.factors[i].push_back(pe);
            } else {
                out.factors[i].push_back({rem[i], 1});
            }
        }
        std::sort(out.factors[i].begin(), out.factors[i].end());
        // Merge duplicate primes if any
        std::vector<std::pair<u64, int>> merged;
        for (auto& [p, e] : out.factors[i]) {
            if (!merged.empty() && merged.back().first == p) merged.back().second += e;
            else merged.push_back({p, e});
        }
        out.factors[i] = std::move(merged);
        for (auto& [p, e] : out.factors[i]) {
            (void)e;
            out.pfreq[p]++;
        }
    }
    for (auto& [p, c] : out.pfreq) {
        if (p >= 17 && c >= 2) out.shared_prime_hits += c;
    }
    return out;
}

// ============================================================================
// Prim-Style Target-Tree + Hidden-Hub Factored Solver for `shared`!
// ============================================================================
// Recovers base atoms, degree-2 monomials, binary prefixes, high-MDL hubs, AND
// exact target-to-target factored hidden hubs:
//   T_j = u +- delta
//   T_j = q * u +- r
//   T_j = q * (u +- d) +- e   (exact hidden DAG ancestor H = u +- d!)
//   T_j = u / q
//   T_j = u1 * u2 +- r
// Schedules synthesis in minimum-marginal-cost Prim order!
inline void solve_shared_target_tree(ValuePool& pool,
                                     const SmallCostTable& tbl,
                                     const std::vector<u64>& targets,
                                     const std::vector<MdlHub>& hubs,
                                     const SharedAtomPlan& atom_plan,
                                     bool force_full_binary_atoms,
                                     int beam_width = 22) {
    // 1. Lean 20-element core bank (low overhead + tight register budget!)
    std::vector<u64> small_core = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 48, 64, 128, 256, 512, 1024
    };
    std::vector<u64> init_bank;
    for (u64 sv : pool.starts) init_bank.push_back(sv);
    for (u64 v : small_core) if (v <= pool.limit) init_bank.push_back(v);
    pool.ensure_joint_set(init_bank, tbl);

    BankContext ctx;
    ctx.build(init_bank, pool.limit, 6);

    // 2. Scan needed binary prefixes of recovered atoms
    std::vector<u64> cand_hubs = atom_plan.monomials;
    for (size_t i = 0; i < std::min<size_t>(hubs.size(), 16); ++i) cand_hubs.push_back(hubs[i].d);
    std::unordered_set<u64> needed_mults;
    for (u64 t : targets) {
        for (u64 h : cand_hubs) {
            if (t * 2 < h) continue;
            u64 q = 0; i64 r = 0;
            signed_divmod_safe(t, h, pool.limit, q, r);
            u64 ar = static_cast<u64>(r >= 0 ? r : -r);
            if (q >= 1 && bit_len(q) + bit_len(ar) + 6 < bit_len(t)) {
                needed_mults.insert(q);
                for (u64 k : {2ULL, 3ULL, 4ULL, 6ULL, 8ULL}) {
                    if (q % k == 0) needed_mults.insert(q / k);
                }
            }
        }
    }

    std::vector<u64> tree_anchors;
    std::unordered_set<u64> anchor_set;
    auto add_tree_anchor = [&](u64 v) {
        if (v >= 2 && v <= pool.limit && pool.has(v) && anchor_set.insert(v).second) {
            tree_anchors.push_back(v);
        }
    };

    // 3. Build recovered atoms & prefixes
    for (u64 a : atom_plan.atoms) {
        int bl = bit_len(a);
        int pref_hits = 0;
        for (int s = 1; s < bl - 1; ++s) {
            u64 p = a >> s;
            if (p >= 4 && (needed_mults.count(p) || needed_mults.count(p + 1) || (p > 1 && needed_mults.count(p - 1)))) {
                ++pref_hits;
            }
        }
        if (force_full_binary_atoms || pref_hits >= 2) {
            build_atom_with_prefix_harvest(pool, tbl, a, needed_mults, force_full_binary_atoms);
            for (int s = 1; s < bl - 1; ++s) {
                u64 p = a >> s;
                if (p >= 4 && pool.has(p) && (needed_mults.count(p) || needed_mults.count(p + 1) || (p > 1 && needed_mults.count(p - 1)))) {
                    add_tree_anchor(p);
                }
            }
        } else {
            synthesize_via_bank_beam(pool, ctx, tbl, a, 20, 10);
        }
        add_tree_anchor(a);
    }

    // 4. Build used degree-2 monomials
    for (size_t i = 0; i < atom_plan.atoms.size(); ++i) {
        for (size_t j = i; j < atom_plan.atoms.size(); ++j) {
            u128 m128 = static_cast<u128>(atom_plan.atoms[i]) * atom_plan.atoms[j];
            if (m128 > pool.limit) continue;
            u64 m = static_cast<u64>(m128);
            bool used = false;
            for (u64 t : targets) {
                if (t * 2 < m) continue;
                u64 q = 0; i64 r = 0;
                signed_divmod_safe(t, m, pool.limit, q, r);
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                if (q >= 1 && bit_len(q) + bit_len(ar) + 8 < bit_len(t)) { used = true; break; }
            }
            if (used && pool.emit_mul(atom_plan.atoms[i], atom_plan.atoms[j])) {
                add_tree_anchor(m);
            }
        }
    }

    // 5. Build top <= 4 NON-REDUNDANT high-MDL hubs (skip multiples/divisors/near-duplicates!)
    int hubs_added = 0;
    std::vector<u64> built_hubs;
    for (size_t hi = 0; hi < std::min<size_t>(hubs.size(), 32) && hubs_added < 4; ++hi) {
        u64 h = hubs[hi].d;
        if (hubs[hi].mdl < 16.0 || pool.has(h)) continue;
        bool dup = false;
        for (u64 prev : built_hubs) {
            if (h == prev) { dup = true; break; }
            u64 hi_v = std::max(h, prev), lo_v = std::min(h, prev);
            if (lo_v > 0 && hi_v % lo_v == 0) { dup = true; break; }
            u64 q = (hi_v + lo_v / 2) / lo_v;
            u64 rem = (hi_v >= q * lo_v) ? (hi_v - q * lo_v) : (q * lo_v - hi_v);
            if (q <= 64 && rem * 64 < lo_v) { dup = true; break; }
        }
        if (dup) continue;
        int hc = synthesize_via_bank_beam(pool, ctx, tbl, h, 18, 10);
        if (hc >= 0 && pool.has(h)) {
            add_tree_anchor(h);
            built_hubs.push_back(h);
            ++hubs_added;
        }
    }

    // Rebuild BankContext with lean core + top structural anchors (capped <= 28 for peak <= 44!)
    std::vector<u64> bank_vals;
    for (u64 sv : pool.starts) bank_vals.push_back(sv);
    for (size_t i = 0; i < tree_anchors.size() && bank_vals.size() < 12; ++i) {
        bank_vals.push_back(tree_anchors[i]);
    }
    for (u64 v : small_core) {
        if (bank_vals.size() >= 28) break;
        if (v <= pool.limit) bank_vals.push_back(v);
    }
    ctx.build(bank_vals, pool.limit, 6);

    // 6. Prim-Style Greedy Target-Tree Synthesis over ALL targets!
    std::vector<u64> rem_t;
    for (u64 t : targets) {
        if (t >= 1 && t <= pool.limit) rem_t.push_back(t);
    }
    std::sort(rem_t.begin(), rem_t.end());
    rem_t.erase(std::unique(rem_t.begin(), rem_t.end()), rem_t.end());

    struct TreeEdge {
        int kind = 0;  // 0=direct, 1=shift(u+-d), 2=affine(q*u+-r), 3=factored(q*(u+-d)+-e), 4=div(u/q), 5=prod(u1*u2+-r)
        double est = 1e9;
        u64 u = 0;
        u64 u2 = 0;
        u64 q = 1;
        i64 d = 0;
        i64 e = 0;
    };

    auto best_edge_for = [&](u64 t) -> TreeEdge {
        TreeEdge best;
        best.kind = 0;
        best.est = ctx.quick_est_cost(t);
        if (best.est <= 1.5) return best;

        for (u64 u : tree_anchors) {
            if (u == t) {
                best = TreeEdge{1, 0.0, u, 0, 1, 0, 0};
                return best;
            }
            // (E) Exact divisor: t = u / q
            if (u > t && u % t == 0) {
                u64 q = u / t;
                double c = 1.0 + ctx.quick_est_cost(q);
                if (c < best.est) best = TreeEdge{4, c, u, 0, q, 0, 0};
            }
            // (B) Additive shift: t = u +- delta
            u64 diff = (t > u) ? (t - u) : (u - t);
            if (diff < t / 4) {
                double c = 1.0 + ctx.quick_est_cost(diff);
                if (c < best.est) {
                    best = TreeEdge{1, c, u, 0, 1, (t > u) ? static_cast<i64>(diff) : -static_cast<i64>(diff), 0};
                }
            }
            // (C) & (D) Quotient / Factored hidden hub: t = q*u + r  or  t = q*(u + d) + e
            if (u >= 64 && t * 2 >= u) {
                u64 q = 0; i64 r = 0;
                signed_divmod_safe(t, u, pool.limit, q, r);
                if (q >= 1) {
                    u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                    // Unfactored: t = q * u + r
                    if (ar < t / 4) {
                        double c = (q > 1 ? 1.0 + ctx.quick_est_cost(q) : 0.0) +
                                   (ar > 0 ? 1.0 + ctx.quick_est_cost(ar) : 0.0);
                        if (c < best.est) best = TreeEdge{2, c, u, 0, q, 0, r};
                    }
                    // Factored hidden hub: q >= 2, r != 0 => d = round(r/q), e = r - q*d, H = u + d!
                    if (q >= 2 && ar > 0 && ar < t / 2) {
                        // Safe signed rounded division d = round(r / q)
                        i64 sq = static_cast<i64>(q);
                        i64 d = (r >= 0) ? (r + sq / 2) / sq : -((-r + sq / 2) / sq);
                        if (d != 0) {
                            i64 e = r - d * sq;
                            // Check H = u + d in [1, limit] and q * H in [1, limit]
                            bool h_ok = (d > 0) ? (u <= pool.limit - static_cast<u64>(d))
                                                : (u > static_cast<u64>(-d));
                            if (h_ok) {
                                u64 H = (d > 0) ? (u + static_cast<u64>(d)) : (u - static_cast<u64>(-d));
                                u128 qH = static_cast<u128>(q) * H;
                                if (qH >= 1 && qH <= pool.limit) {
                                    u64 ad = static_cast<u64>(d > 0 ? d : -d);
                                    u64 ae = static_cast<u64>(e >= 0 ? e : -e);
                                    double h_cost = pool.has(H) ? 0.0 : (1.0 + ctx.quick_est_cost(ad));
                                    double c = h_cost + 1.0 + ctx.quick_est_cost(q) +
                                               (ae > 0 ? 1.0 + ctx.quick_est_cost(ae) : 0.0);
                                    if (c < best.est) best = TreeEdge{3, c, u, H, q, d, e};
                                }
                            }
                        }
                    }
                }
            }
        }

        // (F) Product of two existing anchors: t = u1 * u2 +- r
        const size_t na = tree_anchors.size();
        for (size_t i = 0; i < na; ++i) {
            u64 u1 = tree_anchors[i];
            if (u1 < 16 || static_cast<u128>(u1) * u1 > static_cast<u128>(t) * 2) continue;
            for (size_t j = i; j < na; ++j) {
                u64 u2 = tree_anchors[j];
                u128 p128 = static_cast<u128>(u1) * u2;
                if (p128 > pool.limit) continue;
                u64 p = static_cast<u64>(p128);
                u64 diff = (t > p) ? (t - p) : (p - t);
                if (diff <= t / 32) {
                    double c = 1.0 + (diff > 0 ? 1.0 + ctx.quick_est_cost(diff) : 0.0);
                    if (c < best.est) {
                        best = TreeEdge{5, c, u1, u2, 1, 0, (t >= p) ? static_cast<i64>(diff) : -static_cast<i64>(diff)};
                    }
                }
            }
        }
        return best;
    };

    std::vector<uint8_t> done(rem_t.size(), 0);
    size_t done_cnt = 0;
    for (size_t i = 0; i < rem_t.size(); ++i) {
        if (pool.has(rem_t[i])) {
            done[i] = 1;
            ++done_cnt;
            add_tree_anchor(rem_t[i]);
        }
    }

    auto emit_small_val = [&](u64 v) {
        if (v == 0 || pool.has(v)) return;
        synthesize_via_bank_beam(pool, ctx, tbl, v, 18, 11);
        ctx.promote_emitted_off1(v);
    };

    while (done_cnt < rem_t.size()) {
        // Choose next target:
        //   - If any target has a strong anchor edge (kind != 0 and est <= 5.5 or saves >= 1.5 over direct),
        //     pick the cheapest edge!
        //   - Otherwise pick the SMALLEST remaining target (root of next cluster!).
        int best_idx = -1;
        TreeEdge best_e;
        double best_score = 1e9;
        int smallest_idx = -1;

        for (size_t i = 0; i < rem_t.size(); ++i) {
            if (done[i]) continue;
            if (smallest_idx < 0) smallest_idx = static_cast<int>(i);
            TreeEdge e = best_edge_for(rem_t[i]);
            if (e.kind != 0) {
                double direct_est = ctx.quick_est_cost(rem_t[i]);
                if (e.est <= 5.5 || e.est + 1.2 < direct_est) {
                    if (e.est < best_score) {
                        best_score = e.est;
                        best_idx = static_cast<int>(i);
                        best_e = e;
                    }
                }
            }
        }

        if (best_idx < 0) {
            best_idx = smallest_idx;
            best_e = best_edge_for(rem_t[static_cast<size_t>(best_idx)]);
        }

        u64 t = rem_t[static_cast<size_t>(best_idx)];
        if (pool.has(t)) {
            done[static_cast<size_t>(best_idx)] = 1;
            ++done_cnt;
            add_tree_anchor(t);
            continue;
        }

        // If edge is non-trivial (est >= 5.0), compare with a quick Bank-Beam dry-run so we never regress!
        bool use_direct = (best_e.kind == 0);
        if (!use_direct && best_e.est >= 5.0) {
            int d_ops = synthesize_via_bank_beam(pool, ctx, tbl, t, 18, 12, true);
            if (d_ops >= 0 && static_cast<double>(d_ops) <= best_e.est) {
                use_direct = true;
            }
        }

        if (use_direct) {
            synthesize_via_bank_beam(pool, ctx, tbl, t, beam_width, 13);
        } else if (best_e.kind == 1) {
            // t = u +- d
            u64 ad = static_cast<u64>(best_e.d >= 0 ? best_e.d : -best_e.d);
            emit_small_val(ad);
            if (best_e.d > 0) pool.emit_add(best_e.u, ad);
            else if (best_e.d < 0) pool.emit_sub(best_e.u, ad);
        } else if (best_e.kind == 2) {
            // t = q * u +- e
            u64 base = best_e.u;
            if (best_e.q > 1) {
                emit_small_val(best_e.q);
                pool.emit_mul(best_e.q, best_e.u);
                base = best_e.q * best_e.u;
            }
            if (best_e.e != 0) {
                u64 ae = static_cast<u64>(best_e.e > 0 ? best_e.e : -best_e.e);
                emit_small_val(ae);
                if (best_e.e > 0) pool.emit_add(base, ae);
                else pool.emit_sub(base, ae);
            }
        } else if (best_e.kind == 3) {
            // t = q * (u +- d) +- e   (with H = u +- d!)
            u64 H = best_e.u2;
            if (!pool.has(H)) {
                u64 ad = static_cast<u64>(best_e.d > 0 ? best_e.d : -best_e.d);
                emit_small_val(ad);
                if (best_e.d > 0) pool.emit_add(best_e.u, ad);
                else pool.emit_sub(best_e.u, ad);
            }
            if (pool.has(H) && best_e.e == 0) add_tree_anchor(H);
            emit_small_val(best_e.q);
            pool.emit_mul(best_e.q, H);
            u64 qH = best_e.q * H;
            if (best_e.e != 0) {
                u64 ae = static_cast<u64>(best_e.e > 0 ? best_e.e : -best_e.e);
                emit_small_val(ae);
                if (best_e.e > 0) pool.emit_add(qH, ae);
                else pool.emit_sub(qH, ae);
            }
        } else if (best_e.kind == 4) {
            emit_small_val(best_e.q);
            pool.emit_div(best_e.u, best_e.q);
        } else if (best_e.kind == 5) {
            pool.emit_mul(best_e.u, best_e.u2);
            u64 p = best_e.u * best_e.u2;
            if (best_e.e != 0) {
                u64 ae = static_cast<u64>(best_e.e > 0 ? best_e.e : -best_e.e);
                emit_small_val(ae);
                if (best_e.e > 0) pool.emit_add(p, ae);
                else pool.emit_sub(p, ae);
            }
        }

        if (!pool.has(t)) synthesize_via_bank_beam(pool, ctx, tbl, t, beam_width, 13);
        done[static_cast<size_t>(best_idx)] = 1;
        ++done_cnt;
        add_tree_anchor(t);
    }
}

// ============================================================================
// Surgical Lean Multiplicative Solver: Shared-Prime Steiner + Shifted Smooth + Bank-Beam!
// ============================================================================
inline void solve_mult_lean_beam(ValuePool& pool,
                                 const SmallCostTable& tbl,
                                 const std::vector<u64>& targets,
                                 const std::vector<MdlHub>& hubs,
                                 int max_contractions = 16,
                                 int beam_width = 22,
                                 int num_regs = 48,
                                 bool tight_mode = false) {
    std::vector<u64> missing;
    for (u64 t : targets) {
        if (t >= 1 && t <= pool.limit && !pool.has(t)) missing.push_back(t);
    }
    if (missing.empty()) return;
    std::sort(missing.begin(), missing.end());
    missing.erase(std::unique(missing.begin(), missing.end()), missing.end());

    const size_t nM = missing.size();
    auto ff = factorize_shared_fast(missing);

    // STRICTLY shared primes ONLY (pfreq >= 2, NEVER bloat with unshared primes <= 97!)
    std::vector<ProductTask> shared_tasks;
    std::vector<u64> shared_prods(nM, 1);
    std::vector<u64> unshared_cofs(nM, 1);
    std::vector<u64> shared_primes_list;

    for (auto& [p, cnt] : ff.pfreq) {
        if (cnt >= 2 && p <= pool.limit) shared_primes_list.push_back(p);
    }
    std::sort(shared_primes_list.begin(), shared_primes_list.end());

    for (size_t i = 0; i < nM; ++i) {
        std::vector<u64> sf;
        u64 sp = 1, uc = 1;
        for (auto& [p, e] : ff.factors[i]) {
            if (ff.pfreq[p] >= 2) {
                for (int k = 0; k < e; ++k) {
                    sf.push_back(p);
                    sp *= p;
                }
            } else {
                for (int k = 0; k < e; ++k) uc *= p;
            }
        }
        shared_prods[i] = sp;
        unshared_cofs[i] = uc;
        if (sf.size() >= 2) {
            shared_tasks.push_back({sp, std::move(sf)});
        }
    }

    auto plan = build_steiner_plan(shared_tasks, pool.vals, pool.limit, max_contractions);
    emit_steiner_plan(pool, tbl, shared_tasks, plan);

    // Lean small core ONLY {1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 32, 64} (low overhead!)
    std::vector<u64> sm = {1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 32, 64};
    pool.ensure_joint_set(sm, tbl);

    // Build compact BankContext (full: 28+6p, tight_mode: 16+0p for guaranteed peak <= 46!)
    const size_t bank_cap = tight_mode ? 16 : 28;
    const size_t prom_cap = tight_mode ? 0 : 6;
    std::vector<u64> final_b;
    std::unordered_set<u64> seen;
    auto add_b = [&](u64 v) {
        if (v >= 1 && v <= pool.limit && pool.has(v) && seen.insert(v).second && final_b.size() < bank_cap) {
            final_b.push_back(v);
        }
    };
    for (u64 sv : pool.starts) add_b(sv);
    for (u64 v : sm) add_b(v);
    for (u64 p : shared_primes_list) add_b(p);
    for (const auto& c : plan.contractions) add_b(c[2]);
    for (size_t hi = 0; hi < std::min<size_t>(hubs.size(), 2); ++hi) {
        if (hubs[hi].mdl >= 18.0 && pool.has(hubs[hi].d)) add_b(hubs[hi].d);
    }

    BankContext ctx;
    ctx.build(final_b, pool.limit, prom_cap);

    // Live primes available for ultra-fast shifted-smooth check (T +- r = prod of live bank/primes!)
    std::vector<u64> live_primes = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31};
    for (u64 p : shared_primes_list) {
        if (p > 31 && p <= 100000 && pool.has(p)) live_primes.push_back(p);
    }
    std::sort(live_primes.begin(), live_primes.end());
    live_primes.erase(std::unique(live_primes.begin(), live_primes.end()), live_primes.end());

    // Helper: check if `u` factors completely into `live_primes`, returning exact greedy chunk factors!
    auto try_smooth_chunks = [&](u64 u, std::vector<u64>& chunks_out) -> int {
        chunks_out.clear();
        if (u <= 1) return 999;
        if (ctx.free_set.contains(u)) { chunks_out.push_back(u); return 0; }
        if (ctx.off1.find(u) != nullptr) { chunks_out.push_back(u); return 1; }
        u64 tmp = u;
        std::vector<u64> pfs;
        for (u64 p : live_primes) {
            if (p * p > tmp) break;
            while (tmp % p == 0) { pfs.push_back(p); tmp /= p; }
        }
        if (tmp > 1) {
            if (ctx.free_set.contains(tmp) || ctx.off1.find(tmp) != nullptr) {
                pfs.push_back(tmp);
                tmp = 1;
            } else {
                return 999;
            }
        }
        if (pfs.empty()) return 999;
        // Greedily pack prime factors into largest available free_set / off1 chunks!
        std::sort(pfs.rbegin(), pfs.rend());
        std::vector<uint8_t> used(pfs.size(), 0);
        int ops = 0;
        for (size_t i = 0; i < pfs.size(); ++i) {
            if (used[i]) continue;
            u64 cur = pfs[i];
            used[i] = 1;
            // Try merging additional factors while product stays in free_set or off1!
            for (size_t j = i + 1; j < pfs.size(); ++j) {
                if (used[j]) continue;
                u128 prod = static_cast<u128>(cur) * pfs[j];
                if (prod <= pool.limit) {
                    u64 pv = static_cast<u64>(prod);
                    if (ctx.free_set.contains(pv) || ctx.off1.find(pv) != nullptr) {
                        cur = pv;
                        used[j] = 1;
                    }
                }
            }
            chunks_out.push_back(cur);
            if (!ctx.free_set.contains(cur)) ops += (ctx.off1.find(cur) != nullptr) ? 1 : 2;
        }
        ops += static_cast<int>(chunks_out.size()) - 1;
        return ops;
    };

    const bool use_phased = (tight_mode && nM >= 18);
    const size_t anchor_cap = tight_mode ? 0 : 8;
    std::vector<size_t> ord(nM);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
        if (use_phased) {
            bool ha = (shared_prods[a] > 1);
            bool hb = (shared_prods[b] > 1);
            if (ha != hb) return ha > hb;
            return missing[a] > missing[b];
        }
        if (unshared_cofs[a] != unshared_cofs[b]) return unshared_cofs[a] < unshared_cofs[b];
        return missing[a] < missing[b];
    });

    int done_cnt = 0;
    for (size_t i : ord) {
        u64 T = missing[i];
        if (use_phased && done_cnt >= 18) {
            int free_after_t = num_regs - (done_cnt + 4);
            int target_live = std::max(10, std::min(16, free_after_t));
            int cur_live = static_cast<int>(ctx.bank.size() + ctx.promoted_cnt + ctx.live_anchors.size());
            if (cur_live > target_live) {
                auto sub = BankContext::select_core_subset(ctx.bank, static_cast<size_t>(target_live));
                ctx.retire_to_core(sub, 0);
            }
        }
        if (pool.has(T)) {
            ++done_cnt;
            int cur_live = static_cast<int>(ctx.bank.size() + ctx.promoted_cnt + ctx.live_anchors.size());
            if (!use_phased || done_cnt + cur_live + 7 < num_regs) ctx.add_live_anchor(T, anchor_cap);
            continue;
        }
        u64 sp = shared_prods[i];
        u64 uc = unshared_cofs[i];

        // Evaluate Way 1 (sp * uc), Way 2 (shifted smooth T +- r), Way 3 (direct Bank-Beam on T)
        int cost_w1 = 999;
        if (uc > 1 && sp > 1 && pool.has(sp)) {
            int cuc = synthesize_via_bank_beam(pool, ctx, tbl, uc, beam_width, 11, true);
            if (cuc >= 0) cost_w1 = cuc + 1;
        }

        int cost_w2 = 999;
        u64 best_r = 0;
        int best_sgn = 0;
        std::vector<u64> best_chunks, tmp_chunks;
        for (u64 r : ctx.small_shifts) {
            if (r > 64 || r >= T) break;
            int rc = ctx.free_set.contains(r) ? 0 : 1;
            int c1 = try_smooth_chunks(T - r, tmp_chunks);
            if (c1 < 90 && !tmp_chunks.empty() && c1 + rc + 1 < cost_w2) {
                cost_w2 = c1 + rc + 1;
                best_r = r; best_sgn = +1; best_chunks = tmp_chunks;
            }
            if (T <= pool.limit - r) {
                int c2 = try_smooth_chunks(T + r, tmp_chunks);
                if (c2 < 90 && !tmp_chunks.empty() && c2 + rc + 1 < cost_w2) {
                    cost_w2 = c2 + rc + 1;
                    best_r = r; best_sgn = -1; best_chunks = tmp_chunks;
                }
            }
        }

        if (cost_w1 >= 999 && cost_w2 >= 999) {
            // Fast path: no shared factor or shifted smooth -> run Bank-Beam ONCE directly!
            synthesize_via_bank_beam(pool, ctx, tbl, T, beam_width, 12, false);
            if (pool.has(T)) {
                ++done_cnt;
                int cur_live = static_cast<int>(ctx.bank.size() + ctx.promoted_cnt + ctx.live_anchors.size());
                if (!use_phased || done_cnt + cur_live + 7 < num_regs) ctx.add_live_anchor(T, anchor_cap);
            }
            continue;
        }
        int cost_w3 = synthesize_via_bank_beam(pool, ctx, tbl, T, beam_width, 12, true);
        if (cost_w3 < 0) cost_w3 = 999;

        int min_c = std::min({cost_w1, cost_w2, cost_w3});
        if (min_c == cost_w2 && cost_w2 < 999 && !best_chunks.empty()) {
            // Emit Way 2: shifted smooth product!
            for (u64 ch : best_chunks) {
                if (!pool.has(ch)) {
                    ctx.emit_bank_or_off1(pool, ch);
                    ctx.promote_emitted_off1(ch);
                    if (!pool.has(ch)) pool.ensure_value(ch, tbl);
                }
            }
            u64 acc = best_chunks[0];
            for (size_t ci = 1; ci < best_chunks.size(); ++ci) {
                pool.emit_mul(acc, best_chunks[ci]);
                acc *= best_chunks[ci];
            }
            if (best_sgn == +1) pool.emit_add(acc, best_r);
            else pool.emit_sub(acc, best_r);
        } else if (min_c == cost_w1 && cost_w1 < 999) {
            // Emit Way 1: sp * uc!
            synthesize_via_bank_beam(pool, ctx, tbl, uc, beam_width, 11, false);
            if (pool.has(uc)) {
                ctx.add_live_anchor(uc, 8);
                pool.emit_mul(sp, uc);
            }
        } else {
            // Emit Way 3: direct Bank-Beam on T!
            synthesize_via_bank_beam(pool, ctx, tbl, T, beam_width, 12, false);
        }

        if (!pool.has(T)) synthesize_via_bank_beam(pool, ctx, tbl, T, beam_width, 13, false);
        if (pool.has(T)) {
            ++done_cnt;
            int cur_live = static_cast<int>(ctx.bank.size() + ctx.promoted_cnt + ctx.live_anchors.size());
            if (!use_phased || done_cnt + cur_live + 7 < num_regs) ctx.add_live_anchor(T, anchor_cap);
        }
    }
}

}  // namespace struct_solver
