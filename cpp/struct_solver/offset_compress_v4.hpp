#pragma once

#include <algorithm>
#include <array>
#include <chrono>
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
#include "bank_beam.hpp"
#include "lns_pool.hpp"

namespace struct_solver {

// ============================================================================
// StructSolver v4 — Component 3: Joint DAG-Indexed Residual Offset Compression
// ============================================================================
// Builds a unified K U D1(K) flat hash index over ALL values already in the DAG
// (starts, small constants, hub multipliers, smooth atoms, previously emitted
// offsets). Supports fast exact 0/1/2/3-op residual queries, incremental
// promotion as offsets are emitted, joint residual ordering, and post-build
// local polish (cone re-synthesis + shared-hub shift tuning).

struct D1Entry {
    u64 key = 0;
    u64 a = 0;
    u64 b = 0;
    char op = '+';
};

struct DagOffsetBank {
    static constexpr size_t kMaxSmallK = 192;
    static constexpr u64 kSmallCap = (1ULL << 28);

    u64 limit = 0;
    FlatU64Set k_set;
    std::vector<u64> k_small;        // deduplicated pool values <= kSmallCap (sorted/capped)
    std::vector<D1Entry> d1_slots;   // open-addressed hash table for D1(k_small)
    size_t d1_mask = 0;
    size_t d1_count = 0;

    void clear_d1(size_t cap_pow2 = 65536) {
        size_t cap = 4096;
        while (cap < cap_pow2) cap <<= 1;
        if (cap > 262144) cap = 262144;
        d1_slots.assign(cap, D1Entry{});
        d1_mask = cap - 1;
        d1_count = 0;
    }

    inline bool insert_d1(u64 val, u64 a, u64 b, char op) noexcept {
        if (val == 0 || val > limit || k_set.contains(val)) return false;
        if ((d1_count + 1) * 10 >= d1_slots.size() * 7) return false;
        size_t idx = FlatU64Set::hash_u64(val) & d1_mask;
        while (true) {
            auto& s = d1_slots[idx];
            if (s.key == 0) {
                s.key = val;
                s.a = a;
                s.b = b;
                s.op = op;
                ++d1_count;
                return true;
            }
            if (s.key == val) return false;
            idx = (idx + 1) & d1_mask;
        }
    }

    inline const D1Entry* find_d1(u64 val) const noexcept {
        if (val == 0 || d1_slots.empty()) return nullptr;
        size_t idx = FlatU64Set::hash_u64(val) & d1_mask;
        while (true) {
            const auto& s = d1_slots[idx];
            if (s.key == val) return &s;
            if (s.key == 0) return nullptr;
            idx = (idx + 1) & d1_mask;
        }
    }

    inline bool has_k(u64 v) const noexcept {
        return v > 0 && k_set.contains(v);
    }

    inline void add_pair_to_d1(u64 a, u64 b) noexcept {
        u64 r = 0;
        if (safe_add(a, b, limit, r) && r <= (1ULL << 34)) insert_d1(r, a, b, '+');
        if (a > b && safe_sub(a, b, limit, r)) insert_d1(r, a, b, '-');
        else if (b > a && safe_sub(b, a, limit, r)) insert_d1(r, b, a, '-');
        if (a > 1 && b > 1 && safe_mul(a, b, limit, r) && r <= (1ULL << 36)) insert_d1(r, a, b, '*');
        if (a >= b && b > 1 && a % b == 0) insert_d1(a / b, a, b, '/');
        else if (b > a && a > 1 && b % a == 0) insert_d1(b / a, b, a, '/');
    }

    void build_from_pool(const ValuePool& pool, u64 value_limit) {
        limit = value_limit;
        k_set.init(std::max<size_t>(pool.vals.size() * 2 + 64, 256));
        k_small.clear();
        k_small.reserve(kMaxSmallK);

        std::vector<u64> cand_small;
        cand_small.reserve(pool.vals.size());
        for (u64 v : pool.vals) {
            if (v == 0 || v > limit) continue;
            k_set.insert(v);
            if (v <= kSmallCap) cand_small.push_back(v);
        }
        // Keep smallest + most recent values up to kMaxSmallK
        if (cand_small.size() > kMaxSmallK) {
            // Keep first 128 smallest + last 64 newest
            std::vector<u64> sorted_c = cand_small;
            std::sort(sorted_c.begin(), sorted_c.end());
            std::unordered_set<u64> picked;
            picked.reserve(kMaxSmallK * 2);
            for (size_t i = 0; i < sorted_c.size() && k_small.size() < 128; ++i) {
                if (picked.insert(sorted_c[i]).second) k_small.push_back(sorted_c[i]);
            }
            for (size_t i = cand_small.size(); i > 0 && k_small.size() < kMaxSmallK; --i) {
                u64 v = cand_small[i - 1];
                if (picked.insert(v).second) k_small.push_back(v);
            }
        } else {
            k_small = std::move(cand_small);
        }
        std::sort(k_small.begin(), k_small.end());
        k_small.erase(std::unique(k_small.begin(), k_small.end()), k_small.end());

        size_t est_d1 = std::max<size_t>(8192, k_small.size() * k_small.size() * 2);
        clear_d1(est_d1);

        // Self-division unit 1
        if (!pool.starts.empty() && !k_set.contains(1) && limit >= 1) {
            insert_d1(1, pool.starts[0], pool.starts[0], '/');
        }
        for (size_t i = 0; i < k_small.size(); ++i) {
            u64 a = k_small[i];
            for (size_t j = i; j < k_small.size(); ++j) {
                add_pair_to_d1(a, k_small[j]);
            }
        }
    }

    // Incrementally add a newly emitted value into K and expand its 1-op closure against k_small!
    void promote(u64 v) {
        if (v == 0 || v > limit || k_set.contains(v)) return;
        k_set.insert(v);
        if (v <= kSmallCap && k_small.size() < kMaxSmallK) {
            k_small.push_back(v);
            for (u64 u : k_small) {
                add_pair_to_d1(v, u);
            }
        }
    }
};

struct OffsetPlan {
    int cost = 99;
    // Steps to emit in order (each is (a, b, op, res)); up to 3 steps
    int n_steps = 0;
    std::array<u64, 3> sa{};
    std::array<u64, 3> sb{};
    std::array<char, 3> sop{};
    std::array<u64, 3> sres{};

    void push(u64 a, u64 b, char op, u64 res) noexcept {
        if (n_steps < 3) {
            sa[static_cast<size_t>(n_steps)] = a;
            sb[static_cast<size_t>(n_steps)] = b;
            sop[static_cast<size_t>(n_steps)] = op;
            sres[static_cast<size_t>(n_steps)] = res;
            ++n_steps;
        }
    }
};

// Exact 0/1/2/3-op residual planner over DagOffsetBank (K U D1(K))!
inline OffsetPlan plan_offset_v4(u64 r,
                                 const DagOffsetBank& bank,
                                 int max_cost = 3) {
    OffsetPlan pl;
    if (r == 0 || r > bank.limit) return pl;

    // 0-op: r in K
    if (bank.has_k(r)) {
        pl.cost = 0;
        return pl;
    }
    if (max_cost <= 0) return pl;

    // 1-op: r in D1(K)
    if (const D1Entry* e = bank.find_d1(r)) {
        pl.cost = 1;
        pl.push(e->a, e->b, e->op, r);
        return pl;
    }
    if (max_cost <= 1) return pl;

    // 2-op: r = u op c  with u in D1(K), c in k_small
    // Covers: a*b +- c, (a +- c)*b, a +- b +- c, (a*b)/c, (a +- b)/c!
    for (u64 c : bank.k_small) {
        u64 u = 0;
        // r = u + c  => u = r - c
        if (safe_sub(r, c, bank.limit, u)) {
            if (const D1Entry* e = bank.find_d1(u)) {
                pl.cost = 2;
                pl.push(e->a, e->b, e->op, u);
                pl.push(u, c, '+', r);
                return pl;
            }
        }
        // r = u - c  => u = r + c
        if (safe_add(r, c, bank.limit, u)) {
            if (const D1Entry* e = bank.find_d1(u)) {
                pl.cost = 2;
                pl.push(e->a, e->b, e->op, u);
                pl.push(u, c, '-', r);
                return pl;
            }
        }
        // r = c - u  => u = c - r
        if (c > r && safe_sub(c, r, bank.limit, u)) {
            if (const D1Entry* e = bank.find_d1(u)) {
                pl.cost = 2;
                pl.push(e->a, e->b, e->op, u);
                pl.push(c, u, '-', r);
                return pl;
            }
        }
        // r = u * c  => u = r / c
        if (c > 1 && r % c == 0) {
            u = r / c;
            if (const D1Entry* e = bank.find_d1(u)) {
                pl.cost = 2;
                pl.push(e->a, e->b, e->op, u);
                pl.push(u, c, '*', r);
                return pl;
            }
        }
        // r = u / c  => u = r * c
        if (c > 1 && safe_mul(r, c, bank.limit, u)) {
            if (const D1Entry* e = bank.find_d1(u)) {
                pl.cost = 2;
                pl.push(e->a, e->b, e->op, u);
                pl.push(u, c, '/', r);
                return pl;
            }
        }
    }
    if (max_cost <= 2) return pl;

    // 3-op: r = q * c +- d  where c in k_small (c >= 3), AND:
    //   Case A: q in D1(K) and d in K  (step1: q, step2: q*c, step3: q*c +- d)
    //   Case B: q in K and d in D1(K)  (step1: q*c, step2: d, step3: q*c +- d)
    //   Case C: r = u +- v where v in k_small and u = q * c (checked via divmod!)
    for (u64 c : bank.k_small) {
        if (c < 3 || c > r * 2) continue;
        u64 q = r / c;
        u64 rem = r - q * c;
        // Check floor (q * c + rem) and ceil ((q+1) * c - (c - rem))
        for (int sgn = 0; sgn < 2; ++sgn) {
            u64 qq = (sgn == 0) ? q : (q + 1);
            u64 dd = (sgn == 0) ? rem : (c - rem);
            if (qq <= 1 || dd == 0) continue;
            u64 prod = 0;
            if (!safe_mul(qq, c, bank.limit, prod)) continue;
            char fop = (sgn == 0) ? '+' : '-';

            if (bank.has_k(dd)) {
                if (const D1Entry* eq = bank.find_d1(qq)) {
                    pl.cost = 3;
                    pl.push(eq->a, eq->b, eq->op, qq);
                    pl.push(qq, c, '*', prod);
                    pl.push(prod, dd, fop, r);
                    return pl;
                }
            }
            if (bank.has_k(qq)) {
                if (const D1Entry* ed = bank.find_d1(dd)) {
                    pl.cost = 3;
                    pl.push(qq, c, '*', prod);
                    pl.push(ed->a, ed->b, ed->op, dd);
                    pl.push(prod, dd, fop, r);
                    return pl;
                }
            }
        }
        // Also check r = (q * c) * k  where r % c == 0 and r/c is 2-op? (fast check for small c)
        if (r % c == 0) {
            u64 qx = r / c;
            // Check if qx = u +- d with u in D1(K), d in k_small (limit scan to small d <= 64)
            for (u64 d : bank.k_small) {
                if (d > 256) break;
                u64 u = 0;
                if (safe_sub(qx, d, bank.limit, u)) {
                    if (const D1Entry* eu = bank.find_d1(u)) {
                        pl.cost = 3;
                        pl.push(eu->a, eu->b, eu->op, u);
                        pl.push(u, d, '+', qx);
                        pl.push(qx, c, '*', r);
                        return pl;
                    }
                }
                if (safe_add(qx, d, bank.limit, u)) {
                    if (const D1Entry* eu = bank.find_d1(u)) {
                        pl.cost = 3;
                        pl.push(eu->a, eu->b, eu->op, u);
                        pl.push(u, d, '-', qx);
                        pl.push(qx, c, '*', r);
                        return pl;
                    }
                }
            }
        }
    }

    // 3-op Case D: r = u +- v where v in D1(K) and u = a +- b? Check small shifts d in {1..32}
    // If r +- d is 2-op (and d in K already checked above), check r = q * (c +- 1) +- d
    return pl;
}

// Estimate true DAG-bank encoding cost of a positive integer r (used in hub shift tuning & scoring).
inline double est_offset_cost_v4(u64 r,
                                 const DagOffsetBank& bank,
                                 const SmallCostTable& tbl,
                                 int max_exact_depth = 2) {
    if (r == 0) return 0.0;
    if (bank.has_k(r)) return 0.0;
    if (bank.find_d1(r) != nullptr) return 1.0;
    if (max_exact_depth >= 2) {
        auto pl = plan_offset_v4(r, bank, max_exact_depth);
        if (pl.cost <= max_exact_depth) return static_cast<double>(pl.cost);
    }
    if (r <= SmallCostTable::MAX_SMALL && tbl.dist[r] < 255) {
        return std::min(static_cast<double>(tbl.dist[r]), 1.0 + 0.35 * bit_len(r));
    }
    return 1.6 + 0.36 * bit_len(r);
}

// Emit an OffsetPlan into ValuePool and promote all newly produced values into DagOffsetBank.
inline bool emit_offset_plan_v4(ValuePool& pool,
                                DagOffsetBank& bank,
                                const OffsetPlan& pl) {
    if (pl.cost == 0) return true;
    if (pl.cost >= 90 || pl.n_steps <= 0) return false;
    for (int i = 0; i < pl.n_steps; ++i) {
        u64 a = pl.sa[static_cast<size_t>(i)];
        u64 b = pl.sb[static_cast<size_t>(i)];
        char op = pl.sop[static_cast<size_t>(i)];
        u64 res = pl.sres[static_cast<size_t>(i)];
        if (pool.has(res)) {
            bank.promote(res);
            continue;
        }
        bool ok = false;
        if (op == '+') ok = pool.emit_add(a, b);
        else if (op == '-') ok = pool.emit_sub(a, b);
        else if (op == '*') ok = pool.emit_mul(a, b);
        else if (op == '/') ok = pool.emit_div(a, b);
        if (!ok) return false;
        bank.promote(res);
    }
    return true;
}

// Emit a single residual/offset r using DagOffsetBank (0/1/2/3-op), falling back to Bank-Beam / ensure_value.
inline bool emit_offset_smart_v4(ValuePool& pool,
                                 DagOffsetBank& bank,
                                 BankContext& ctx,
                                 const SmallCostTable& tbl,
                                 u64 r,
                                 int beam_width = 18) {
    if (r == 0 || r > pool.limit) return false;
    if (pool.has(r)) {
        bank.promote(r);
        return true;
    }
    auto pl = plan_offset_v4(r, bank, 3);
    if (pl.cost <= 3 && emit_offset_plan_v4(pool, bank, pl) && pool.has(r)) {
        return true;
    }
    size_t before_sz = pool.vals.size();
    if (r <= SmallCostTable::MAX_SMALL && tbl.dist[r] <= 4) {
        if (pool.build_from_small_table(r, tbl) && pool.has(r)) {
            for (size_t i = before_sz; i < pool.vals.size(); ++i) bank.promote(pool.vals[i]);
            return true;
        }
    }
    int bb = synthesize_via_bank_beam(pool, ctx, tbl, r, beam_width, 10, true);
    if (bb > 0 && bb <= 6) {
        synthesize_via_bank_beam(pool, ctx, tbl, r, beam_width, 10, false);
        if (pool.has(r)) {
            for (size_t i = before_sz; i < pool.vals.size(); ++i) bank.promote(pool.vals[i]);
            return true;
        }
    }
    pool.ensure_value(r, tbl);
    for (size_t i = before_sz; i < pool.vals.size(); ++i) bank.promote(pool.vals[i]);
    return pool.has(r);
}

// Jointly emit a batch of offsets / leaves in greedy minimum-marginal-cost order,
// dynamically updating DagOffsetBank so every emitted offset immediately compresses the rest!
inline void emit_offsets_joint_v4(ValuePool& pool,
                                  DagOffsetBank& bank,
                                  BankContext& ctx,
                                  const SmallCostTable& tbl,
                                  const std::vector<u64>& raw_offsets,
                                  int beam_width = 18) {
    std::vector<u64> pending;
    pending.reserve(raw_offsets.size());
    for (u64 v : raw_offsets) {
        if (v >= 1 && v <= pool.limit && !pool.has(v)) pending.push_back(v);
    }
    if (pending.empty()) return;
    std::sort(pending.begin(), pending.end());
    pending.erase(std::unique(pending.begin(), pending.end()), pending.end());

    // Pre-harvest shared pairwise GCDs >= 7 and shared small ratios among pending offsets!
    if (pending.size() >= 3 && pending.size() <= 80) {
        std::unordered_map<u64, int> gfreq;
        for (size_t i = 0; i < pending.size(); ++i) {
            for (size_t j = i + 1; j < pending.size(); ++j) {
                u64 g = std::gcd(pending[i], pending[j]);
                if (g >= 11 && g <= 65536 && !pool.has(g)) {
                    gfreq[g]++;
                }
            }
        }
        std::vector<std::pair<int, u64>> best_g;
        for (const auto& [g, cnt] : gfreq) {
            if (cnt >= 2) best_g.emplace_back(cnt, g);
        }
        std::sort(best_g.rbegin(), best_g.rend());
        for (size_t i = 0; i < std::min<size_t>(best_g.size(), 3); ++i) {
            emit_offset_smart_v4(pool, bank, ctx, tbl, best_g[i].second, beam_width);
        }
    }

    while (!pending.empty()) {
        // 1. Drain all 0-op and 1-op hits first!
        bool drained = true;
        while (drained && !pending.empty()) {
            drained = false;
            for (size_t i = 0; i < pending.size(); ) {
                u64 r = pending[i];
                if (pool.has(r)) {
                    bank.promote(r);
                    pending[i] = pending.back();
                    pending.pop_back();
                    drained = true;
                    continue;
                }
                if (const D1Entry* e = bank.find_d1(r)) {
                    OffsetPlan pl;
                    pl.cost = 1;
                    pl.push(e->a, e->b, e->op, r);
                    if (emit_offset_plan_v4(pool, bank, pl) && pool.has(r)) {
                        pending[i] = pending.back();
                        pending.pop_back();
                        drained = true;
                        continue;
                    }
                }
                ++i;
            }
        }
        if (pending.empty()) break;

        // 2. Pick the pending offset with lowest exact cost (breaking ties by # other pending offsets it unlocks!)
        size_t best_idx = 0;
        double best_sc = 1e9;
        OffsetPlan best_pl;
        for (size_t i = 0; i < pending.size(); ++i) {
            u64 r = pending[i];
            auto pl = plan_offset_v4(r, bank, 3);
            double sc = (pl.cost <= 3)
                            ? static_cast<double>(pl.cost)
                            : est_offset_cost_v4(r, bank, tbl, 0);
            // Synergy bonus: does r help another pending offset via 1-op diff or exact multiple?
            int syn = 0;
            if (pending.size() <= 64) {
                for (size_t j = 0; j < pending.size(); ++j) {
                    if (i == j) continue;
                    u64 o = pending[j];
                    u64 d = (o > r) ? (o - r) : (r - o);
                    if (bank.has_k(d) || bank.find_d1(d) != nullptr) ++syn;
                    else if (r > 1 && o % r == 0 && bank.has_k(o / r)) ++syn;
                }
            }
            sc -= 0.35 * static_cast<double>(std::min(syn, 4));
            if (sc < best_sc || (std::abs(sc - best_sc) < 1e-6 && r < pending[best_idx])) {
                best_sc = sc;
                best_idx = i;
                best_pl = pl;
            }
        }

        u64 chosen = pending[best_idx];
        pending[best_idx] = pending.back();
        pending.pop_back();

        if (best_pl.cost <= 3) {
            emit_offset_plan_v4(pool, bank, best_pl);
        }
        if (!pool.has(chosen)) {
            emit_offset_smart_v4(pool, bank, ctx, tbl, chosen, beam_width);
        }
    }
}

// ============================================================================
// Post-Build DAG-Wide Local Polish (Triwalk-Style Shared-Hub Shift & Cone-LNS)
// ============================================================================
// Takes a verified CompiledProgram and tries:
//  1) Fast shared-hub shift swaps: for every non-target shared node H (use_cnt >= 2),
//     test replacing H with H + delta (delta in [-16..16] or nearby target shifts)
//     if pruning + 48-reg scheduling strictly reduces total ops!
//  2) Full DAG-bank 1-target exclusive-chain replacement using DagOffsetBank
//     (exact 0/1/2/3-op and (u +- d)*m +- e over ALL non-exclusive values!).
inline bool polish_compiled_v4(const santa2026::Puzzle& puzzle,
                               CompiledProgram& best,
                               double budget_ms = 140.0,
                               u64 seed = 2026,
                               bool verbose = false) {
    if (!best.valid || best.program.empty()) return false;
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    const u64 limit = static_cast<u64>(puzzle.value_limit);
    std::vector<u64> starts;
    for (int64_t v : puzzle.starting_values) starts.push_back(static_cast<u64>(v));
    std::vector<u64> targets;
    std::unordered_set<u64> target_set;
    for (int64_t v : puzzle.targets) {
        u64 uv = static_cast<u64>(v);
        targets.push_back(uv);
        target_set.insert(uv);
    }
    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);

    bool improved_any = false;

    for (int pass = 0; pass < 2 && elapsed_ms() < budget_ms * 0.90; ++pass) {
        bool pass_imp = false;
        ExecutedDag dag = trace_program_dag(puzzle, best.program);
        const int N = static_cast<int>(dag.vals.size());

        // Compute target exclusive cones exactly as in lns_pool.hpp
        std::vector<int> target_nodes;
        for (u64 t : targets) {
            auto it = dag.val_to_first_node.find(t);
            if (it != dag.val_to_first_node.end()) target_nodes.push_back(it->second);
        }
        if (target_nodes.empty()) break;

        // Identify exclusive cone size per target
        std::vector<std::vector<int>> t_cones(target_nodes.size());
        for (size_t ti = 0; ti < target_nodes.size(); ++ti) {
            std::vector<uint8_t> other_need(static_cast<size_t>(N), 0);
            std::vector<int> st;
            for (size_t tj = 0; tj < target_nodes.size(); ++tj) {
                if (tj == ti) continue;
                int u = target_nodes[tj];
                if (!other_need[static_cast<size_t>(u)]) {
                    other_need[static_cast<size_t>(u)] = 1;
                    st.push_back(u);
                }
            }
            while (!st.empty()) {
                int u = st.back();
                st.pop_back();
                int a = dag.pa[static_cast<size_t>(u)];
                int b = dag.pb[static_cast<size_t>(u)];
                if (a >= 0 && !other_need[static_cast<size_t>(a)]) {
                    other_need[static_cast<size_t>(a)] = 1;
                    st.push_back(a);
                }
                if (b >= 0 && !other_need[static_cast<size_t>(b)]) {
                    other_need[static_cast<size_t>(b)] = 1;
                    st.push_back(b);
                }
            }
            // Nodes needed by ti and NOT by other_need (excluding starts)
            std::vector<uint8_t> vis(static_cast<size_t>(N), 0);
            st.push_back(target_nodes[ti]);
            vis[static_cast<size_t>(target_nodes[ti])] = 1;
            while (!st.empty()) {
                int u = st.back();
                st.pop_back();
                if (!dag.is_start[static_cast<size_t>(u)] && !other_need[static_cast<size_t>(u)]) {
                    t_cones[ti].push_back(u);
                }
                int a = dag.pa[static_cast<size_t>(u)];
                int b = dag.pb[static_cast<size_t>(u)];
                if (a >= 0 && !vis[static_cast<size_t>(a)]) {
                    vis[static_cast<size_t>(a)] = 1;
                    st.push_back(a);
                }
                if (b >= 0 && !vis[static_cast<size_t>(b)]) {
                    vis[static_cast<size_t>(b)] = 1;
                    st.push_back(b);
                }
            }
        }

        // Order targets by descending exclusive cone size (>= 3 ops!)
        std::vector<size_t> order(target_nodes.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return t_cones[a].size() > t_cones[b].size();
        });

        for (size_t oi = 0; oi < order.size() && elapsed_ms() < budget_ms * 0.88; ++oi) {
            size_t ti = order[oi];
            int excl_sz = static_cast<int>(t_cones[ti].size());
            if (excl_sz < 3) break;
            u64 T = dag.vals[static_cast<size_t>(target_nodes[ti])];

            std::vector<uint8_t> is_excl(static_cast<size_t>(N), 0);
            for (int u : t_cones[ti]) is_excl[static_cast<size_t>(u)] = 1;

            // Build V_other pool and DagOffsetBank
            ValuePool vp_other(starts, limit);
            std::vector<u64> big_other;
            for (int u = 0; u < N; ++u) {
                if (!is_excl[static_cast<size_t>(u)]) {
                    u64 v = dag.vals[static_cast<size_t>(u)];
                    if (v >= 1 && v <= limit) {
                        if (vp_other.vset.insert(v).second) vp_other.vals.push_back(v);
                        if (v >= 64) big_other.push_back(v);
                    }
                }
            }
            DagOffsetBank bank;
            bank.build_from_pool(vp_other, limit);

            // Search for a strictly cheaper synthesis (< excl_sz ops) of T using:
            //   (a) Direct DagOffsetBank plan (cost <= min(3, excl_sz - 1))
            //   (b) Pre-mul perturbed hub: T = m * (H +- d_pre) +- d_post with H in big_other, m in K U D1!
            //   (c) Direct hub + DagOffsetBank residual: T = m * H +- r with r in K U D1 U D2!
            std::vector<u64> best_added;
            int best_new_ops = excl_sz;

            auto try_plan = [&](const std::vector<u64>& added, int ops_est) {
                if (ops_est < best_new_ops) {
                    best_new_ops = ops_est;
                    best_added = added;
                }
            };

            // (a) Direct DagOffsetBank
            {
                auto pl = plan_offset_v4(T, bank, std::min(3, best_new_ops - 1));
                if (pl.cost < best_new_ops) {
                    std::vector<u64> add;
                    for (int k = 0; k < pl.n_steps; ++k) add.push_back(pl.sres[static_cast<size_t>(k)]);
                    try_plan(add, pl.cost);
                }
            }

            // (b) & (c) Scan big anchors H in big_other for T = m*(H +- d_pre) +- d_post or m*H +- r
            if (best_new_ops >= 3) {
                for (u64 H : big_other) {
                    if (T * 2 < H) continue;
                    u64 q = 0;
                    i64 r = 0;
                    signed_divmod_safe(T, H, limit, q, r);
                    if (q == 0) continue;

                    // Case 1: T = q * H +- |r|
                    int q_ops = (q == 1) ? 0 : (bank.has_k(q) ? 0 : (bank.find_d1(q) != nullptr ? 1 : 99));
                    if (q_ops < 99) {
                        u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                        int base_ops = (q == 1) ? 0 : (q_ops + 1); // build q (if D1), then q*H
                        int rem_budget = best_new_ops - 1 - base_ops - (ar > 0 ? 1 : 0);
                        if (rem_budget >= 0) {
                            OffsetPlan rpl;
                            if (ar == 0) rpl.cost = 0;
                            else rpl = plan_offset_v4(ar, bank, std::min(2, rem_budget));
                            int tot = base_ops + (ar > 0 ? (rpl.cost + 1) : 0);
                            if (tot < best_new_ops) {
                                std::vector<u64> add;
                                if (q > 1) {
                                    if (!bank.has_k(q)) add.push_back(q);
                                    add.push_back(q * H);
                                }
                                for (int k = 0; k < rpl.n_steps; ++k) add.push_back(rpl.sres[static_cast<size_t>(k)]);
                                add.push_back(T);
                                try_plan(add, tot);
                            }
                        }
                    }

                    // Case 2: Pre-multiplication perturbed hub T = q * (H + d_pre) + d_post!
                    if (q >= 2 && q_ops <= 1) {
                        i64 sq = static_cast<i64>(q);
                        i64 d0 = (r >= 0) ? (r + sq / 2) / sq : -((-r + sq / 2) / sq);
                        for (i64 dd = d0 - 1; dd <= d0 + 1; ++dd) {
                            if (dd == 0) continue;
                            bool h_ok = (dd > 0) ? (H <= limit - static_cast<u64>(dd))
                                                 : (H > static_cast<u64>(-dd));
                            if (!h_ok) continue;
                            u64 H2 = (dd > 0) ? (H + static_cast<u64>(dd)) : (H - static_cast<u64>(-dd));
                            u128 qH2 = static_cast<u128>(q) * H2;
                            if (qH2 == 0 || qH2 > limit) continue;
                            i64 e = r - dd * sq;
                            u64 ad = static_cast<u64>(dd > 0 ? dd : -dd);
                            u64 ae = static_cast<u64>(e >= 0 ? e : -e);

                            int d_ops = bank.has_k(H2) ? 0
                                      : (bank.has_k(ad) ? 1 : (bank.find_d1(ad) != nullptr ? 2 : 99));
                            if (d_ops >= 99) continue;
                            int e_ops = (ae == 0) ? 0
                                      : (bank.has_k(ae) ? 1 : (bank.find_d1(ae) != nullptr ? 2 : 99));
                            if (e_ops >= 99) continue;

                            int tot = d_ops + q_ops + 1 + e_ops;
                            if (tot < best_new_ops) {
                                std::vector<u64> add;
                                if (!bank.has_k(H2)) {
                                    if (!bank.has_k(ad)) add.push_back(ad);
                                    add.push_back(H2);
                                }
                                if (!bank.has_k(q)) add.push_back(q);
                                add.push_back(static_cast<u64>(qH2));
                                if (ae > 0) {
                                    if (!bank.has_k(ae)) add.push_back(ae);
                                    add.push_back(T);
                                }
                                try_plan(add, tot);
                            }
                        }
                    }
                }
            }

            if (best_new_ops < excl_sz && !best_added.empty()) {
                std::vector<u64> cand_vals = vp_other.vals;
                for (u64 v : best_added) cand_vals.push_back(v);
                auto pruned = prune_value_set(spec, cand_vals);
                std::unordered_set<u64> sset(starts.begin(), starts.end());
                size_t est_n = 0;
                for (u64 pv : pruned) if (!sset.count(pv)) ++est_n;
                if (static_cast<int>(est_n) < best.ops) {
                    auto cp = compile_and_verify(puzzle, pruned, best.strategy + "+p4", 40.0, seed + oi, false);
                    if (cp.valid && cp.ops < best.ops) {
                        if (verbose) {
                            std::cerr << "   [PolishV4 p" << pass << "] T=" << T << " " << best.ops
                                      << " -> " << cp.ops << " (-" << (best.ops - cp.ops)
                                      << ", pk=" << cp.peak_regs << ")\n";
                        }
                        best = std::move(cp);
                        improved_any = true;
                        pass_imp = true;
                        break; // restart pass with fresh DAG trace
                    }
                }
            }
        }
        if (!pass_imp) break;
    }

    return improved_any;
}

}  // namespace struct_solver
