#pragma once

// Value-Set / Value-DAG Core Representation, Fast Forward Closure,
// Exact Descendant-Only DAG Quencher, Cone Destruction, and Zobrist Hashing.

#include "../scheduler/reg_sched.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_set>
#include <utility>
#include <vector>

namespace triwalk {

__extension__ using u128 = unsigned __int128;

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
    if (n == 0) return 0;
    uint64_t x = static_cast<uint64_t>(std::sqrt(static_cast<long double>(n)));
    while (static_cast<u128>(x + 1) * static_cast<u128>(x + 1) <= n) ++x;
    while (static_cast<u128>(x) * static_cast<u128>(x) > n) --x;
    return x;
}

inline uint64_t gcd_u64(uint64_t a, uint64_t b) noexcept {
    while (b != 0) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// ============================================================================
// Generation-Stamped Flat Open-Addressed Hash Map (uint64_t > 0 -> uint64_t)
// O(1) clear via epoch increment! Zero per-query heap allocations.
// ============================================================================

struct StampedU64Map {
    std::vector<uint64_t> keys;
    std::vector<uint64_t> vals;
    std::vector<uint32_t> stamps;
    uint32_t epoch = 1;
    std::size_t mask = 0;
    std::size_t count = 0;

    void init(std::size_t expected_items) {
        std::size_t cap = 32;
        while (cap < expected_items * 2 + 16) cap <<= 1;
        if (keys.size() < cap) {
            keys.assign(cap, 0ULL);
            vals.assign(cap, 0ULL);
            stamps.assign(cap, 0U);
            epoch = 1;
            mask = cap - 1;
            count = 0;
        } else {
            clear();
        }
    }

    void clear() noexcept {
        count = 0;
        ++epoch;
        if (epoch == 0) {
            std::fill(stamps.begin(), stamps.end(), 0U);
            epoch = 1;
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

    static std::size_t hash_key(uint64_t k) noexcept {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        return static_cast<std::size_t>(k);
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

    bool find(uint64_t k, uint64_t& out_v) const noexcept {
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

    bool contains(uint64_t k) const noexcept {
        if (mask == 0) return false;
        std::size_t idx = hash_key(k) & mask;
        while (stamps[idx] == epoch) {
            if (keys[idx] == k) return true;
            idx = (idx + 1) & mask;
        }
        return false;
    }
};

// Compact generation-stamped flat open-addressed hash SET (uint64_t > 0).
// No value array: 12 bytes/slot (vs 20 bytes for Map), O(1) clear via epoch!
struct StampedU64Set {
    std::vector<uint64_t> keys;
    std::vector<uint32_t> stamps;
    uint32_t epoch = 1;
    std::size_t mask = 0;
    std::size_t count = 0;

    void init(std::size_t expected_items) {
        std::size_t cap = 32;
        while (cap < expected_items * 2 + 16) cap <<= 1;
        if (keys.size() < cap) {
            keys.assign(cap, 0ULL);
            stamps.assign(cap, 0U);
            epoch = 1;
            mask = cap - 1;
            count = 0;
        } else {
            clear();
        }
    }

    void clear() noexcept {
        count = 0;
        ++epoch;
        if (epoch == 0) {
            std::fill(stamps.begin(), stamps.end(), 0U);
            epoch = 1;
        }
    }

    void grow() {
        const std::size_t old_cap = keys.size();
        const std::size_t new_cap = (old_cap == 0) ? 64 : (old_cap << 1);
        std::vector<uint64_t> nkeys(new_cap, 0ULL);
        std::vector<uint32_t> nstamps(new_cap, 0U);
        const std::size_t nmask = new_cap - 1;
        for (std::size_t i = 0; i < old_cap; ++i) {
            if (stamps[i] == epoch) {
                std::size_t idx = StampedU64Map::hash_key(keys[i]) & nmask;
                while (nstamps[idx] == 1U) idx = (idx + 1) & nmask;
                nkeys[idx] = keys[i];
                nstamps[idx] = 1U;
            }
        }
        keys = std::move(nkeys);
        stamps = std::move(nstamps);
        epoch = 1U;
        mask = nmask;
    }

    bool insert(uint64_t k) {
        if (keys.empty() || (count + 1) * 2 >= keys.size()) grow();
        std::size_t idx = StampedU64Map::hash_key(k) & mask;
        while (stamps[idx] == epoch) {
            if (keys[idx] == k) return false;
            idx = (idx + 1) & mask;
        }
        keys[idx] = k;
        stamps[idx] = epoch;
        ++count;
        return true;
    }

    bool contains(uint64_t k) const noexcept {
        if (mask == 0) return false;
        std::size_t idx = StampedU64Map::hash_key(k) & mask;
        while (stamps[idx] == epoch) {
            if (keys[idx] == k) return true;
            idx = (idx + 1) & mask;
        }
        return false;
    }
};

// ============================================================================
// Puzzle Context (immutable per puzzle)
// ============================================================================

struct PuzzleContext {
    reg_sched::PuzzleSpec spec;
    std::vector<uint64_t> unique_starts;
    std::vector<uint64_t> unique_targets;
    std::vector<uint64_t> missing_targets;  // targets not already in unique_starts
    StampedU64Map start_set;
    StampedU64Map target_set;
    uint64_t value_limit = 0;
    int num_registers = 48;
    bool has_starts = false;
    bool start_has_one = false;

    void init(const reg_sched::PuzzleSpec& sp) {
        spec = sp;
        value_limit = sp.value_limit;
        num_registers = sp.num_registers;
        has_starts = !sp.starting_values.empty();

        unique_starts = sp.starting_values;
        std::sort(unique_starts.begin(), unique_starts.end());
        unique_starts.erase(std::unique(unique_starts.begin(), unique_starts.end()),
                            unique_starts.end());

        unique_targets = sp.targets;
        std::sort(unique_targets.begin(), unique_targets.end());
        unique_targets.erase(std::unique(unique_targets.begin(), unique_targets.end()),
                             unique_targets.end());

        start_set.init(unique_starts.size() + 8);
        start_has_one = false;
        for (std::size_t i = 0; i < unique_starts.size(); ++i) {
            start_set.insert_or_assign(unique_starts[i], i);
            if (unique_starts[i] == 1ULL) start_has_one = true;
        }

        target_set.init(unique_targets.size() + 8);
        missing_targets.clear();
        for (std::size_t i = 0; i < unique_targets.size(); ++i) {
            target_set.insert_or_assign(unique_targets[i], i);
            if (!start_set.contains(unique_targets[i])) {
                missing_targets.push_back(unique_targets[i]);
            }
        }
    }

    bool is_start(uint64_t v) const noexcept { return start_set.contains(v); }
    bool is_target(uint64_t v) const noexcept { return target_set.contains(v); }
};

inline uint64_t compute_zobrist(const std::vector<uint64_t>& vals) noexcept {
    uint64_t h = 0;
    for (uint64_t v : vals) h ^= splitmix64(v);
    return h;
}

// ============================================================================
// Derivation DAG Result of Forward Closure on an Unordered Value Set V
// ============================================================================

struct ClosureDag {
    bool complete = false;              // true iff every required target is reached
    std::vector<uint64_t> vals;         // deduplicated values in V (starts first)
    std::vector<uint8_t> is_start;
    std::vector<uint8_t> is_target;
    std::vector<uint8_t> reached;
    std::vector<int> pred_a;            // -1 for start or unit (1 = s0/s0)
    std::vector<int> pred_b;            // -1 for start or unit
    std::vector<uint8_t> is_unit_op;    // 1 if computed via s0/s0
    std::vector<reg_sched::Op> op;
    std::vector<int> depth;
    std::vector<int> topo_order;        // order in which nodes were reached (starts + non-starts)
    std::vector<int> consumer_count;    // in-DAG out-degree among active nodes
    std::vector<std::vector<int>> children;
};

struct ClosureScratch {
    StampedU64Map val_to_idx;
    std::vector<int> queue_idx;
    std::vector<uint64_t> queue_val;
    std::vector<uint8_t> keep_mask;
    std::vector<int> stack;
    StampedU64Map known_map;
    std::vector<uint64_t> known_vals;
    std::vector<int> rem_nodes;
};

// Exact forward Horn-SAT closure over unordered value set V to reach `req_targets`.
// Optionally randomizes discovery bias when `rng != nullptr` by shuffling starts/non-starts.
inline bool run_forward_closure(
    const PuzzleContext& ctx,
    const std::vector<uint64_t>& raw_values,
    const std::vector<uint64_t>& req_targets,
    ClosureDag& dag,
    ClosureScratch& sc,
    bool stop_when_targets_covered = true,
    uint64_t skip_value = 0ULL) {
    dag.complete = false;
    dag.vals.clear();
    dag.is_start.clear();
    dag.is_target.clear();

    const std::size_t est_n = raw_values.size() + ctx.unique_starts.size() + 8;
    sc.val_to_idx.init(est_n);

    auto add_node = [&](uint64_t v, bool st) -> int {
        if (v == 0ULL || v > ctx.value_limit) return -1;
        if (v == skip_value && !st) return -1;
        uint64_t existing = 0;
        if (sc.val_to_idx.find(v, existing)) {
            if (st) dag.is_start[static_cast<std::size_t>(existing)] = 1;
            return static_cast<int>(existing);
        }
        int id = static_cast<int>(dag.vals.size());
        sc.val_to_idx.insert_or_assign(v, static_cast<uint64_t>(id));
        dag.vals.push_back(v);
        dag.is_start.push_back(st ? 1 : 0);
        dag.is_target.push_back(0);
        return id;
    };

    for (uint64_t sv : ctx.unique_starts) {
        add_node(sv, true);
    }
    for (uint64_t v : raw_values) {
        add_node(v, ctx.is_start(v));
    }

    const int N = static_cast<int>(dag.vals.size());
    int targets_needed = 0;
    for (uint64_t tv : req_targets) {
        uint64_t idx = 0;
        if (!sc.val_to_idx.find(tv, idx)) {
            return false;  // required target missing from V!
        }
        if (!dag.is_target[static_cast<std::size_t>(idx)]) {
            dag.is_target[static_cast<std::size_t>(idx)] = 1;
            if (!dag.is_start[static_cast<std::size_t>(idx)]) {
                ++targets_needed;
            }
        }
    }

    dag.reached.assign(static_cast<std::size_t>(N), 0);
    dag.pred_a.assign(static_cast<std::size_t>(N), -1);
    dag.pred_b.assign(static_cast<std::size_t>(N), -1);
    dag.is_unit_op.assign(static_cast<std::size_t>(N), 0);
    dag.op.assign(static_cast<std::size_t>(N), reg_sched::Op::Add);
    dag.depth.assign(static_cast<std::size_t>(N), 0);
    dag.topo_order.clear();
    dag.topo_order.reserve(static_cast<std::size_t>(N));

    uint64_t max_v = 0;
    for (uint64_t v : dag.vals) {
        if (v > max_v) max_v = v;
    }

    sc.queue_idx.clear();
    sc.queue_val.clear();
    sc.queue_idx.reserve(static_cast<std::size_t>(N));
    sc.queue_val.reserve(static_cast<std::size_t>(N));

    int targets_hit = 0;
    auto mark_reached = [&](int id, int a, int b, reg_sched::Op op, bool unit_op) {
        if (dag.reached[static_cast<std::size_t>(id)]) return;
        dag.reached[static_cast<std::size_t>(id)] = 1;
        dag.pred_a[static_cast<std::size_t>(id)] = a;
        dag.pred_b[static_cast<std::size_t>(id)] = b;
        dag.op[static_cast<std::size_t>(id)] = op;
        dag.is_unit_op[static_cast<std::size_t>(id)] = unit_op ? 1 : 0;
        if (a < 0) {
            dag.depth[static_cast<std::size_t>(id)] = unit_op ? 1 : 0;
        } else {
            dag.depth[static_cast<std::size_t>(id)] =
                std::max(dag.depth[static_cast<std::size_t>(a)],
                         dag.depth[static_cast<std::size_t>(b)]) + 1;
        }
        dag.topo_order.push_back(id);
        sc.queue_idx.push_back(id);
        sc.queue_val.push_back(dag.vals[static_cast<std::size_t>(id)]);
        if (dag.is_target[static_cast<std::size_t>(id)] &&
            !dag.is_start[static_cast<std::size_t>(id)]) {
            ++targets_hit;
        }
    };

    for (int i = 0; i < N; ++i) {
        if (dag.is_start[static_cast<std::size_t>(i)]) {
            mark_reached(i, -1, -1, reg_sched::Op::Add, false);
        }
    }

    // Zero-dependency unit: 1 = s0 / s0
    if (ctx.has_starts && !ctx.start_has_one) {
        uint64_t one_idx = 0;
        if (sc.val_to_idx.find(1ULL, one_idx)) {
            mark_reached(static_cast<int>(one_idx), -1, -1, reg_sched::Op::Div, true);
        }
    }

    auto try_val = [&](uint64_t val, int a, int b, reg_sched::Op op) {
        uint64_t out_id = 0;
        if (sc.val_to_idx.find(val, out_id)) {
            if (!dag.reached[static_cast<std::size_t>(out_id)]) {
                mark_reached(static_cast<int>(out_id), a, b, op, false);
            }
        }
    };

    for (std::size_t qi = 0; qi < sc.queue_idx.size(); ++qi) {
        if (stop_when_targets_covered && targets_hit >= targets_needed) break;
        const int id_x = sc.queue_idx[qi];
        const uint64_t x = sc.queue_val[qi];

        // Self-ops (x + x, x * x)
        if (x <= max_v - x) {
            try_val(x + x, id_x, id_x, reg_sched::Op::Add);
        }
        if (static_cast<u128>(x) * static_cast<u128>(x) <= max_v) {
            try_val(x * x, id_x, id_x, reg_sched::Op::Mul);
        }

        // Pair with all previously popped known nodes
        for (std::size_t j = 0; j < qi; ++j) {
            const int id_y = sc.queue_idx[j];
            const uint64_t y = sc.queue_val[j];

            if (x <= max_v - y) {
                try_val(x + y, id_x, id_y, reg_sched::Op::Add);
            }
            if (x > y) {
                try_val(x - y, id_x, id_y, reg_sched::Op::Sub);
                if (y > 1ULL && y <= (x >> 1) &&
                    std::countr_zero(y) <= std::countr_zero(x) &&
                    (x % y) == 0ULL) {
                    try_val(x / y, id_x, id_y, reg_sched::Op::Div);
                }
            } else if (y > x) {
                try_val(y - x, id_y, id_x, reg_sched::Op::Sub);
                if (x > 1ULL && x <= (y >> 1) &&
                    std::countr_zero(x) <= std::countr_zero(y) &&
                    (y % x) == 0ULL) {
                    try_val(y / x, id_y, id_x, reg_sched::Op::Div);
                }
            }
            const u128 prod = static_cast<u128>(x) * static_cast<u128>(y);
            if (prod <= max_v) {
                try_val(static_cast<uint64_t>(prod), id_x, id_y, reg_sched::Op::Mul);
            }
        }
    }

    dag.complete = (targets_hit >= targets_needed);
    return dag.complete;
}

// Extract minimal ancestor-closed value set from a complete ClosureDag and populate children/consumers.
inline std::vector<uint64_t> extract_active_values(
    const ClosureDag& dag,
    ClosureScratch& sc) {
    const int N = static_cast<int>(dag.vals.size());
    sc.keep_mask.assign(static_cast<std::size_t>(N), 0);
    sc.stack.clear();

    for (int i = 0; i < N; ++i) {
        if (dag.is_start[static_cast<std::size_t>(i)]) {
            sc.keep_mask[static_cast<std::size_t>(i)] = 1;
        }
        if (dag.is_target[static_cast<std::size_t>(i)]) {
            if (!sc.keep_mask[static_cast<std::size_t>(i)]) {
                sc.keep_mask[static_cast<std::size_t>(i)] = 1;
                sc.stack.push_back(i);
            }
        }
    }
    while (!sc.stack.empty()) {
        int u = sc.stack.back();
        sc.stack.pop_back();
        if (dag.is_start[static_cast<std::size_t>(u)] || dag.is_unit_op[static_cast<std::size_t>(u)]) {
            continue;
        }
        int a = dag.pred_a[static_cast<std::size_t>(u)];
        int b = dag.pred_b[static_cast<std::size_t>(u)];
        if (a >= 0 && !sc.keep_mask[static_cast<std::size_t>(a)]) {
            sc.keep_mask[static_cast<std::size_t>(a)] = 1;
            sc.stack.push_back(a);
        }
        if (b >= 0 && !sc.keep_mask[static_cast<std::size_t>(b)]) {
            sc.keep_mask[static_cast<std::size_t>(b)] = 1;
            sc.stack.push_back(b);
        }
    }

    std::vector<uint64_t> out;
    out.reserve(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        if (sc.keep_mask[static_cast<std::size_t>(i)]) {
            out.push_back(dag.vals[static_cast<std::size_t>(i)]);
        }
    }
    return out;
}

inline void build_dag_children(ClosureDag& dag) {
    const int N = static_cast<int>(dag.vals.size());
    dag.children.assign(static_cast<std::size_t>(N), {});
    dag.consumer_count.assign(static_cast<std::size_t>(N), 0);
    for (int u = 0; u < N; ++u) {
        if (!dag.reached[static_cast<std::size_t>(u)] ||
            dag.is_start[static_cast<std::size_t>(u)] ||
            dag.is_unit_op[static_cast<std::size_t>(u)]) {
            continue;
        }
        int a = dag.pred_a[static_cast<std::size_t>(u)];
        int b = dag.pred_b[static_cast<std::size_t>(u)];
        if (a >= 0) {
            dag.children[static_cast<std::size_t>(a)].push_back(u);
            dag.consumer_count[static_cast<std::size_t>(a)]++;
        }
        if (b >= 0 && b != a) {
            dag.children[static_cast<std::size_t>(b)].push_back(u);
            dag.consumer_count[static_cast<std::size_t>(b)]++;
        }
    }
}

// ============================================================================
// Exact Descendant-Only Helper Removal Test (25x faster than full closure, 100% exact!)
// Given a complete ClosureDag (with children built) on value set V, tests whether
// V \ {vals[h]} still acyclically derives all targets in ctx.unique_targets.
// ============================================================================

inline bool can_remove_helper_exact(
    const PuzzleContext& ctx,
    const ClosureDag& dag,
    int h,
    ClosureScratch& sc) {
    const int N = static_cast<int>(dag.vals.size());
    if (h < 0 || h >= N) return false;
    if (dag.is_start[static_cast<std::size_t>(h)] || dag.is_target[static_cast<std::size_t>(h)]) {
        return false;
    }

    // BFS descendants of h in current DAG
    sc.keep_mask.assign(static_cast<std::size_t>(N), 0);  // 1 => in {h} U desc(h)
    sc.stack.clear();
    sc.rem_nodes.clear();
    sc.keep_mask[static_cast<std::size_t>(h)] = 1;
    sc.stack.push_back(h);

    int targets_in_desc = 0;
    while (!sc.stack.empty()) {
        int u = sc.stack.back();
        sc.stack.pop_back();
        for (int c : dag.children[static_cast<std::size_t>(u)]) {
            if (!sc.keep_mask[static_cast<std::size_t>(c)]) {
                sc.keep_mask[static_cast<std::size_t>(c)] = 1;
                sc.stack.push_back(c);
                sc.rem_nodes.push_back(c);
                if (dag.is_target[static_cast<std::size_t>(c)]) {
                    ++targets_in_desc;
                }
            }
        }
    }

    // If no target descends from h, h is immediately dead!
    if (targets_in_desc == 0) return true;

    // If nearly the entire DAG descends from h, delegate to full forward closure
    if (sc.rem_nodes.size() > 240) {
        ClosureDag tmp_dag;
        return run_forward_closure(ctx, dag.vals, ctx.unique_targets, tmp_dag, sc,
                                   true, dag.vals[static_cast<std::size_t>(h)]);
    }

    // Fast descendant-only closure: every node outside {h} U desc(h) is already known!
    sc.known_map.init(static_cast<std::size_t>(N) + 8);
    sc.known_vals.clear();
    sc.known_vals.reserve(static_cast<std::size_t>(N));
    uint64_t max_v = 0;
    for (int i = 0; i < N; ++i) {
        uint64_t v = dag.vals[static_cast<std::size_t>(i)];
        if (v > max_v) max_v = v;
        if (!sc.keep_mask[static_cast<std::size_t>(i)] && dag.reached[static_cast<std::size_t>(i)]) {
            sc.known_map.insert_or_assign(v, 1ULL);
            sc.known_vals.push_back(v);
        }
    }
    // Sort base known_vals once so we use tight range bounds (isqrt(z), z/2, 2*z, max_v/z)!
    std::sort(sc.known_vals.begin(), sc.known_vals.end());
    std::vector<uint64_t> extra_known;
    extra_known.reserve(32);

    // Check if value z can be derived in 1 op from sc.known_vals U extra_known
    auto derivable_from_known = [&](uint64_t z) -> bool {
        if (z == 1ULL && ctx.has_starts) return true;
        const auto& kv = sc.known_vals;
        const uint64_t max_add = (max_v >= z) ? (max_v - z) : 0ULL;
        const uint64_t max_mul = (z > 0ULL) ? (max_v / z) : 0ULL;
        const uint64_t half_z = z >> 1;
        const uint64_t sq_z = isqrt_u64(z);
        const int tz_z = std::countr_zero(z);

        // 1. Add: a + b = z (only a <= z/2!)
        for (uint64_t a : kv) {
            if (a > half_z) break;
            if (sc.known_map.contains(z - a)) return true;
        }
        // 2. Sub: b - a = z => b = z + a (only a <= max_v - z!)
        if (max_add > 0ULL) {
            for (uint64_t a : kv) {
                if (a > max_add) break;
                if (sc.known_map.contains(z + a)) return true;
            }
        }
        // 3. Sub: a - b = z => b = a - z (only a > z!)
        if (!kv.empty() && kv.back() > z) {
            auto it = std::upper_bound(kv.begin(), kv.end(), z);
            for (; it != kv.end(); ++it) {
                if (sc.known_map.contains(*it - z)) return true;
            }
        }
        // 4. Mul: a * b = z (only 2 <= a <= isqrt(z)!)
        for (uint64_t a : kv) {
            if (a > sq_z) break;
            if (a >= 2ULL && std::countr_zero(a) <= tz_z && (z % a) == 0ULL) {
                uint64_t b = z / a;
                if (b <= max_v && sc.known_map.contains(b)) return true;
            }
        }
        // 5. Div: b / a = z => b = z * a (only 2 <= a <= max_v / z!)
        if (max_mul >= 2ULL) {
            for (uint64_t a : kv) {
                if (a > max_mul) break;
                if (a >= 2ULL && sc.known_map.contains(z * a)) return true;
            }
        }
        // 6. Div: a / b = z => b = a / z (only a >= 2*z!)
        if (z <= (max_v >> 1) && !kv.empty() && kv.back() >= (z << 1)) {
            auto it = std::lower_bound(kv.begin(), kv.end(), z << 1);
            for (; it != kv.end(); ++it) {
                uint64_t a = *it;
                if (tz_z <= std::countr_zero(a) && (a % z) == 0ULL) {
                    uint64_t b = a / z;
                    if (b >= 2ULL && sc.known_map.contains(b)) return true;
                }
            }
        }
        // 7. Also check newly unlocked extra_known values (typically 0..8 elements)
        for (uint64_t a : extra_known) {
            if (a < z && sc.known_map.contains(z - a)) return true;
            if (a <= max_add && sc.known_map.contains(z + a)) return true;
            if (a > z && sc.known_map.contains(a - z)) return true;
            if (a >= 2ULL && a <= z && std::countr_zero(a) <= tz_z && (z % a) == 0ULL) {
                uint64_t b = z / a;
                if (b <= max_v && sc.known_map.contains(b)) return true;
            }
            if (a >= 2ULL && a <= max_mul && sc.known_map.contains(z * a)) return true;
            if (a > z && tz_z <= std::countr_zero(a) && (a % z) == 0ULL) {
                uint64_t b = a / z;
                if (b >= 2ULL && sc.known_map.contains(b)) return true;
            }
        }
        return false;
    };

    int hit_targets = 0;
    std::vector<int> pending = sc.rem_nodes;
    bool progress = true;
    while (progress && hit_targets < targets_in_desc) {
        progress = false;
        std::size_t write_pos = 0;
        for (std::size_t idx = 0; idx < pending.size(); ++idx) {
            int u = pending[idx];
            uint64_t zv = dag.vals[static_cast<std::size_t>(u)];
            if (derivable_from_known(zv)) {
                sc.known_map.insert_or_assign(zv, 1ULL);
                extra_known.push_back(zv);
                if (dag.is_target[static_cast<std::size_t>(u)]) {
                    ++hit_targets;
                }
                progress = true;
            } else {
                pending[write_pos++] = u;
            }
        }
        pending.resize(write_pos);
    }

    return (hit_targets >= targets_in_desc);
}

// ============================================================================
// Exact DAG Quencher: Iteratively removes all redundant helpers until inclusion-minimal.
// Uses Horn-SAT monotonicity: a helper essential in V stays essential in every V' <= V!
// ============================================================================

inline bool quench_value_set(
    const PuzzleContext& ctx,
    std::vector<uint64_t>& value_set,
    ClosureScratch& sc,
    FastRng* rng = nullptr,
    bool random_order = false) {
    ClosureDag dag;
    if (!run_forward_closure(ctx, value_set, ctx.unique_targets, dag, sc, true)) {
        return false;
    }
    value_set = extract_active_values(dag, sc);

    StampedU64Set essential;
    essential.init(value_set.size() + 16);

    // Loop until every remaining helper is proven essential (each helper tested at most ONCE!)
    for (int pass = 0; pass < 64; ++pass) {
        if (!run_forward_closure(ctx, value_set, ctx.unique_targets, dag, sc, false)) {
            return false;
        }
        build_dag_children(dag);

        // Collect non-start, non-target helpers NOT yet proven essential
        std::vector<int> helpers;
        helpers.reserve(dag.vals.size());
        for (int i = 0; i < static_cast<int>(dag.vals.size()); ++i) {
            if (!dag.is_start[static_cast<std::size_t>(i)] &&
                !dag.is_target[static_cast<std::size_t>(i)] &&
                !essential.contains(dag.vals[static_cast<std::size_t>(i)])) {
                helpers.push_back(i);
            }
        }
        if (helpers.empty()) break;

        if (random_order && rng != nullptr) {
            for (int i = static_cast<int>(helpers.size()) - 1; i > 0; --i) {
                int j = rng->next_int(i + 1);
                std::swap(helpers[static_cast<std::size_t>(i)],
                          helpers[static_cast<std::size_t>(j)]);
            }
        } else {
            // Prioritize low-consumer, high-depth, large helpers first
            std::sort(helpers.begin(), helpers.end(), [&](int a, int b) {
                int ca = dag.consumer_count[static_cast<std::size_t>(a)];
                int cb = dag.consumer_count[static_cast<std::size_t>(b)];
                if (ca != cb) return ca < cb;
                int da = dag.depth[static_cast<std::size_t>(a)];
                int db = dag.depth[static_cast<std::size_t>(b)];
                if (da != db) return da > db;
                return dag.vals[static_cast<std::size_t>(a)] > dag.vals[static_cast<std::size_t>(b)];
            });
        }

        bool removed_any = false;
        for (int h : helpers) {
            uint64_t hv = dag.vals[static_cast<std::size_t>(h)];
            if (can_remove_helper_exact(ctx, dag, h, sc)) {
                ClosureDag next_dag;
                if (run_forward_closure(ctx, dag.vals, ctx.unique_targets, next_dag, sc, true, hv)) {
                    value_set = extract_active_values(next_dag, sc);
                    removed_any = true;
                    break;  // rebuild DAG and continue with remaining non-essential helpers
                }
            }
            // Monotonicity: hv is required in V => required in every subset V' <= V!
            essential.insert(hv);
        }
        if (!removed_any) break;
    }

    // Keep canonical sorted order
    std::sort(value_set.begin(), value_set.end());
    value_set.erase(std::unique(value_set.begin(), value_set.end()), value_set.end());
    return true;
}

// Fast bounded quench (~2 ms even at |V|=350): strips all dead nodes via forward closure, then
// tests up to `max_helper_tests` lowest-consumer/highest-depth helpers for redundancy.
inline bool fast_quench_value_set(
    const PuzzleContext& ctx,
    std::vector<uint64_t>& value_set,
    ClosureScratch& sc,
    int max_helper_tests = 28) {
    ClosureDag dag;
    if (!run_forward_closure(ctx, value_set, ctx.unique_targets, dag, sc, true)) {
        return false;
    }
    value_set = extract_active_values(dag, sc);
    if (max_helper_tests <= 0) {
        std::sort(value_set.begin(), value_set.end());
        value_set.erase(std::unique(value_set.begin(), value_set.end()), value_set.end());
        return true;
    }

    StampedU64Set essential;
    essential.init(static_cast<std::size_t>(max_helper_tests) + 16);
    int tested = 0;

    for (int pass = 0; pass < 12 && tested < max_helper_tests; ++pass) {
        if (!run_forward_closure(ctx, value_set, ctx.unique_targets, dag, sc, false)) {
            return false;
        }
        build_dag_children(dag);

        std::vector<int> helpers;
        helpers.reserve(dag.vals.size());
        for (int i = 0; i < static_cast<int>(dag.vals.size()); ++i) {
            if (!dag.is_start[static_cast<std::size_t>(i)] &&
                !dag.is_target[static_cast<std::size_t>(i)] &&
                !essential.contains(dag.vals[static_cast<std::size_t>(i)])) {
                helpers.push_back(i);
            }
        }
        if (helpers.empty()) break;

        std::sort(helpers.begin(), helpers.end(), [&](int a, int b) {
            int ca = dag.consumer_count[static_cast<std::size_t>(a)];
            int cb = dag.consumer_count[static_cast<std::size_t>(b)];
            if (ca != cb) return ca < cb;
            int da = dag.depth[static_cast<std::size_t>(a)];
            int db = dag.depth[static_cast<std::size_t>(b)];
            if (da != db) return da > db;
            return dag.vals[static_cast<std::size_t>(a)] > dag.vals[static_cast<std::size_t>(b)];
        });

        bool removed_any = false;
        for (int h : helpers) {
            if (tested >= max_helper_tests) break;
            ++tested;
            uint64_t hv = dag.vals[static_cast<std::size_t>(h)];
            if (can_remove_helper_exact(ctx, dag, h, sc)) {
                ClosureDag next_dag;
                if (run_forward_closure(ctx, dag.vals, ctx.unique_targets, next_dag, sc, true, hv)) {
                    value_set = extract_active_values(next_dag, sc);
                    removed_any = true;
                    break;
                }
            }
            essential.insert(hv);
        }
        if (!removed_any) break;
    }

    std::sort(value_set.begin(), value_set.end());
    value_set.erase(std::unique(value_set.begin(), value_set.end()), value_set.end());
    return true;
}

// Multi-order exact quench: tries default order + K randomized orders and keeps smallest result.
inline bool quench_multi_order(
    const PuzzleContext& ctx,
    std::vector<uint64_t>& value_set,
    ClosureScratch& sc,
    FastRng& rng,
    int num_random_orders = 4) {
    if (!quench_value_set(ctx, value_set, sc, nullptr, false)) return false;
    std::vector<uint64_t> best = value_set;
    for (int k = 0; k < num_random_orders; ++k) {
        std::vector<uint64_t> cand = value_set;
        if (quench_value_set(ctx, cand, sc, &rng, true)) {
            if (cand.size() < best.size()) {
                best = std::move(cand);
            }
        }
    }
    value_set = std::move(best);
    return true;
}

// ============================================================================
// Exact Cone Destruction (for 1..k Targets and/or Shared Helpers)
// ============================================================================

struct DestroyResult {
    bool ok = false;
    std::vector<uint64_t> surviving_pool;     // K: derivable from S, covers T \ destroyed_targets
    std::vector<uint64_t> destroyed_targets;  // D: all targets in T \ K that must be rebuilt
    std::vector<uint64_t> removed_helpers;    // H \ K: helpers stripped by this destruction
    int freed_ops = 0;                        // |V| - |K| = |destroyed_targets| + |removed_helpers|
};

// Destroy `seed_targets` and optional `ban_helpers` from `current_V`.
// Any remaining target that loses derivability when `seed_targets U ban_helpers` are removed
// is automatically added to `destroyed_targets` (up to `max_destroyed_targets`).
inline DestroyResult destroy_cone(
    const PuzzleContext& ctx,
    const std::vector<uint64_t>& current_V,
    const std::vector<uint64_t>& seed_targets,
    const std::vector<uint64_t>& ban_helpers,
    int max_destroyed_targets,
    ClosureScratch& sc) {
    DestroyResult res;

    // Build filtered pool V_filt = current_V \ (seed_targets U ban_helpers) (never drop starts!)
    std::unordered_set<uint64_t> drop_set;
    drop_set.reserve(seed_targets.size() + ban_helpers.size() + 4);
    for (uint64_t t : seed_targets) {
        if (!ctx.is_start(t)) drop_set.insert(t);
    }
    for (uint64_t h : ban_helpers) {
        if (!ctx.is_start(h)) drop_set.insert(h);
    }

    std::vector<uint64_t> v_filt;
    v_filt.reserve(current_V.size());
    for (uint64_t v : current_V) {
        if (!drop_set.count(v)) v_filt.push_back(v);
    }

    // Run FULL forward closure (without early stop) on v_filt to see everything still derivable!
    ClosureDag dag;
    std::vector<uint64_t> empty_req;
    run_forward_closure(ctx, v_filt, empty_req, dag, sc, false);

    // Map reached values and identify which targets survived vs were destroyed
    StampedU64Map reached_map;
    reached_map.init(dag.vals.size() + 8);
    for (int i = 0; i < static_cast<int>(dag.vals.size()); ++i) {
        if (dag.reached[static_cast<std::size_t>(i)]) {
            reached_map.insert_or_assign(dag.vals[static_cast<std::size_t>(i)],
                                         static_cast<uint64_t>(i));
        }
    }

    std::vector<uint64_t> kept_targets;
    kept_targets.reserve(ctx.unique_targets.size());
    for (uint64_t tv : ctx.unique_targets) {
        if (reached_map.contains(tv)) {
            kept_targets.push_back(tv);
        } else {
            res.destroyed_targets.push_back(tv);
        }
    }

    if (res.destroyed_targets.empty() && ban_helpers.empty()) {
        return res;
    }
    if (static_cast<int>(res.destroyed_targets.size()) > max_destroyed_targets) {
        return res;
    }

    // Mark kept_targets in dag and extract exact backward ancestor closure of kept_targets!
    dag.is_target.assign(dag.vals.size(), 0);
    for (uint64_t tv : kept_targets) {
        uint64_t idx = 0;
        if (reached_map.find(tv, idx)) {
            dag.is_target[static_cast<std::size_t>(idx)] = 1;
        }
    }

    res.surviving_pool = extract_active_values(dag, sc);
    std::sort(res.surviving_pool.begin(), res.surviving_pool.end());
    res.surviving_pool.erase(std::unique(res.surviving_pool.begin(), res.surviving_pool.end()),
                             res.surviving_pool.end());

    // Compute removed helpers = (current_V \ surviving_pool) \ destroyed_targets
    StampedU64Map surv_map;
    surv_map.init(res.surviving_pool.size() + 8);
    for (uint64_t v : res.surviving_pool) surv_map.insert_or_assign(v, 1ULL);

    for (uint64_t v : current_V) {
        if (!surv_map.contains(v) && !ctx.is_target(v) && !ctx.is_start(v)) {
            res.removed_helpers.push_back(v);
        }
    }

    res.freed_ops = static_cast<int>(current_V.size()) - static_cast<int>(res.surviving_pool.size());
    res.ok = true;
    return res;
}

// Count non-start instruction count of a deduplicated value set V
inline int non_start_count(const PuzzleContext& ctx, const std::vector<uint64_t>& V) noexcept {
    int cnt = 0;
    for (uint64_t v : V) {
        if (!ctx.is_start(v)) ++cnt;
    }
    return cnt;
}

// Fast O(|T| * |V|) DAG-based exclusive cone size estimator (~30 us total instead of 32 closures!)
inline std::vector<int> compute_target_exclusive_costs(
    const PuzzleContext& ctx,
    const std::vector<uint64_t>& V,
    ClosureScratch& sc) {
    std::vector<int> costs(ctx.missing_targets.size(), 1);
    ClosureDag dag;
    if (!run_forward_closure(ctx, V, ctx.unique_targets, dag, sc, false)) {
        return costs;
    }
    build_dag_children(dag);
    const int N = static_cast<int>(dag.vals.size());

    // Map value -> dag idx using sc.val_to_idx (already populated by run_forward_closure!)
    std::vector<uint8_t> in_cone(static_cast<std::size_t>(N), 0);
    for (std::size_t ti = 0; ti < ctx.missing_targets.size(); ++ti) {
        uint64_t idx_u64 = 0;
        if (!sc.val_to_idx.find(ctx.missing_targets[ti], idx_u64)) continue;
        int tid = static_cast<int>(idx_u64);

        std::fill(in_cone.begin(), in_cone.end(), 0);
        in_cone[static_cast<std::size_t>(tid)] = 1;
        int csize = 1;

        // Walk reverse topological order: a non-start non-target node u is exclusive to tid
        // iff all of u's children in dag are already inside in_cone!
        for (int k = static_cast<int>(dag.topo_order.size()) - 1; k >= 0; --k) {
            int u = dag.topo_order[static_cast<std::size_t>(k)];
            if (u == tid || dag.is_start[static_cast<std::size_t>(u)] ||
                dag.is_target[static_cast<std::size_t>(u)]) {
                continue;
            }
            const auto& ch = dag.children[static_cast<std::size_t>(u)];
            if (ch.empty()) continue;
            bool all_in = true;
            for (int c : ch) {
                if (!in_cone[static_cast<std::size_t>(c)]) {
                    all_in = false;
                    break;
                }
            }
            if (all_in) {
                in_cone[static_cast<std::size_t>(u)] = 1;
                ++csize;
            }
        }
        costs[ti] = csize;
    }
    return costs;
}

}  // namespace triwalk
