#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace reg_sched {

// ============================================================================
// Core Machine & Data Structures
// ============================================================================

enum class Op : uint8_t { Add = 0, Sub = 1, Mul = 2, Div = 3 };

inline char op_to_char(Op op) {
    switch (op) {
        case Op::Add: return '+';
        case Op::Sub: return '-';
        case Op::Mul: return '*';
        case Op::Div: return '/';
    }
    return '?';
}

inline bool char_to_op(char c, Op& out) {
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
    uint8_t i = 0;
    uint8_t j = 0;
    uint8_t d = 0;
};

struct PuzzleSpec {
    std::vector<uint64_t> starting_values;
    std::vector<uint64_t> targets;
    uint64_t value_limit = 1000000000000000000ULL;
    int num_registers = 48;
};

struct Recipe {
    int a = -1;
    int b = -1;
    Op op = Op::Add;
    bool operator==(const Recipe& o) const {
        return a == o.a && b == o.b && op == o.op;
    }
};

struct ValueGraph {
    std::vector<uint64_t> values;              // unique values, node 0..N-1
    std::vector<bool> is_start;                // true if in starting_values
    std::vector<bool> is_target;               // true if in targets
    std::vector<int> start_node_ids;           // start register k -> node id
    std::vector<int> target_node_ids;          // unique target node ids
    std::vector<std::vector<Recipe>> recipes;  // all valid recipes for non-start v
    std::vector<std::vector<Recipe>> start_recomp_recipes; // optional recipes producing start v (used ONLY in recomputation fallback)
    std::vector<int> default_recipe;           // acyclic baseline recipe index (-1 if start or unit zero-dep or none)
    bool has_unit_zero_dep = false;            // true if value 1 is non-start and |S| >= 1 (can compute reg[0]/reg[0])
    int unit_node = -1;                        // node id for value 1, or -1
};

struct FixedDag {
    int num_nodes = 0;
    std::vector<uint64_t> values;       // value produced by each node (may repeat under recomputation)
    std::vector<bool> is_start;
    std::vector<bool> is_target;
    std::vector<int> start_node_ids;    // start register k -> node id
    std::vector<int> pred_a;            // -1 for start or any_defined_unit
    std::vector<int> pred_b;            // -1 for start or any_defined_unit
    std::vector<Op> op;
    std::vector<bool> any_defined_unit; // computes 1 via ["/", 0, 0, d] with zero operand dependencies
};

enum class Mode : uint8_t {
    Fast = 0,      // < 1-10 ms/puzzle (LNS/Triwalk inner-loop friendly)
    Thorough = 1,  // 100-1000 ms/puzzle (tight 48-52 reg compaction & recipe search)
    Custom = 2
};

struct ScheduleOptions {
    Mode mode = Mode::Fast;
    int target_registers = 48;
    bool early_stop_at_target = false;  // stop as soon as peak <= target_registers
    bool allow_cross_recipes = true;    // discover & optimize over all valid cross-recipes in V
    bool prune_dead_nodes = true;       // drop non-target nodes not needed to derive targets
    bool minimize_peak_strictly = true; // true: minimize (peak, instr); false: prefer fewer instr if both <= target_registers
    int max_recomputations = 0;         // 0 = strict 0 extra instructions; 1..2 = fallback ONLY if peak > target_registers
    int num_restarts = -1;              // -1 => mode default
    int sa_iterations = -1;             // -1 => mode default
    int beam_width = -1;                // -1 => mode default
    double time_budget_ms = -1.0;       // -1 => mode default
    uint64_t seed = 0x9e3779b97f4a7c15ULL;
    bool verify = true;
    bool check_competition_limits = true;
};

struct ScheduleResult {
    bool feasible = false;             // true iff valid and peak_registers <= target_registers
    bool valid_program = false;        // true iff program is valid for max(target_registers, peak_registers) regs
    bool verified = false;             // true iff verify_program passed
    int peak_registers = 0;            // exact peak registers of returned schedule
    int baseline_peak_registers = 0;   // peak registers before compaction
    int num_instructions = 0;
    int num_recomputations = 0;        // extra instructions added in recomputation fallback
    double elapsed_ms = 0.0;
    std::vector<Instruction> program;
    std::vector<int> topo_order;       // non-start node execution order
    std::string error;
};

struct VerifyResult {
    bool ok = false;
    int max_reg_used = -1;
    int num_instructions = 0;
    int targets_covered = 0;
    int targets_total = 0;
    size_t json_bytes = 0;
    std::string error;
};

// ============================================================================
// Arithmetic & Fast Hash Map Helpers
// ============================================================================

__extension__ using u128 = unsigned __int128;

inline bool eval_op(Op op, uint64_t a, uint64_t b, uint64_t value_limit, uint64_t& out) {
    if (a == 0 || b == 0 || a > value_limit || b > value_limit) return false;
    switch (op) {
        case Op::Add: {
            u128 s = static_cast<u128>(a) + static_cast<u128>(b);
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
            u128 p = static_cast<u128>(a) * static_cast<u128>(b);
            if (p == 0 || p > value_limit) return false;
            out = static_cast<uint64_t>(p);
            return true;
        }
        case Op::Div: {
            if (b == 0 || (a % b) != 0) return false;
            out = a / b;
            return out >= 1 && out <= value_limit;
        }
    }
    return false;
}

inline std::string program_to_json(const std::vector<Instruction>& program) {
    std::string s;
    s.reserve(program.size() * 14 + 2);
    s.push_back('[');
    for (size_t idx = 0; idx < program.size(); ++idx) {
        if (idx > 0) s.push_back(',');
        const auto& ins = program[idx];
        s.push_back('[');
        s.push_back('"');
        s.push_back(op_to_char(ins.op));
        s.push_back('"');
        s.push_back(',');
        s += std::to_string(ins.i);
        s.push_back(',');
        s += std::to_string(ins.j);
        s.push_back(',');
        s += std::to_string(ins.d);
        s.push_back(']');
    }
    s.push_back(']');
    return s;
}

namespace detail {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next_u64() {
        s = splitmix64(s);
        return s;
    }
    double next_double() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    int next_int(int n) {
        return n <= 1 ? 0 : static_cast<int>(next_u64() % static_cast<uint64_t>(n));
    }
};

// Flat power-of-2 open-addressed map from uint64_t (> 0) to int32_t
struct FlatU64Map {
    std::vector<uint64_t> keys;
    std::vector<int32_t> vals;
    size_t mask = 0;

    void init(size_t expected) {
        size_t cap = 16;
        while (cap < expected * 4) cap <<= 1;
        keys.assign(cap, 0ULL);
        vals.assign(cap, -1);
        mask = cap - 1;
    }

    void insert(uint64_t k, int32_t v) {
        size_t idx = static_cast<size_t>(splitmix64(k)) & mask;
        while (keys[idx] != 0ULL && keys[idx] != k) {
            idx = (idx + 1) & mask;
        }
        keys[idx] = k;
        vals[idx] = v;
    }

    inline int32_t find(uint64_t k) const {
        if (mask == 0 || k == 0ULL) return -1;
        size_t idx = static_cast<size_t>(splitmix64(k)) & mask;
        while (true) {
            uint64_t cur = keys[idx];
            if (cur == k) return vals[idx];
            if (cur == 0ULL) return -1;
            idx = (idx + 1) & mask;
        }
    }
};

using Clock = std::chrono::steady_clock;

inline double elapsed_ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

} // namespace detail

// ============================================================================
// Strict Independent Replay Verifier
// ============================================================================

inline VerifyResult verify_program(const PuzzleSpec& spec,
                                   const std::vector<Instruction>& program,
                                   int max_registers = -1,
                                   bool check_competition_limits = true) {
    VerifyResult vr;
    const int R = (max_registers < 0) ? spec.num_registers : max_registers;
    vr.num_instructions = static_cast<int>(program.size());

    // Deduplicate targets
    std::unordered_set<uint64_t> target_set(spec.targets.begin(), spec.targets.end());
    vr.targets_total = static_cast<int>(target_set.size());

    if (R <= 0) {
        vr.error = "num_registers must be positive";
        return vr;
    }
    if (static_cast<int>(spec.starting_values.size()) > R) {
        vr.error = "starting_values exceeds num_registers";
        return vr;
    }
    if (check_competition_limits && program.size() > 4096) {
        vr.error = "program exceeds 4096 instructions";
        return vr;
    }
    if (check_competition_limits) {
        std::string js = program_to_json(program);
        vr.json_bytes = js.size();
        if (vr.json_bytes > 131072) {
            vr.error = "program JSON exceeds 131072 UTF-8 bytes";
            return vr;
        }
    }

    std::vector<uint64_t> regs(static_cast<size_t>(R), 0ULL);
    std::vector<uint8_t> defined(static_cast<size_t>(R), 0);
    std::unordered_set<uint64_t> covered;
    covered.reserve(target_set.size() * 2 + 8);

    for (size_t k = 0; k < spec.starting_values.size(); ++k) {
        uint64_t v = spec.starting_values[k];
        if (v == 0 || v > spec.value_limit) {
            vr.error = "invalid starting value at index " + std::to_string(k);
            return vr;
        }
        regs[k] = v;
        defined[k] = 1;
        vr.max_reg_used = std::max(vr.max_reg_used, static_cast<int>(k));
        if (target_set.count(v)) covered.insert(v);
    }

    for (size_t step = 0; step < program.size(); ++step) {
        const auto& ins = program[step];
        if (ins.i >= R || ins.j >= R || ins.d >= R) {
            vr.error = "register index out of bounds at step " + std::to_string(step);
            return vr;
        }
        if (!defined[ins.i] || !defined[ins.j]) {
            vr.error = "undefined operand register at step " + std::to_string(step);
            return vr;
        }
        uint64_t a = regs[ins.i];
        uint64_t b = regs[ins.j];
        uint64_t out = 0;
        if (!eval_op(ins.op, a, b, spec.value_limit, out)) {
            vr.error = "illegal arithmetic operation at step " + std::to_string(step);
            return vr;
        }
        regs[ins.d] = out;
        defined[ins.d] = 1;
        vr.max_reg_used = std::max({vr.max_reg_used, static_cast<int>(ins.i),
                                    static_cast<int>(ins.j), static_cast<int>(ins.d)});
        if (target_set.count(out)) covered.insert(out);
    }

    vr.targets_covered = static_cast<int>(covered.size());
    if (vr.targets_covered != vr.targets_total) {
        vr.error = "uncovered targets: " + std::to_string(vr.targets_total - vr.targets_covered);
        return vr;
    }
    vr.ok = true;
    return vr;
}

// ============================================================================
// Cross-Recipe Discovery & Program Lifting
// ============================================================================

inline void discover_recipes_inplace(const PuzzleSpec& spec,
                                     ValueGraph& vg,
                                     bool also_start_recomp = true) {
    const int N = static_cast<int>(vg.values.size());
    if (N == 0) return;

    detail::FlatU64Map val_to_id;
    val_to_id.init(static_cast<size_t>(N));
    struct PairValId { uint64_t val; int id; };
    std::vector<PairValId> sorted;
    sorted.reserve(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        val_to_id.insert(vg.values[i], i);
        sorted.push_back({vg.values[i], i});
    }
    std::sort(sorted.begin(), sorted.end(), [](const PairValId& a, const PairValId& b) {
        return a.val < b.val;
    });
    const uint64_t max_v = sorted.back().val;
    const uint64_t vlim = spec.value_limit;
    const uint64_t cap_v = std::min(max_v, vlim);

    // Save existing recipes (e.g., from program lifting) to preserve default_recipe
    std::vector<Recipe> saved_default(static_cast<size_t>(N));
    std::vector<bool> has_saved_default(static_cast<size_t>(N), false);
    for (int v = 0; v < N; ++v) {
        if (vg.default_recipe[v] >= 0 && vg.default_recipe[v] < static_cast<int>(vg.recipes[v].size())) {
            saved_default[v] = vg.recipes[v][vg.default_recipe[v]];
            has_saved_default[v] = true;
        }
        vg.recipes[v].clear();
    }
    vg.start_recomp_recipes.assign(static_cast<size_t>(N), {});

    auto add_recipe = [&](int out_id, int a, int b, Op op) {
        if (out_id < 0 || out_id == a || out_id == b) return;
        if (op == Op::Add || op == Op::Mul) {
            if (a > b) std::swap(a, b);
        }
        if (vg.is_start[out_id]) {
            if (also_start_recomp) vg.start_recomp_recipes[out_id].push_back({a, b, op});
        } else {
            vg.recipes[out_id].push_back({a, b, op});
        }
    };

    const bool cap_unit_div = (N > 256);

    for (int i = 0; i < N; ++i) {
        const uint64_t x = sorted[i].val;
        const int id_x = sorted[i].id;

        // Self-pairs (x, x)
        if (x <= cap_v - x) {
            int out = val_to_id.find(x + x);
            if (out >= 0) add_recipe(out, id_x, id_x, Op::Add);
        }
        if (static_cast<u128>(x) * x <= cap_v) {
            int out = val_to_id.find(x * x);
            if (out >= 0) add_recipe(out, id_x, id_x, Op::Mul);
        }
        if (vg.unit_node >= 0 && id_x != vg.unit_node) {
            if (!cap_unit_div || vg.is_start[id_x] || i < 32) {
                add_recipe(vg.unit_node, id_x, id_x, Op::Div);
            }
        }

        // Distinct pairs (x < y)
        bool add_ok = true;
        bool mul_ok = true;
        for (int j = i + 1; j < N; ++j) {
            const uint64_t y = sorted[j].val;
            const int id_y = sorted[j].id;

            if (add_ok) {
                if (x <= cap_v - y) {
                    int out = val_to_id.find(x + y);
                    if (out >= 0) add_recipe(out, id_x, id_y, Op::Add);
                } else {
                    add_ok = false;
                }
            }

            // Subtraction: y - x > 0
            {
                uint64_t diff = y - x;
                int out = val_to_id.find(diff);
                if (out >= 0) add_recipe(out, id_y, id_x, Op::Sub);
            }

            if (mul_ok) {
                u128 prod = static_cast<u128>(x) * static_cast<u128>(y);
                if (prod <= cap_v) {
                    int out = val_to_id.find(static_cast<uint64_t>(prod));
                    if (out >= 0) add_recipe(out, id_x, id_y, Op::Mul);
                } else {
                    mul_ok = false;
                }
            }

            // Division: y / x (skip x == 1 since y / 1 == y is a self-loop, and x > y/2 cannot divide y)
            if (x > 1 && x <= (y >> 1)) {
                if ((y % x) == 0) {
                    int out = val_to_id.find(y / x);
                    if (out >= 0) add_recipe(out, id_y, id_x, Op::Div);
                }
            }
        }
    }

    // Deduplicate recipes per node & restore saved default_recipe if present
    for (int v = 0; v < N; ++v) {
        auto& rv = vg.recipes[v];
        std::sort(rv.begin(), rv.end(), [](const Recipe& r1, const Recipe& r2) {
            return std::tie(r1.op, r1.a, r1.b) < std::tie(r2.op, r2.a, r2.b);
        });
        rv.erase(std::unique(rv.begin(), rv.end()), rv.end());

        auto& sr = vg.start_recomp_recipes[v];
        std::sort(sr.begin(), sr.end(), [](const Recipe& r1, const Recipe& r2) {
            return std::tie(r1.op, r1.a, r1.b) < std::tie(r2.op, r2.a, r2.b);
        });
        sr.erase(std::unique(sr.begin(), sr.end()), sr.end());

        if (has_saved_default[v]) {
            Recipe target_r = saved_default[v];
            if ((target_r.op == Op::Add || target_r.op == Op::Mul) && target_r.a > target_r.b) {
                std::swap(target_r.a, target_r.b);
            }
            int found_idx = -1;
            for (int k = 0; k < static_cast<int>(rv.size()); ++k) {
                if (rv[k] == target_r) { found_idx = k; break; }
            }
            if (found_idx < 0 && !vg.is_start[v]) {
                rv.push_back(target_r);
                found_idx = static_cast<int>(rv.size()) - 1;
            }
            vg.default_recipe[v] = found_idx;
        }
    }
}

// Compute an acyclic default_recipe assignment via forward Horn-SAT reachability from starts
inline bool compute_acyclic_default_recipes(ValueGraph& vg) {
    const int N = static_cast<int>(vg.values.size());
    std::vector<uint8_t> known(static_cast<size_t>(N), 0);
    std::vector<int> depth(static_cast<size_t>(N), 1e9);
    std::queue<int> q;

    for (int v = 0; v < N; ++v) {
        if (vg.is_start[v]) {
            known[v] = 1;
            depth[v] = 0;
            vg.default_recipe[v] = -1;
            q.push(v);
        }
    }
    if (vg.has_unit_zero_dep && vg.unit_node >= 0 && !known[vg.unit_node]) {
        known[vg.unit_node] = 1;
        depth[vg.unit_node] = 1;
        vg.default_recipe[vg.unit_node] = -2; // sentinel for zero-dep unit (reg[0]/reg[0])
        q.push(vg.unit_node);
    }

    // Build inverted occurrence index: operand -> list of (out_node, recipe_idx)
    std::vector<std::vector<std::pair<int, int>>> occ(static_cast<size_t>(N));
    for (int v = 0; v < N; ++v) {
        if (vg.is_start[v]) continue;
        for (int r = 0; r < static_cast<int>(vg.recipes[v].size()); ++r) {
            const auto& rec = vg.recipes[v][r];
            occ[rec.a].push_back({v, r});
            if (rec.b != rec.a) occ[rec.b].push_back({v, r});
        }
    }

    while (!q.empty()) {
        int u = q.front();
        q.pop();
        for (const auto& [v, ridx] : occ[u]) {
            if (known[v]) continue;
            const auto& rec = vg.recipes[v][ridx];
            if (known[rec.a] && known[rec.b]) {
                known[v] = 1;
                depth[v] = std::max(depth[rec.a], depth[rec.b]) + 1;
                vg.default_recipe[v] = ridx;
                q.push(v);
            }
        }
    }

    for (int t : vg.target_node_ids) {
        if (!known[t]) return false;
    }
    return true;
}

inline ValueGraph build_value_graph(const PuzzleSpec& spec,
                                    const std::vector<uint64_t>& value_set,
                                    bool discover_all_recipes = true) {
    ValueGraph vg;
    std::unordered_map<uint64_t, int> id_map;
    id_map.reserve(value_set.size() * 2 + spec.starting_values.size() * 2 + 16);

    auto get_or_add = [&](uint64_t val, bool start_flag) -> int {
        if (val == 0 || val > spec.value_limit) return -1;
        auto it = id_map.find(val);
        if (it != id_map.end()) {
            if (start_flag) vg.is_start[it->second] = true;
            return it->second;
        }
        int id = static_cast<int>(vg.values.size());
        id_map[val] = id;
        vg.values.push_back(val);
        vg.is_start.push_back(start_flag);
        vg.is_target.push_back(false);
        return id;
    };

    vg.start_node_ids.reserve(spec.starting_values.size());
    for (uint64_t sv : spec.starting_values) {
        int id = get_or_add(sv, true);
        vg.start_node_ids.push_back(id);
    }
    for (uint64_t v : value_set) {
        get_or_add(v, false);
    }

    std::unordered_set<int> seen_t;
    for (uint64_t tv : spec.targets) {
        auto it = id_map.find(tv);
        if (it != id_map.end()) {
            int id = it->second;
            vg.is_target[id] = true;
            if (seen_t.insert(id).second) {
                vg.target_node_ids.push_back(id);
            }
        }
    }

    auto it1 = id_map.find(1ULL);
    if (it1 != id_map.end()) {
        vg.unit_node = it1->second;
        if (!vg.is_start[vg.unit_node] && !spec.starting_values.empty()) {
            vg.has_unit_zero_dep = true;
        }
    }

    const int N = static_cast<int>(vg.values.size());
    vg.recipes.resize(static_cast<size_t>(N));
    vg.default_recipe.assign(static_cast<size_t>(N), -1);

    if (discover_all_recipes) {
        discover_recipes_inplace(spec, vg, true);
        compute_acyclic_default_recipes(vg);
    }
    return vg;
}

inline FixedDag lift_program_to_fixed_dag(const PuzzleSpec& spec,
                                          const std::vector<Instruction>& program,
                                          std::string* err = nullptr) {
    FixedDag dag;
    const int R = std::max(spec.num_registers, 256);
    std::vector<uint64_t> regs(static_cast<size_t>(R), 0ULL);
    std::vector<int> reg_node(static_cast<size_t>(R), -1);

    std::unordered_set<uint64_t> target_set(spec.targets.begin(), spec.targets.end());
    std::unordered_map<uint64_t, int> start_val_to_node;

    // Create unique start nodes (handling duplicate starting_values cleanly)
    for (size_t k = 0; k < spec.starting_values.size(); ++k) {
        uint64_t v = spec.starting_values[k];
        if (v == 0 || v > spec.value_limit) {
            if (err) *err = "invalid starting value";
            return FixedDag{};
        }
        auto it = start_val_to_node.find(v);
        int nid;
        if (it != start_val_to_node.end()) {
            nid = it->second;
        } else {
            nid = dag.num_nodes++;
            start_val_to_node[v] = nid;
            dag.values.push_back(v);
            dag.is_start.push_back(true);
            dag.is_target.push_back(target_set.count(v) > 0);
            dag.pred_a.push_back(-1);
            dag.pred_b.push_back(-1);
            dag.op.push_back(Op::Add);
            dag.any_defined_unit.push_back(false);
        }
        dag.start_node_ids.push_back(nid);
        regs[k] = v;
        reg_node[k] = nid;
    }

    // Track first node that achieves each target value (to avoid marking redundant recomputed targets)
    std::unordered_set<uint64_t> covered_targets;
    for (int u = 0; u < dag.num_nodes; ++u) {
        if (dag.is_target[u]) covered_targets.insert(dag.values[u]);
    }

    for (size_t step = 0; step < program.size(); ++step) {
        const auto& ins = program[step];
        if (ins.i >= R || ins.j >= R || ins.d >= R) {
            if (err) *err = "register out of range while lifting";
            return FixedDag{};
        }
        if (reg_node[ins.i] < 0 || reg_node[ins.j] < 0) {
            if (err) *err = "undefined register while lifting at step " + std::to_string(step);
            return FixedDag{};
        }
        uint64_t out = 0;
        if (!eval_op(ins.op, regs[ins.i], regs[ins.j], spec.value_limit, out)) {
            if (err) *err = "illegal op while lifting at step " + std::to_string(step);
            return FixedDag{};
        }
        int nid = dag.num_nodes++;
        dag.values.push_back(out);
        dag.is_start.push_back(false);
        bool mark_t = false;
        if (target_set.count(out) && !covered_targets.count(out)) {
            mark_t = true;
            covered_targets.insert(out);
        }
        dag.is_target.push_back(mark_t);
        dag.pred_a.push_back(reg_node[ins.i]);
        dag.pred_b.push_back(reg_node[ins.j]);
        dag.op.push_back(ins.op);
        dag.any_defined_unit.push_back(false);

        regs[ins.d] = out;
        reg_node[ins.d] = nid;
    }
    return dag;
}

inline ValueGraph lift_program_to_value_graph(const PuzzleSpec& spec,
                                              const std::vector<Instruction>& program,
                                              bool discover_all_recipes = true,
                                              std::string* err = nullptr) {
    ValueGraph vg;
    const int R = std::max(spec.num_registers, 256);
    std::vector<uint64_t> regs(static_cast<size_t>(R), 0ULL);
    std::vector<int> reg_node(static_cast<size_t>(R), -1);

    std::unordered_map<uint64_t, int> id_map;
    id_map.reserve(program.size() * 2 + spec.starting_values.size() * 2 + 16);

    auto get_or_add = [&](uint64_t val, bool start_flag) -> int {
        auto it = id_map.find(val);
        if (it != id_map.end()) {
            if (start_flag) vg.is_start[it->second] = true;
            return it->second;
        }
        int id = static_cast<int>(vg.values.size());
        id_map[val] = id;
        vg.values.push_back(val);
        vg.is_start.push_back(start_flag);
        vg.is_target.push_back(false);
        vg.recipes.emplace_back();
        vg.default_recipe.push_back(-1);
        return id;
    };

    for (size_t k = 0; k < spec.starting_values.size(); ++k) {
        uint64_t v = spec.starting_values[k];
        if (v == 0 || v > spec.value_limit) {
            if (err) *err = "invalid starting value";
            return ValueGraph{};
        }
        int id = get_or_add(v, true);
        vg.start_node_ids.push_back(id);
        regs[k] = v;
        reg_node[k] = id;
    }

    for (size_t step = 0; step < program.size(); ++step) {
        const auto& ins = program[step];
        if (ins.i >= R || ins.j >= R || ins.d >= R) {
            if (err) *err = "register out of range while lifting";
            return ValueGraph{};
        }
        if (reg_node[ins.i] < 0 || reg_node[ins.j] < 0) {
            if (err) *err = "undefined register while lifting at step " + std::to_string(step);
            return ValueGraph{};
        }
        uint64_t out = 0;
        if (!eval_op(ins.op, regs[ins.i], regs[ins.j], spec.value_limit, out)) {
            if (err) *err = "illegal op while lifting at step " + std::to_string(step);
            return ValueGraph{};
        }
        int a_id = reg_node[ins.i];
        int b_id = reg_node[ins.j];
        auto it = id_map.find(out);
        int out_id;
        if (it == id_map.end()) {
            out_id = get_or_add(out, false);
            int ra = a_id, rb = b_id;
            if ((ins.op == Op::Add || ins.op == Op::Mul) && ra > rb) std::swap(ra, rb);
            if (out_id != ra && out_id != rb) {
                vg.recipes[out_id].push_back({ra, rb, ins.op});
                vg.default_recipe[out_id] = 0;
            }
        } else {
            out_id = it->second;
        }
        regs[ins.d] = out;
        reg_node[ins.d] = out_id;
    }

    std::unordered_set<int> seen_t;
    for (uint64_t tv : spec.targets) {
        auto it = id_map.find(tv);
        if (it != id_map.end()) {
            int id = it->second;
            vg.is_target[id] = true;
            if (seen_t.insert(id).second) vg.target_node_ids.push_back(id);
        }
    }

    auto it1 = id_map.find(1ULL);
    if (it1 != id_map.end()) {
        vg.unit_node = it1->second;
        if (!vg.is_start[vg.unit_node] && !spec.starting_values.empty()) {
            vg.has_unit_zero_dep = true;
        }
    }

    if (discover_all_recipes) {
        discover_recipes_inplace(spec, vg, true);
    }
    return vg;
}

// ============================================================================
// Internal Compact DAG Representation & Exact Liveness Evaluation
// ============================================================================

namespace detail {

struct EvalStats {
    int peak = 0;
    int count_at_peak = 0;
    int count_near_peak = 0;
    int64_t sum_reg_need = 0;
    std::vector<int> step_reg_need;
    std::vector<int> birth; // 0 for start, 1..n for scheduled, -1 if unscheduled
    std::vector<int> death; // last step using node (0 if unused start, birth if pure sink)
    double energy() const {
        return static_cast<double>(peak) * 1e6 +
               static_cast<double>(count_at_peak) * 1e3 +
               static_cast<double>(count_near_peak) * 10.0 +
               static_cast<double>(sum_reg_need) / (static_cast<double>(step_reg_need.size()) + 1.0);
    }
};

struct DagView {
    int N = 0;
    int num_start_regs = 0;
    int num_active_non_starts = 0;
    std::vector<uint8_t> is_start;
    std::vector<uint8_t> is_target;
    std::vector<uint8_t> active;
    std::vector<uint8_t> any_unit;
    std::vector<int> pred_a;
    std::vector<int> pred_b;
    std::vector<Op> op;
    std::vector<int> in_deg;     // number of distinct non-start + start operands (0, 1, or 2)
    std::vector<int> out_deg;    // number of distinct active consumers
    std::vector<std::vector<int>> children;
    std::vector<int> su_num;     // Sethi-Ullman bottom-up estimate
    std::vector<int> depth;      // longest path from start
    std::vector<int> height;     // longest path to sink
    std::vector<int> active_non_start_ids;
};

inline DagView build_dag_view(const FixedDag& dag, bool prune_dead) {
    DagView dv;
    dv.N = dag.num_nodes;
    dv.num_start_regs = static_cast<int>(dag.start_node_ids.size());
    dv.is_start.assign(dv.N, 0);
    dv.is_target.assign(dv.N, 0);
    dv.any_unit.assign(dv.N, 0);
    dv.pred_a = dag.pred_a;
    dv.pred_b = dag.pred_b;
    dv.op = dag.op;
    for (int i = 0; i < dv.N; ++i) {
        dv.is_start[i] = dag.is_start[i] ? 1 : 0;
        dv.is_target[i] = dag.is_target[i] ? 1 : 0;
        dv.any_unit[i] = (i < static_cast<int>(dag.any_defined_unit.size()) && dag.any_defined_unit[i]) ? 1 : 0;
    }

    dv.active.assign(dv.N, prune_dead ? 0 : 1);
    if (prune_dead) {
        std::vector<int> st;
        for (int i = 0; i < dv.N; ++i) {
            if (dv.is_target[i]) {
                dv.active[i] = 1;
                st.push_back(i);
            }
        }
        while (!st.empty()) {
            int u = st.back();
            st.pop_back();
            if (dv.is_start[u] || dv.any_unit[u]) continue;
            int a = dv.pred_a[u], b = dv.pred_b[u];
            if (a >= 0 && !dv.active[a]) { dv.active[a] = 1; st.push_back(a); }
            if (b >= 0 && !dv.active[b]) { dv.active[b] = 1; st.push_back(b); }
        }
    }
    // Start nodes are always structurally available
    for (int i = 0; i < dv.N; ++i) {
        if (dv.is_start[i]) dv.active[i] = 1;
    }

    dv.in_deg.assign(dv.N, 0);
    dv.out_deg.assign(dv.N, 0);
    dv.children.assign(dv.N, {});
    for (int u = 0; u < dv.N; ++u) {
        if (!dv.active[u] || dv.is_start[u]) continue;
        dv.active_non_start_ids.push_back(u);
        if (dv.any_unit[u]) {
            dv.in_deg[u] = 0;
            continue;
        }
        int a = dv.pred_a[u], b = dv.pred_b[u];
        if (a >= 0) {
            dv.children[a].push_back(u);
            dv.out_deg[a]++;
            dv.in_deg[u]++;
        }
        if (b >= 0 && b != a) {
            dv.children[b].push_back(u);
            dv.out_deg[b]++;
            dv.in_deg[u]++;
        }
    }
    dv.num_active_non_starts = static_cast<int>(dv.active_non_start_ids.size());

    // Compute topological metrics: su_num, depth, height
    dv.su_num.assign(dv.N, 1);
    dv.depth.assign(dv.N, 0);
    dv.height.assign(dv.N, 0);

    std::vector<int> rem(dv.N, 0);
    std::vector<int> topo;
    topo.reserve(dv.N);
    for (int u = 0; u < dv.N; ++u) {
        if (!dv.active[u]) continue;
        if (dv.is_start[u] || dv.any_unit[u]) {
            rem[u] = 0;
            topo.push_back(u);
        } else {
            rem[u] = dv.in_deg[u];
            if (rem[u] == 0) topo.push_back(u);
        }
    }
    for (size_t idx = 0; idx < topo.size(); ++idx) {
        int u = topo[idx];
        if (!dv.is_start[u] && !dv.any_unit[u]) {
            int a = dv.pred_a[u], b = dv.pred_b[u];
            if (a >= 0 && b >= 0) {
                dv.depth[u] = std::max(dv.depth[a], dv.depth[b]) + 1;
                if (a == b) {
                    dv.su_num[u] = dv.su_num[a];
                } else {
                    int s1 = dv.su_num[a], s2 = dv.su_num[b];
                    dv.su_num[u] = (s1 == s2) ? (s1 + 1) : std::max(s1, s2);
                }
            }
        } else if (dv.any_unit[u]) {
            dv.depth[u] = 1;
            dv.su_num[u] = 1;
        }
        for (int c : dv.children[u]) {
            if (--rem[c] == 0) topo.push_back(c);
        }
    }
    for (int i = static_cast<int>(topo.size()) - 1; i >= 0; --i) {
        int u = topo[i];
        int h = 0;
        for (int c : dv.children[u]) {
            h = std::max(h, dv.height[c] + 1);
        }
        dv.height[u] = h;
    }
    return dv;
}

inline EvalStats evaluate_order(const DagView& dv, const std::vector<int>& order) {
    EvalStats st;
    const int n = static_cast<int>(order.size());
    st.step_reg_need.resize(static_cast<size_t>(n), 0);
    st.birth.assign(static_cast<size_t>(dv.N), -1);
    st.death.assign(static_cast<size_t>(dv.N), -1);

    std::vector<int> rem_uses(static_cast<size_t>(dv.N), 0);
    for (int u : order) {
        if (!dv.any_unit[u]) {
            int a = dv.pred_a[u], b = dv.pred_b[u];
            if (a >= 0) rem_uses[a]++;
            if (b >= 0 && b != a) rem_uses[b]++;
        }
    }

    int live = 0;
    for (int u = 0; u < dv.N; ++u) {
        if (dv.is_start[u]) {
            st.birth[u] = 0;
            st.death[u] = 0;
            if (rem_uses[u] > 0) live++;
        }
    }

    int peak = std::max(dv.num_start_regs, live);
    for (int t = 0; t < n; ++t) {
        int u = order[t];
        int step_num = t + 1;
        st.birth[u] = step_num;
        st.death[u] = step_num;
        int kills = 0;
        if (!dv.any_unit[u]) {
            int a = dv.pred_a[u], b = dv.pred_b[u];
            if (a >= 0) {
                st.death[a] = step_num;
                if (--rem_uses[a] == 0) kills++;
            }
            if (b >= 0 && b != a) {
                st.death[b] = step_num;
                if (--rem_uses[b] == 0) kills++;
            }
        }
        int reg_need = live + (kills == 0 ? 1 : 0);
        st.step_reg_need[t] = reg_need;
        st.sum_reg_need += reg_need;
        if (reg_need > peak) peak = reg_need;
        live = live - kills + (rem_uses[u] > 0 ? 1 : 0);
    }

    st.peak = peak;
    int cnt_p = 0, cnt_pm1 = 0;
    for (int rn : st.step_reg_need) {
        if (rn == peak) cnt_p++;
        else if (rn == peak - 1) cnt_pm1++;
    }
    st.count_at_peak = cnt_p;
    st.count_near_peak = cnt_pm1;
    return st;
}

// ============================================================================
// Exact Dominance-Cascade Topological Simulator
// Rules D1-D4 (provably weakly dominant for any fixed DAG!):
//   D1-D3: Any ready node u with kills(u) >= 1 can be fired immediately.
//   D4:    Any ready pure sink (out_deg == 0) with live + 1 <= current_peak
//          can be fired immediately.
// ============================================================================

struct SimState {
    int live = 0;
    int peak = 0;
    int scheduled = 0;
    std::vector<int> rem_deps;
    std::vector<int> rem_uses;
    std::vector<uint8_t> done;
    std::vector<int> ready;
    std::vector<int> order;

    void init(const DagView& dv) {
        rem_deps.assign(static_cast<size_t>(dv.N), 0);
        rem_uses = dv.out_deg;
        done.assign(static_cast<size_t>(dv.N), 0);
        ready.clear();
        order.clear();
        order.reserve(static_cast<size_t>(dv.num_active_non_starts));
        live = 0;
        scheduled = 0;
        for (int u = 0; u < dv.N; ++u) {
            if (!dv.active[u]) continue;
            if (dv.is_start[u]) {
                done[u] = 1;
                if (rem_uses[u] > 0) live++;
            } else {
                rem_deps[u] = dv.in_deg[u];
                if (dv.any_unit[u]) {
                    ready.push_back(u);
                } else {
                    int a = dv.pred_a[u], b = dv.pred_b[u];
                    if (a >= 0 && dv.is_start[a]) rem_deps[u]--;
                    if (b >= 0 && b != a && dv.is_start[b]) rem_deps[u]--;
                    if (rem_deps[u] == 0) ready.push_back(u);
                }
            }
        }
        peak = std::max(dv.num_start_regs, live);
    }

    inline int kills_of(const DagView& dv, int u) const {
        if (dv.any_unit[u]) return 0;
        int k = 0;
        int a = dv.pred_a[u], b = dv.pred_b[u];
        if (a >= 0 && rem_uses[a] == 1) k++;
        if (b >= 0 && b != a && rem_uses[b] == 1) k++;
        return k;
    }

    inline void fire_index(const DagView& dv, int ready_idx) {
        int u = ready[ready_idx];
        ready[ready_idx] = ready.back();
        ready.pop_back();
        done[u] = 1;
        order.push_back(u);
        scheduled++;

        int kills = 0;
        if (!dv.any_unit[u]) {
            int a = dv.pred_a[u], b = dv.pred_b[u];
            if (a >= 0 && --rem_uses[a] == 0) kills++;
            if (b >= 0 && b != a && --rem_uses[b] == 0) kills++;
        }
        int reg_need = live + (kills == 0 ? 1 : 0);
        if (reg_need > peak) peak = reg_need;
        live = live - kills + (rem_uses[u] > 0 ? 1 : 0);

        for (int c : dv.children[u]) {
            if (--rem_deps[c] == 0) {
                ready.push_back(c);
            }
        }
    }

    // Fire all provably dominant ready nodes (D1-D4)
    inline void run_dominance_cascade(const DagView& dv) {
        while (!ready.empty()) {
            int best_idx = -1;
            int best_tier = -1; // higher is better
            int best_tie = 1e9;
            for (int i = 0; i < static_cast<int>(ready.size()); ++i) {
                int u = ready[i];
                int k = kills_of(dv, u);
                bool is_sink = (dv.out_deg[u] == 0);
                int tier = -1;
                if (k == 2 && is_sink) tier = 5;       // delta = -2
                else if (k == 1 && is_sink) tier = 4;  // delta = -1
                else if (k == 2 && !is_sink) tier = 3; // delta = -1
                else if (k == 0 && is_sink && live + 1 <= peak) tier = 2; // safe sink D4
                else if (k == 1 && !is_sink) tier = 1; // delta = 0 killer

                if (tier > 0) {
                    int tie = dv.out_deg[u];
                    if (k == 1 && !dv.any_unit[u]) {
                        int a = dv.pred_a[u], b = dv.pred_b[u];
                        int other = (rem_uses[a] == 1) ? rem_uses[b] : rem_uses[a];
                        tie = other * 16 + dv.out_deg[u];
                    }
                    if (tier > best_tier || (tier == best_tier && tie < best_tie)) {
                        best_tier = tier;
                        best_tie = tie;
                        best_idx = i;
                    }
                }
            }
            if (best_idx < 0) break;
            fire_index(dv, best_idx);
        }
    }
};

// Decode an arbitrary node priority vector via Dominance-Cascade priority scheduling
// (higher prio[u] fires earlier when no dominance move is available)
inline std::vector<int> decode_priorities(const DagView& dv,
                                          const std::vector<double>& prio,
                                          EvalStats* out_stats = nullptr) {
    SimState st;
    st.init(dv);
    st.run_dominance_cascade(dv);
    while (!st.ready.empty()) {
        int best_idx = 0;
        double best_p = prio[st.ready[0]];
        for (int i = 1; i < static_cast<int>(st.ready.size()); ++i) {
            double p = prio[st.ready[i]];
            if (p > best_p) {
                best_p = p;
                best_idx = i;
            }
        }
        st.fire_index(dv, best_idx);
        st.run_dominance_cascade(dv);
    }
    if (out_stats) *out_stats = evaluate_order(dv, st.order);
    return st.order;
}

// ============================================================================
// Stage 1: Portfolio of Diverse Deterministic Heuristics
// ============================================================================

// Heuristic 1: 1-Step Dominance-Cascade Lookahead
inline std::vector<int> heuristic_cascade_lookahead(const DagView& dv, int max_candidates = 32) {
    SimState st;
    st.init(dv);
    st.run_dominance_cascade(dv);
    while (!st.ready.empty()) {
        int best_idx = 0;
        if (st.ready.size() > 1) {
            // If many ready nodes, pre-filter by fast kill-pressure proxy
            std::vector<int> cand_indices(st.ready.size());
            std::iota(cand_indices.begin(), cand_indices.end(), 0);
            if (static_cast<int>(cand_indices.size()) > max_candidates) {
                std::partial_sort(cand_indices.begin(), cand_indices.begin() + max_candidates,
                                  cand_indices.end(), [&](int i1, int i2) {
                    auto proxy = [&](int u) {
                        double sc = -0.3 * dv.out_deg[u] + 0.05 * dv.depth[u];
                        if (!dv.any_unit[u]) {
                            int a = dv.pred_a[u], b = dv.pred_b[u];
                            if (a >= 0) sc += 2.0 / std::max(1, st.rem_uses[a]);
                            if (b >= 0 && b != a) sc += 2.0 / std::max(1, st.rem_uses[b]);
                        }
                        return sc;
                    };
                    return proxy(st.ready[i1]) > proxy(st.ready[i2]);
                });
                cand_indices.resize(static_cast<size_t>(max_candidates));
            }

            std::tuple<int, int, int, double> best_score = {1e9, 1e9, 1e9, 1e18};
            for (int ridx : cand_indices) {
                int u = st.ready[ridx];
                SimState tmp = st;
                int before_sched = tmp.scheduled;
                tmp.fire_index(dv, ridx);
                tmp.run_dominance_cascade(dv);
                int cas_len = tmp.scheduled - before_sched;
                double rem_pen = 0.0;
                if (!dv.any_unit[u]) {
                    int a = dv.pred_a[u], b = dv.pred_b[u];
                    if (a >= 0) rem_pen -= 1.0 / std::max(1, tmp.rem_uses[a] + 1);
                    if (b >= 0 && b != a) rem_pen -= 1.0 / std::max(1, tmp.rem_uses[b] + 1);
                }
                rem_pen += 0.1 * dv.out_deg[u] - 0.01 * dv.depth[u];
                std::tuple<int, int, int, double> sc = {tmp.peak, tmp.live, -cas_len, rem_pen};
                if (sc < best_score) {
                    best_score = sc;
                    best_idx = ridx;
                }
            }
        }
        st.fire_index(dv, best_idx);
        st.run_dominance_cascade(dv);
    }
    return st.order;
}

// Heuristic 2: Min-Cost-To-Kill Live Value (Minimum Frontier Extension)
inline std::vector<int> heuristic_min_cost_to_kill(const DagView& dv) {
    SimState st;
    st.init(dv);
    st.run_dominance_cascade(dv);

    std::vector<int> mark(static_cast<size_t>(dv.N), 0);
    std::vector<int> bfs_q;
    bfs_q.reserve(static_cast<size_t>(dv.N));
    int stamp = 0;

    while (!st.ready.empty()) {
        // Find a live node x whose remaining consumers require the fewest unscheduled ancestors
        int best_cost = 1e9;
        int best_ready_idx = 0;
        int best_x_mark = -1;

        // Collect currently live nodes
        for (int x = 0; x < dv.N; ++x) {
            if (!dv.active[x] || !st.done[x] || st.rem_uses[x] <= 0) continue;
            stamp++;
            bfs_q.clear();
            for (int c : dv.children[x]) {
                if (!st.done[c] && mark[c] != stamp) {
                    mark[c] = stamp;
                    bfs_q.push_back(c);
                }
            }
            int cost = 0;
            for (size_t qi = 0; qi < bfs_q.size(); ++qi) {
                int w = bfs_q[qi];
                cost++;
                if (cost >= best_cost) break;
                if (!dv.any_unit[w]) {
                    int a = dv.pred_a[w], b = dv.pred_b[w];
                    if (a >= 0 && !st.done[a] && mark[a] != stamp) {
                        mark[a] = stamp;
                        bfs_q.push_back(a);
                    }
                    if (b >= 0 && !st.done[b] && mark[b] != stamp) {
                        mark[b] = stamp;
                        bfs_q.push_back(b);
                    }
                }
            }
            if (cost < best_cost) {
                // Verify at least one ready node is in this set
                int chosen_r = -1;
                int best_r_tie = 1e9;
                for (int ri = 0; ri < static_cast<int>(st.ready.size()); ++ri) {
                    int ru = st.ready[ri];
                    if (mark[ru] == stamp) {
                        int tie = dv.out_deg[ru] * 100 - dv.su_num[ru];
                        if (tie < best_r_tie) {
                            best_r_tie = tie;
                            chosen_r = ri;
                        }
                    }
                }
                if (chosen_r >= 0) {
                    best_cost = cost;
                    best_ready_idx = chosen_r;
                    best_x_mark = stamp;
                }
            }
        }
        (void)best_x_mark;
        st.fire_index(dv, best_ready_idx);
        st.run_dominance_cascade(dv);
    }
    return st.order;
}

// Heuristic 3: Target/Sink-Cluster Focus (mode 0: closest-to-completion, 1: heaviest-SU, 2: lightest-SU)
inline std::vector<int> heuristic_sink_cluster(const DagView& dv, int variant) {
    SimState st;
    st.init(dv);
    st.run_dominance_cascade(dv);

    std::vector<int> sinks;
    for (int u : dv.active_non_start_ids) {
        if (dv.out_deg[u] == 0 || dv.is_target[u]) sinks.push_back(u);
    }

    std::vector<int> mark(static_cast<size_t>(dv.N), 0);
    std::vector<int> q;
    int stamp = 0;

    while (!st.ready.empty()) {
        int chosen_sink = -1;
        int best_val = (variant == 1) ? -1 : 1e9;
        int chosen_r = 0;

        for (int s : sinks) {
            if (st.done[s]) continue;
            if (variant == 0) {
                stamp++;
                q.clear();
                mark[s] = stamp;
                q.push_back(s);
                for (size_t qi = 0; qi < q.size(); ++qi) {
                    int w = q[qi];
                    if (!dv.any_unit[w]) {
                        int a = dv.pred_a[w], b = dv.pred_b[w];
                        if (a >= 0 && !st.done[a] && mark[a] != stamp) { mark[a] = stamp; q.push_back(a); }
                        if (b >= 0 && !st.done[b] && mark[b] != stamp) { mark[b] = stamp; q.push_back(b); }
                    }
                }
                int cnt = static_cast<int>(q.size());
                if (cnt < best_val) {
                    best_val = cnt;
                    chosen_sink = s;
                }
            } else if (variant == 1) {
                if (dv.su_num[s] > best_val) { best_val = dv.su_num[s]; chosen_sink = s; }
            } else {
                if (dv.su_num[s] < best_val) { best_val = dv.su_num[s]; chosen_sink = s; }
            }
        }

        if (chosen_sink >= 0) {
            stamp++;
            q.clear();
            mark[chosen_sink] = stamp;
            q.push_back(chosen_sink);
            for (size_t qi = 0; qi < q.size(); ++qi) {
                int w = q[qi];
                if (!dv.any_unit[w]) {
                    int a = dv.pred_a[w], b = dv.pred_b[w];
                    if (a >= 0 && !st.done[a] && mark[a] != stamp) { mark[a] = stamp; q.push_back(a); }
                    if (b >= 0 && !st.done[b] && mark[b] != stamp) { mark[b] = stamp; q.push_back(b); }
                }
            }
            // Pick ready ancestor of chosen_sink with largest Sethi-Ullman number (classic SU order!)
            int best_su = -1e9;
            int found = -1;
            for (int ri = 0; ri < static_cast<int>(st.ready.size()); ++ri) {
                int u = st.ready[ri];
                if (mark[u] == stamp) {
                    int sc = dv.su_num[u] * 100 - dv.out_deg[u] * 10 + dv.depth[u];
                    if (sc > best_su) { best_su = sc; found = ri; }
                }
            }
            if (found >= 0) chosen_r = found;
        }
        st.fire_index(dv, chosen_r);
        st.run_dominance_cascade(dv);
    }
    return st.order;
}

// Heuristic 4: Dynamic Weighted Kill-Pressure Heuristic (supports randomized multi-start)
inline std::vector<int> heuristic_weighted(const DagView& dv,
                                           double w_rem,
                                           double w_outdeg,
                                           double w_depth,
                                           double w_height,
                                           double w_su,
                                           double noise_scale,
                                           Rng& rng) {
    SimState st;
    st.init(dv);
    st.run_dominance_cascade(dv);
    while (!st.ready.empty()) {
        int best_idx = 0;
        double best_sc = -1e18;
        for (int ri = 0; ri < static_cast<int>(st.ready.size()); ++ri) {
            int u = st.ready[ri];
            double rem_term = 0.0;
            if (!dv.any_unit[u]) {
                int a = dv.pred_a[u], b = dv.pred_b[u];
                if (a >= 0) rem_term += 1.0 / std::max(1, st.rem_uses[a]);
                if (b >= 0 && b != a) rem_term += 1.0 / std::max(1, st.rem_uses[b]);
            }
            double sc = w_rem * rem_term
                      - w_outdeg * dv.out_deg[u]
                      + w_depth * dv.depth[u]
                      - w_height * dv.height[u]
                      + w_su * dv.su_num[u];
            if (noise_scale > 0.0) {
                sc += noise_scale * (rng.next_double() - 0.5);
            }
            if (sc > best_sc) {
                best_sc = sc;
                best_idx = ri;
            }
        }
        st.fire_index(dv, best_idx);
        st.run_dominance_cascade(dv);
    }
    return st.order;
}

// ============================================================================
// Stage 3: Bucketed Dominance-Cascade Beam Search with Branch-and-Bound
// ============================================================================

inline bool run_beam_search(const DagView& dv,
                            int beam_width,
                            int upper_bound_peak, // only look for peak < upper_bound_peak
                            double time_limit_ms,
                            Clock::time_point t_start,
                            uint64_t seed,
                            std::vector<int>& best_order,
                            EvalStats& best_stats) {
    const int n_total = dv.num_active_non_starts;
    if (n_total == 0 || dv.N > 320 || beam_width <= 0) return false;

    const int words = (dv.N + 63) / 64;
    std::vector<uint64_t> zobrist(static_cast<size_t>(dv.N));
    Rng rng(seed ^ 0x517cc1b727220a95ULL);
    for (int i = 0; i < dv.N; ++i) zobrist[i] = rng.next_u64();

    struct BeamNode {
        uint64_t hash = 0;
        int peak = 0;
        int live = 0;
        double tie = 0.0;
        int parent_bucket = -1;
        int parent_idx = -1;
        int choice_node = -1;
        std::vector<uint64_t> mask;
    };

    std::vector<std::vector<BeamNode>> buckets(static_cast<size_t>(n_total + 1));

    // Helper: reconstruct SimState from a BeamNode's bitmask
    auto build_sim_from_mask = [&](const std::vector<uint64_t>& mask, int peak_in, SimState& st) {
        st.rem_deps.assign(static_cast<size_t>(dv.N), 0);
        st.rem_uses = dv.out_deg;
        st.done.assign(static_cast<size_t>(dv.N), 0);
        st.ready.clear();
        st.order.clear();
        st.scheduled = 0;
        st.peak = peak_in;
        for (int u = 0; u < dv.N; ++u) {
            if (!dv.active[u]) continue;
            bool is_done = ((mask[u >> 6] >> (u & 63)) & 1ULL) != 0;
            if (is_done) {
                st.done[u] = 1;
                if (!dv.is_start[u]) {
                    st.scheduled++;
                    if (!dv.any_unit[u]) {
                        int a = dv.pred_a[u], b = dv.pred_b[u];
                        if (a >= 0) st.rem_uses[a]--;
                        if (b >= 0 && b != a) st.rem_uses[b]--;
                    }
                }
            }
        }
        st.live = 0;
        for (int u = 0; u < dv.N; ++u) {
            if (!dv.active[u]) continue;
            if (st.done[u]) {
                if (st.rem_uses[u] > 0) st.live++;
            } else {
                if (dv.any_unit[u]) {
                    st.ready.push_back(u);
                } else {
                    int a = dv.pred_a[u], b = dv.pred_b[u];
                    int rd = 0;
                    if (a >= 0 && !st.done[a]) rd++;
                    if (b >= 0 && b != a && !st.done[b]) rd++;
                    st.rem_deps[u] = rd;
                    if (rd == 0) st.ready.push_back(u);
                }
            }
        }
    };

    // Initial state after dominance cascade
    SimState init_st;
    init_st.init(dv);
    init_st.run_dominance_cascade(dv);
    if (init_st.peak >= upper_bound_peak) return false;

    BeamNode root;
    root.mask.assign(static_cast<size_t>(words), 0ULL);
    for (int u = 0; u < dv.N; ++u) {
        if (init_st.done[u]) {
            root.mask[u >> 6] |= (1ULL << (u & 63));
            root.hash ^= zobrist[u];
        }
    }
    root.peak = init_st.peak;
    root.live = init_st.live;
    if (init_st.scheduled == n_total) {
        EvalStats ev = evaluate_order(dv, init_st.order);
        if (ev.peak < upper_bound_peak) {
            best_order = std::move(init_st.order);
            best_stats = std::move(ev);
            return true;
        }
        return false;
    }
    buckets[init_st.scheduled].push_back(std::move(root));

    int cur_ub = upper_bound_peak;
    bool improved = false;
    int best_final_idx = -1;

    for (int k = 0; k < n_total; ++k) {
        if (elapsed_ms_since(t_start) > time_limit_ms) break;
        auto& bk = buckets[k];
        if (bk.empty()) continue;

        // Prune >= cur_ub, sort, deduplicate by (hash, mask), truncate to beam_width
        bk.erase(std::remove_if(bk.begin(), bk.end(),
                                [&](const BeamNode& x) { return x.peak >= cur_ub; }),
                 bk.end());
        if (bk.empty()) continue;

        std::sort(bk.begin(), bk.end(), [](const BeamNode& a, const BeamNode& b) {
            if (a.peak != b.peak) return a.peak < b.peak;
            if (a.live != b.live) return a.live < b.live;
            return a.tie < b.tie;
        });

        std::vector<BeamNode> kept;
        kept.reserve(std::min(static_cast<int>(bk.size()), beam_width));
        std::unordered_set<uint64_t> seen_h;
        seen_h.reserve(static_cast<size_t>(beam_width) * 2 + 8);
        for (auto& node : bk) {
            if (seen_h.insert(node.hash).second) {
                kept.push_back(std::move(node));
                if (static_cast<int>(kept.size()) >= beam_width) break;
            }
        }
        bk = std::move(kept);

        SimState base_st;
        for (int bi = 0; bi < static_cast<int>(bk.size()); ++bi) {
            if (elapsed_ms_since(t_start) > time_limit_ms) break;
            if (bk[bi].peak >= cur_ub) continue;
            build_sim_from_mask(bk[bi].mask, bk[bi].peak, base_st);

            // Expand top ready choices (cap branching at 16 for speed if very wide)
            std::vector<int> r_indices(base_st.ready.size());
            std::iota(r_indices.begin(), r_indices.end(), 0);
            if (r_indices.size() > 16) {
                std::partial_sort(r_indices.begin(), r_indices.begin() + 16, r_indices.end(),
                                  [&](int i1, int i2) {
                    auto sc = [&](int u) {
                        double s = -0.3 * dv.out_deg[u] + 0.05 * dv.depth[u];
                        if (!dv.any_unit[u]) {
                            int a = dv.pred_a[u], b = dv.pred_b[u];
                            if (a >= 0) s += 2.0 / std::max(1, base_st.rem_uses[a]);
                            if (b >= 0 && b != a) s += 2.0 / std::max(1, base_st.rem_uses[b]);
                        }
                        return s;
                    };
                    return sc(base_st.ready[i1]) > sc(base_st.ready[i2]);
                });
                r_indices.resize(16);
            }

            for (int ridx : r_indices) {
                int choice = base_st.ready[ridx];
                SimState nxt = base_st;
                nxt.fire_index(dv, ridx);
                if (nxt.peak >= cur_ub) continue;
                nxt.run_dominance_cascade(dv);
                if (nxt.peak >= cur_ub) continue;

                BeamNode child;
                child.mask = bk[bi].mask;
                child.hash = bk[bi].hash;
                for (int u : nxt.order) {
                    child.mask[u >> 6] |= (1ULL << (u & 63));
                    child.hash ^= zobrist[u];
                }
                child.peak = nxt.peak;
                child.live = nxt.live;
                double rem_sum = 0.0;
                for (int u = 0; u < dv.N; ++u) {
                    if (nxt.done[u] && nxt.rem_uses[u] > 0) {
                        rem_sum -= 1.0 / (nxt.rem_uses[u] + 1);
                    }
                }
                child.tie = rem_sum - 0.05 * static_cast<double>(nxt.order.size());
                child.parent_bucket = k;
                child.parent_idx = bi;
                child.choice_node = choice;

                int nk = nxt.scheduled;
                if (nk == n_total) {
                    cur_ub = nxt.peak;
                    improved = true;
                    buckets[n_total].push_back(std::move(child));
                    best_final_idx = static_cast<int>(buckets[n_total].size()) - 1;
                } else {
                    buckets[nk].push_back(std::move(child));
                }
            }
        }
    }

    if (!improved || best_final_idx < 0) return false;

    // Reconstruct exact order by replaying the winning chain of choice_nodes
    std::vector<int> choices;
    int cb = n_total, ci = best_final_idx;
    while (cb > init_st.scheduled) {
        const auto& bn = buckets[cb][ci];
        choices.push_back(bn.choice_node);
        cb = bn.parent_bucket;
        ci = bn.parent_idx;
    }
    std::reverse(choices.begin(), choices.end());

    SimState replay;
    replay.init(dv);
    replay.run_dominance_cascade(dv);
    for (int cnode : choices) {
        int found = -1;
        for (int i = 0; i < static_cast<int>(replay.ready.size()); ++i) {
            if (replay.ready[i] == cnode) { found = i; break; }
        }
        if (found < 0) return false; // shouldn't happen
        replay.fire_index(dv, found);
        replay.run_dominance_cascade(dv);
    }
    if (static_cast<int>(replay.order.size()) != n_total) return false;

    EvalStats ev = evaluate_order(dv, replay.order);
    if (ev.peak < upper_bound_peak) {
        best_order = std::move(replay.order);
        best_stats = std::move(ev);
        return true;
    }
    return false;
}

// ============================================================================
// Stage 4a: Bottleneck-Guided Simulated Annealing on Fixed DAG Order
// ============================================================================

inline void run_fixed_dag_sa(const DagView& dv,
                             int max_iters,
                             double time_limit_ms,
                             Clock::time_point t_start,
                             int target_registers,
                             bool early_stop,
                             uint64_t seed,
                             std::vector<int>& best_order,
                             EvalStats& best_stats) {
    if (dv.num_active_non_starts <= 2 || max_iters <= 0) return;
    Rng rng(seed ^ 0xa5a5a5a55a5a5a5aULL);

    // Initialize priority vector from best_order (higher prio = earlier in order)
    std::vector<double> cur_prio(static_cast<size_t>(dv.N), 0.0);
    const int n = static_cast<int>(best_order.size());
    for (int i = 0; i < n; ++i) {
        cur_prio[best_order[i]] = static_cast<double>(n - i);
    }

    EvalStats cur_stats;
    std::vector<int> cur_order = decode_priorities(dv, cur_prio, &cur_stats);
    if (cur_stats.energy() < best_stats.energy()) {
        best_stats = cur_stats;
        best_order = cur_order;
    } else {
        cur_stats = best_stats;
        cur_order = best_order;
    }

    double cur_E = cur_stats.energy();
    double best_E = best_stats.energy();

    const double T0 = 2.5e5;
    const double T1 = 50.0;

    std::vector<int> cand_nodes;
    cand_nodes.reserve(static_cast<size_t>(dv.N));

    for (int iter = 0; iter < max_iters; ++iter) {
        if ((iter & 15) == 0 && elapsed_ms_since(t_start) > time_limit_ms) break;
        if (early_stop && best_stats.peak <= target_registers) break;

        double frac = static_cast<double>(iter) / std::max(1, max_iters - 1);
        double T = T0 * std::pow(T1 / T0, frac);

        // Find a bottleneck step t* where step_reg_need == cur_stats.peak
        cand_nodes.clear();
        std::vector<int> peak_steps;
        for (int t = 0; t < n; ++t) {
            if (cur_stats.step_reg_need[t] >= cur_stats.peak - 1) {
                peak_steps.push_back(t + 1); // 1-indexed step
            }
        }
        int t_star = peak_steps.empty()
                         ? (rng.next_int(n) + 1)
                         : peak_steps[rng.next_int(static_cast<int>(peak_steps.size()))];

        // Collect nodes live across t_star or executing near t_star
        for (int u : dv.active_non_start_ids) {
            int b = cur_stats.birth[u], d = cur_stats.death[u];
            if ((b <= t_star && d >= t_star) || std::abs(b - t_star) <= 4) {
                cand_nodes.push_back(u);
            }
        }
        if (cand_nodes.empty()) cand_nodes = dv.active_non_start_ids;

        int move_type = rng.next_int(100);
        std::vector<std::pair<int, double>> undo;

        if (move_type < 45) {
            // Single bottleneck node priority shift (move earlier or later)
            int u = cand_nodes[rng.next_int(static_cast<int>(cand_nodes.size()))];
            undo.push_back({u, cur_prio[u]});
            double delta = (rng.next_double() * 2.0 - 1.0) * std::max(6.0, 0.45 * n);
            cur_prio[u] += delta;
        } else if (move_type < 80) {
            // Swap priorities of two nodes (one bottleneck, one nearby/random)
            int u = cand_nodes[rng.next_int(static_cast<int>(cand_nodes.size()))];
            int v = dv.active_non_start_ids[rng.next_int(static_cast<int>(dv.active_non_start_ids.size()))];
            if (u == v) continue;
            undo.push_back({u, cur_prio[u]});
            undo.push_back({v, cur_prio[v]});
            std::swap(cur_prio[u], cur_prio[v]);
        } else {
            // Shift a pass-through value's consumers earlier (or producer later)
            int u = cand_nodes[rng.next_int(static_cast<int>(cand_nodes.size()))];
            double target_p = cur_prio[u] + (rng.next_double() * 0.3 * n);
            for (int c : dv.children[u]) {
                if (dv.active[c] && !dv.is_start[c]) {
                    undo.push_back({c, cur_prio[c]});
                    cur_prio[c] = target_p + (rng.next_double() - 0.5) * 4.0;
                }
            }
            if (undo.empty()) {
                undo.push_back({u, cur_prio[u]});
                cur_prio[u] -= rng.next_double() * 0.35 * n;
            }
        }

        EvalStats nxt_stats;
        std::vector<int> nxt_order = decode_priorities(dv, cur_prio, &nxt_stats);
        double nxt_E = nxt_stats.energy();
        double dE = nxt_E - cur_E;

        if (dE <= 0.0 || rng.next_double() < std::exp(-dE / T)) {
            cur_E = nxt_E;
            cur_stats = std::move(nxt_stats);
            cur_order = std::move(nxt_order);
            if (cur_E < best_E) {
                best_E = cur_E;
                best_stats = cur_stats;
                best_order = cur_order;
            }
        } else {
            for (const auto& [u, old_p] : undo) cur_prio[u] = old_p;
        }
    }
}

// ============================================================================
// Full Fixed-DAG Scheduler Pipeline (Stages 1-4a)
// ============================================================================

inline void resolve_mode_defaults(ScheduleOptions& opts, int N) {
    if (opts.mode == Mode::Fast) {
        if (opts.num_restarts < 0) opts.num_restarts = (N <= 250) ? 16 : 6;
        if (opts.beam_width < 0) opts.beam_width = (N <= 220) ? 12 : 0;
        if (opts.sa_iterations < 0) opts.sa_iterations = (N <= 250) ? 180 : 40;
        if (opts.time_budget_ms < 0.0) opts.time_budget_ms = 8.0;
    } else if (opts.mode == Mode::Thorough) {
        if (opts.num_restarts < 0) opts.num_restarts = (N <= 300) ? 64 : 16;
        if (opts.beam_width < 0) opts.beam_width = (N <= 300) ? 80 : 0;
        if (opts.sa_iterations < 0) opts.sa_iterations = (N <= 300) ? 2500 : 300;
        if (opts.time_budget_ms < 0.0) opts.time_budget_ms = 500.0;
    } else {
        if (opts.num_restarts < 0) opts.num_restarts = 16;
        if (opts.beam_width < 0) opts.beam_width = 16;
        if (opts.sa_iterations < 0) opts.sa_iterations = 200;
        if (opts.time_budget_ms < 0.0) opts.time_budget_ms = 50.0;
    }
}

inline std::pair<std::vector<int>, EvalStats>
solve_dag_view(const DagView& dv,
               const ScheduleOptions& opts,
               Clock::time_point t_start,
               double stage_budget_ms,
               uint64_t seed) {
    std::vector<int> best_order;
    EvalStats best_stats;
    best_stats.peak = std::numeric_limits<int>::max();

    if (dv.num_active_non_starts == 0) {
        best_stats = evaluate_order(dv, best_order);
        return {best_order, best_stats};
    }

    auto consider = [&](std::vector<int>&& ord) {
        if (static_cast<int>(ord.size()) != dv.num_active_non_starts) return;
        EvalStats ev = evaluate_order(dv, ord);
        if (best_order.empty() || ev.peak < best_stats.peak ||
            (ev.peak == best_stats.peak && ev.energy() < best_stats.energy())) {
            best_order = std::move(ord);
            best_stats = std::move(ev);
        }
    };

    auto done_early = [&]() {
        return opts.early_stop_at_target && best_stats.peak <= opts.target_registers;
    };

    Rng rng(seed);

    // Stage 1: Fast deterministic portfolio
    consider(heuristic_weighted(dv, 2.5, 0.35, 0.08, 0.05, 0.25, 0.0, rng));
    if (done_early()) return {best_order, best_stats};

    consider(heuristic_weighted(dv, 3.0, 0.60, 0.02, 0.20, 0.10, 0.0, rng));
    if (done_early()) return {best_order, best_stats};

    consider(heuristic_weighted(dv, 1.5, 0.20, 0.40, 0.00, 0.30, 0.0, rng));
    if (done_early()) return {best_order, best_stats};

    if ((dv.num_active_non_starts <= 600 && elapsed_ms_since(t_start) < stage_budget_ms * 0.5) ||
        (dv.num_active_non_starts <= 1200 && best_stats.peak > opts.target_registers)) {
        consider(heuristic_sink_cluster(dv, 1));
        if (done_early()) return {best_order, best_stats};

        consider(heuristic_sink_cluster(dv, 2));
        if (done_early()) return {best_order, best_stats};

        if (dv.num_active_non_starts <= 600 && elapsed_ms_since(t_start) < stage_budget_ms * 0.55) {
            consider(heuristic_sink_cluster(dv, 0));
            if (done_early()) return {best_order, best_stats};
        }
    }

    if (dv.num_active_non_starts <= 400 && elapsed_ms_since(t_start) < stage_budget_ms * 0.6) {
        consider(heuristic_min_cost_to_kill(dv));
        if (done_early()) return {best_order, best_stats};
    }

    if (dv.num_active_non_starts <= 350 && elapsed_ms_since(t_start) < stage_budget_ms * 0.7) {
        int max_cands = (opts.mode == Mode::Fast) ? 16 : 32;
        consider(heuristic_cascade_lookahead(dv, max_cands));
        if (done_early()) return {best_order, best_stats};
    }

    // Stage 2: Randomized multi-start perturbed heuristics
    const double restart_deadline = stage_budget_ms * 0.35;
    for (int r = 0; r < opts.num_restarts; ++r) {
        if (elapsed_ms_since(t_start) > restart_deadline && r >= 4) break;
        double w_rem = 0.5 + 4.0 * rng.next_double();
        double w_out = 0.0 + 1.2 * rng.next_double();
        double w_dep = -0.2 + 0.8 * rng.next_double();
        double w_hgt = -0.2 + 0.8 * rng.next_double();
        double w_su  = -0.3 + 1.0 * rng.next_double();
        double noise = 0.05 + 0.45 * rng.next_double();
        consider(heuristic_weighted(dv, w_rem, w_out, w_dep, w_hgt, w_su, noise, rng));
        if (done_early()) return {best_order, best_stats};
    }

    // Stage 3: Bucketed dominance-cascade beam search (prunes >= best_stats.peak!)
    if (opts.beam_width > 0 && dv.N <= 320 && elapsed_ms_since(t_start) < stage_budget_ms * 0.75) {
        double beam_deadline = stage_budget_ms * 0.72;
        while (elapsed_ms_since(t_start) < beam_deadline) {
            if (done_early()) return {best_order, best_stats};
            bool imp = run_beam_search(dv, opts.beam_width, best_stats.peak,
                                       beam_deadline, t_start, rng.next_u64(),
                                       best_order, best_stats);
            if (!imp) break;
        }
    }

    // Stage 4a: Bottleneck-guided SA on topological order
    if (!done_early() && opts.sa_iterations > 0 && elapsed_ms_since(t_start) < stage_budget_ms) {
        run_fixed_dag_sa(dv, opts.sa_iterations, stage_budget_ms, t_start,
                         opts.target_registers, opts.early_stop_at_target,
                         rng.next_u64(), best_order, best_stats);
    }

    return {best_order, best_stats};
}

// Helper: convert ValueGraph + recipe selection array to FixedDag
// recipe_idx[v] == -2 means zero-dep unit (reg[0]/reg[0])
inline FixedDag value_graph_to_fixed_dag(const ValueGraph& vg,
                                         const std::vector<int>& recipe_idx) {
    FixedDag dag;
    const int N = static_cast<int>(vg.values.size());
    dag.num_nodes = N;
    dag.values = vg.values;
    dag.is_start = vg.is_start;
    dag.is_target = vg.is_target;
    dag.start_node_ids = vg.start_node_ids;
    dag.pred_a.assign(static_cast<size_t>(N), -1);
    dag.pred_b.assign(static_cast<size_t>(N), -1);
    dag.op.assign(static_cast<size_t>(N), Op::Add);
    dag.any_defined_unit.assign(static_cast<size_t>(N), false);

    for (int v = 0; v < N; ++v) {
        if (vg.is_start[v]) continue;
        int ri = recipe_idx[v];
        if (ri == -2 && vg.has_unit_zero_dep && v == vg.unit_node) {
            dag.any_defined_unit[v] = true;
            dag.op[v] = Op::Div;
        } else if (ri >= 0 && ri < static_cast<int>(vg.recipes[v].size())) {
            const auto& rec = vg.recipes[v][ri];
            dag.pred_a[v] = rec.a;
            dag.pred_b[v] = rec.b;
            dag.op[v] = rec.op;
        }
    }
    return dag;
}

// Check if active backward closure of targets under recipe_idx is acyclic and complete
inline bool check_recipe_assignment_acyclic(const ValueGraph& vg,
                                            const std::vector<int>& recipe_idx) {
    const int N = static_cast<int>(vg.values.size());
    // 0 = unvisited, 1 = on recursion stack, 2 = done
    std::vector<uint8_t> color(static_cast<size_t>(N), 0);
    std::vector<std::pair<int, int>> st;
    st.reserve(static_cast<size_t>(N));

    for (int t : vg.target_node_ids) {
        if (color[t] == 2) continue;
        st.push_back({t, 0});
        while (!st.empty()) {
            auto& [u, state] = st.back();
            if (state == 0) {
                if (color[u] == 2) { st.pop_back(); continue; }
                color[u] = 1;
                state = 1;
                if (vg.is_start[u]) continue;
                int ri = recipe_idx[u];
                if (ri == -2 && vg.has_unit_zero_dep && u == vg.unit_node) continue;
                if (ri < 0 || ri >= static_cast<int>(vg.recipes[u].size())) return false;
                const auto& rec = vg.recipes[u][ri];
                int preds[2] = {rec.a, rec.b};
                for (int p : preds) {
                    if (p < 0 || p >= N) return false;
                    if (color[p] == 1) return false; // cycle!
                    if (color[p] == 0) st.push_back({p, 0});
                }
            } else {
                color[u] = 2;
                st.pop_back();
            }
        }
    }
    return true;
}

// Ensure every node in ValueGraph has a valid acyclic recipe (using forward expansion) if needed
inline bool repair_acyclic_for_swap(const ValueGraph& vg,
                                    std::vector<int>& recipe_idx,
                                    int changed_node) {
    (void)changed_node;
    return check_recipe_assignment_acyclic(vg, recipe_idx);
}

// Quick fast schedule evaluation for SA inner loop on a recipe assignment
inline std::pair<std::vector<int>, EvalStats>
quick_schedule_dag(const DagView& dv, Rng& rng, bool use_lookahead = false) {
    std::vector<int> best_ord;
    EvalStats best_ev;
    best_ev.peak = 1e9;
    auto try_ord = [&](std::vector<int>&& ord) {
        EvalStats ev = evaluate_order(dv, ord);
        if (best_ord.empty() || ev.peak < best_ev.peak ||
            (ev.peak == best_ev.peak && ev.energy() < best_ev.energy())) {
            best_ord = std::move(ord);
            best_ev = std::move(ev);
        }
    };
    try_ord(heuristic_weighted(dv, 2.5, 0.35, 0.08, 0.05, 0.25, 0.0, rng));
    try_ord(heuristic_weighted(dv, 3.0, 0.60, 0.02, 0.20, 0.10, 0.0, rng));
    if (use_lookahead && dv.num_active_non_starts <= 250) {
        try_ord(heuristic_cascade_lookahead(dv, 12));
    }
    return {best_ord, best_ev};
}

} // namespace detail

// ============================================================================
// Exact Register Allocation & Peak Computation
// ============================================================================

inline int compute_schedule_peak(const FixedDag& dag, const std::vector<int>& order) {
    detail::DagView dv = detail::build_dag_view(dag, false);
    return detail::evaluate_order(dv, order).peak;
}

inline int compute_program_peak_live(const PuzzleSpec& spec,
                                     const std::vector<Instruction>& program) {
    std::string err;
    FixedDag dag = lift_program_to_fixed_dag(spec, program, &err);
    if (!err.empty()) return -1;
    std::vector<int> order;
    order.reserve(program.size());
    for (int u = 0; u < dag.num_nodes; ++u) {
        if (!dag.is_start[u]) order.push_back(u);
    }
    return compute_schedule_peak(dag, order);
}

inline ScheduleResult allocate_registers(const PuzzleSpec& spec,
                                         const FixedDag& dag,
                                         const std::vector<int>& order,
                                         int target_registers = 48,
                                         bool verify = true,
                                         bool check_competition_limits = true) {
    ScheduleResult res;
    const int N = dag.num_nodes;
    const int m = static_cast<int>(dag.start_node_ids.size());

    // Count exact remaining uses of each node in `order`
    std::vector<int> rem_uses(static_cast<size_t>(N), 0);
    for (int u : order) {
        if (u < 0 || u >= N || dag.is_start[u]) {
            res.error = "invalid node in topological order";
            return res;
        }
        bool is_unit = (u < static_cast<int>(dag.any_defined_unit.size()) && dag.any_defined_unit[u]);
        if (!is_unit) {
            int a = dag.pred_a[u], b = dag.pred_b[u];
            if (a < 0 || b < 0 || a >= N || b >= N) {
                res.error = "missing operand in FixedDag";
                return res;
            }
            rem_uses[a]++;
            if (b != a) rem_uses[b]++;
        }
    }

    // Track register allocation
    std::vector<int> reg_of(static_cast<size_t>(N), -1);
    int alloc_cap = std::max(target_registers, m + 16);
    std::vector<uint8_t> busy(static_cast<size_t>(alloc_cap), 0);

    int live = 0;
    for (int k = 0; k < m; ++k) {
        int snode = dag.start_node_ids[k];
        if (snode >= 0 && reg_of[snode] < 0 && rem_uses[snode] > 0) {
            reg_of[snode] = k;
            busy[k] = 1;
            live++;
        }
    }

    int peak = std::max(m, live);
    res.program.reserve(order.size());

    for (size_t step = 0; step < order.size(); ++step) {
        int u = order[step];
        bool is_unit = (u < static_cast<int>(dag.any_defined_unit.size()) && dag.any_defined_unit[u]);

        int ri = 0, rj = 0;
        int kills = 0;
        int freed1 = -1, freed2 = -1;

        if (is_unit) {
            if (m == 0) {
                res.error = "cannot use reg[0]/reg[0] when starting_values is empty";
                return res;
            }
            ri = 0;
            rj = 0;
        } else {
            int a = dag.pred_a[u], b = dag.pred_b[u];
            ri = reg_of[a];
            rj = reg_of[b];
            if (ri < 0 || rj < 0) {
                res.error = "topological order violated: operand not in register";
                return res;
            }
            if (--rem_uses[a] == 0) {
                busy[ri] = 0;
                freed1 = ri;
                kills++;
            }
            if (b != a && --rem_uses[b] == 0) {
                busy[rj] = 0;
                freed2 = rj;
                kills++;
            }
        }

        int reg_need = live + (kills == 0 ? 1 : 0);
        if (reg_need > peak) peak = reg_need;

        // Choose destination register d: prefer overwriting a dying operand register, else lowest free
        int d = -1;
        if (freed1 >= 0 && !busy[freed1]) d = freed1;
        else if (freed2 >= 0 && !busy[freed2]) d = freed2;
        else {
            for (int r = 0; r < static_cast<int>(busy.size()); ++r) {
                if (!busy[r]) { d = r; break; }
            }
            if (d < 0) {
                d = static_cast<int>(busy.size());
                busy.resize(static_cast<size_t>(d + 32), 0);
            }
        }

        if (ri >= 256 || rj >= 256 || d >= 256) {
            res.peak_registers = peak;
            res.num_instructions = static_cast<int>(order.size());
            res.error = "peak registers exceeds 255";
            return res;
        }

        res.program.push_back({dag.op[u], static_cast<uint8_t>(ri),
                               static_cast<uint8_t>(rj), static_cast<uint8_t>(d)});

        if (rem_uses[u] > 0) {
            reg_of[u] = d;
            busy[d] = 1;
            live = live - kills + 1;
        } else {
            live = live - kills;
        }
    }

    res.peak_registers = peak;
    res.num_instructions = static_cast<int>(res.program.size());
    res.topo_order = order;
    res.feasible = (peak <= target_registers);
    res.valid_program = true;

    if (verify) {
        int verify_regs = res.feasible ? target_registers : peak;
        VerifyResult vr = verify_program(spec, res.program, verify_regs,
                                         res.feasible && check_competition_limits);
        res.verified = vr.ok;
        if (!vr.ok) {
            res.valid_program = false;
            res.feasible = false;
            res.error = "verification failed: " + vr.error;
        }
    }
    return res;
}

// ============================================================================
// Stage 5: Optional Cheap Recomputation Fallback (ONLY if peak > target_regs)
// ============================================================================

namespace detail {

inline bool try_recomputation_repair(const PuzzleSpec& spec,
                                     const FixedDag& base_dag,
                                     const ValueGraph* vg_opt,
                                     const std::vector<int>& base_order,
                                     const EvalStats& base_stats,
                                     const ScheduleOptions& opts,
                                     int remaining_recomps,
                                     Clock::time_point t_start,
                                     double total_budget_ms,
                                     FixedDag& out_dag,
                                     std::vector<int>& out_order,
                                     EvalStats& out_stats,
                                     int& out_recomps_used) {
    if (remaining_recomps <= 0 || base_stats.peak <= opts.target_registers) return false;
    if (elapsed_ms_since(t_start) > total_budget_ms) return false;

    const int n = static_cast<int>(base_order.size());
    if (n == 0) return false;

    // Identify bottleneck steps
    std::vector<int> bottleneck_steps;
    for (int t = 0; t < n; ++t) {
        if (base_stats.step_reg_need[t] == base_stats.peak) {
            bottleneck_steps.push_back(t + 1); // 1-indexed
        }
    }
    if (bottleneck_steps.empty()) return false;
    const int b_first = bottleneck_steps.front();
    const int b_last = bottleneck_steps.back();

    // Build map value -> list of existing node ids in base_dag, and step position of each node
    std::vector<int> pos(static_cast<size_t>(base_dag.num_nodes), -1);
    for (int u = 0; u < base_dag.num_nodes; ++u) {
        if (base_dag.is_start[u]) pos[u] = 0;
    }
    for (int t = 0; t < n; ++t) pos[base_order[t]] = t + 1;

    // Consumer list in base_order
    std::vector<std::vector<int>> consumers(static_cast<size_t>(base_dag.num_nodes));
    for (int u : base_order) {
        if (u < static_cast<int>(base_dag.any_defined_unit.size()) && base_dag.any_defined_unit[u]) continue;
        int a = base_dag.pred_a[u], b = base_dag.pred_b[u];
        if (a >= 0) consumers[a].push_back(u);
        if (b >= 0 && b != a) consumers[b].push_back(u);
    }

    // Score candidate pass-through nodes v spanning the bottleneck
    struct Candidate {
        int v;
        int span_coverage;
        int late_consumers;
        int early_consumers;
        int split_step;
    };
    std::vector<Candidate> cands;
    for (int v = 0; v < base_dag.num_nodes; ++v) {
        if (pos[v] < 0) continue;
        int birth = base_stats.birth[v];
        int death = base_stats.death[v];
        if (birth >= b_last || death <= b_first) continue;

        int cov = 0;
        for (int s : bottleneck_steps) {
            if (birth < s && s < death) cov++;
        }
        if (cov == 0) continue;

        // Find split point: consumers strictly after b_first (or after b_last)
        int early_c = 0, late_c = 0;
        for (int c : consumers[v]) {
            if (pos[c] <= b_first) early_c++;
            else late_c++;
        }
        if (late_c == 0) continue;
        cands.push_back({v, cov, late_c, early_c, b_first});
    }

    std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
        if (a.span_coverage != b.span_coverage) return a.span_coverage > b.span_coverage;
        return a.late_consumers < b.late_consumers;
    });
    if (cands.size() > 16) cands.resize(16);

    // Map value -> latest-born active node id (so chained 2-step recomputations reuse late clones!)
    std::unordered_map<uint64_t, int> val_to_base_node;
    for (int u = 0; u < base_dag.num_nodes; ++u) {
        if (pos[u] >= 0) {
            auto it = val_to_base_node.find(base_dag.values[u]);
            if (it == val_to_base_node.end() || pos[u] > pos[it->second]) {
                val_to_base_node[base_dag.values[u]] = u;
            }
        }
    }

    bool found_better = false;
    FixedDag best_dag = base_dag;
    std::vector<int> best_ord = base_order;
    EvalStats best_ev = base_stats;
    int best_recomps = 0;

    ScheduleOptions sub_opts = opts;
    sub_opts.mode = Mode::Fast;
    sub_opts.num_restarts = 8;
    sub_opts.beam_width = (base_dag.num_nodes <= 250) ? 16 : 0;
    sub_opts.sa_iterations = 80;
    sub_opts.max_recomputations = 0;

    for (const auto& cand : cands) {
        if (elapsed_ms_since(t_start) > total_budget_ms) break;
        int v = cand.v;
        uint64_t v_val = base_dag.values[v];

        // Gather candidate recipes for recomputing v_val
        struct RecompRecipe {
            int a;
            int b;
            Op op;
            bool unit_zero;
            int score; // lower is better (operands already live late!)
        };
        std::vector<RecompRecipe> rrecs;

        // Special zero-dependency unit recomputation for value 1!
        if (v_val == 1ULL && !spec.starting_values.empty()) {
            rrecs.push_back({-1, -1, Op::Div, true, -1000});
        }
        // Original recipe of v (if non-start) + latest-clone variant (chains off prior recomputations!)
        if (!base_dag.is_start[v] &&
            !(v < static_cast<int>(base_dag.any_defined_unit.size()) && base_dag.any_defined_unit[v])) {
            int a = base_dag.pred_a[v], b = base_dag.pred_b[v];
            int sc = 0;
            if (base_stats.death[a] <= b_last) sc += 50;
            if (base_stats.death[b] <= b_last) sc += 50;
            rrecs.push_back({a, b, base_dag.op[v], false, sc});
            auto ita = val_to_base_node.find(base_dag.values[a]);
            auto itb = val_to_base_node.find(base_dag.values[b]);
            if (ita != val_to_base_node.end() && itb != val_to_base_node.end()) {
                int la = ita->second, lb = itb->second;
                if ((la != a || lb != b) && la != v && lb != v) {
                    int lsc = 0;
                    if (base_stats.death[la] <= b_last) lsc += 50;
                    if (base_stats.death[lb] <= b_last) lsc += 50;
                    if (pos[la] > b_first) lsc -= 20;
                    if (pos[lb] > b_first) lsc -= 20;
                    rrecs.push_back({la, lb, base_dag.op[v], false, lsc});
                }
            }
        }
        // Cross-recipes from ValueGraph (including start_recomp_recipes!)
        if (vg_opt != nullptr) {
            int vg_id = -1;
            for (int i = 0; i < static_cast<int>(vg_opt->values.size()); ++i) {
                if (vg_opt->values[i] == v_val) { vg_id = i; break; }
            }
            if (vg_id >= 0) {
                const auto& rlist = vg_opt->is_start[vg_id]
                                        ? vg_opt->start_recomp_recipes[vg_id]
                                        : vg_opt->recipes[vg_id];
                for (const auto& r : rlist) {
                    auto ita = val_to_base_node.find(vg_opt->values[r.a]);
                    auto itb = val_to_base_node.find(vg_opt->values[r.b]);
                    if (ita == val_to_base_node.end() || itb == val_to_base_node.end()) continue;
                    int a = ita->second, b = itb->second;
                    if (a == v || b == v) continue;
                    int sc = 0;
                    if (base_stats.death[a] <= b_last) sc += 50;
                    if (base_stats.death[b] <= b_last) sc += 50;
                    if (pos[a] > b_first) sc -= 10;
                    if (pos[b] > b_first) sc -= 10;
                    rrecs.push_back({a, b, r.op, false, sc});
                }
            }
        }

        std::sort(rrecs.begin(), rrecs.end(), [](const RecompRecipe& x, const RecompRecipe& y) {
            return x.score < y.score;
        });
        if (rrecs.size() > 4) rrecs.resize(4);

        for (const auto& rr : rrecs) {
            if (elapsed_ms_since(t_start) > total_budget_ms) break;
            // Clone v into new node v_dup and redirect late consumers (> split_step) to v_dup
            FixedDag mod = base_dag;
            int v_dup = mod.num_nodes++;
            mod.values.push_back(v_val);
            mod.is_start.push_back(false);
            mod.is_target.push_back(false);
            mod.pred_a.push_back(rr.unit_zero ? -1 : rr.a);
            mod.pred_b.push_back(rr.unit_zero ? -1 : rr.b);
            mod.op.push_back(rr.op);
            mod.any_defined_unit.push_back(rr.unit_zero);

            // Check no late consumer is an ancestor of rr.a or rr.b (acyclicity)
            int redirected = 0;
            for (int c : consumers[v]) {
                if (pos[c] > cand.split_step) {
                    if (!rr.unit_zero && (c == rr.a || c == rr.b)) continue;
                    if (mod.pred_a[c] == v) mod.pred_a[c] = v_dup;
                    if (mod.pred_b[c] == v) mod.pred_b[c] = v_dup;
                    redirected++;
                }
            }
            if (redirected == 0) continue;

            // Verify acyclicity quickly
            DagView dv = build_dag_view(mod, opts.prune_dead_nodes);
            std::vector<int> rem(static_cast<size_t>(dv.N), 0);
            int visited = 0;
            std::vector<int> q;
            for (int u = 0; u < dv.N; ++u) {
                if (!dv.active[u]) continue;
                if (dv.is_start[u] || dv.any_unit[u]) q.push_back(u);
                else rem[u] = dv.in_deg[u];
            }
            for (size_t qi = 0; qi < q.size(); ++qi) {
                int u = q[qi];
                visited++;
                for (int c : dv.children[u]) {
                    if (--rem[c] == 0) q.push_back(c);
                }
            }
            int active_cnt = 0;
            for (int u = 0; u < dv.N; ++u) if (dv.active[u]) active_cnt++;
            if (visited != active_cnt) continue; // cycle introduced

            auto [ord, ev] = solve_dag_view(dv, sub_opts, t_start,
                                            std::min(total_budget_ms, elapsed_ms_since(t_start) + 25.0),
                                            opts.seed ^ static_cast<uint64_t>(v * 131 + rr.score));
            if (ev.peak < best_ev.peak ||
                (ev.peak == best_ev.peak && ev.energy() < best_ev.energy())) {
                found_better = true;
                best_dag = std::move(mod);
                best_ord = std::move(ord);
                best_ev = std::move(ev);
                best_recomps = 1;
                if (best_ev.peak <= opts.target_registers) {
                    out_dag = std::move(best_dag);
                    out_order = std::move(best_ord);
                    out_stats = std::move(best_ev);
                    out_recomps_used = 1;
                    return true;
                }
                if (best_ev.peak < base_stats.peak && remaining_recomps > 1) {
                    break;
                }
            }
        }
        if (best_ev.peak < base_stats.peak && remaining_recomps > 1) {
            break;
        }
    }

    if (found_better && remaining_recomps > 1 && best_ev.peak > opts.target_registers) {
        FixedDag rec_dag;
        std::vector<int> rec_ord;
        EvalStats rec_ev;
        int extra = 0;
        if (try_recomputation_repair(spec, best_dag, vg_opt, best_ord, best_ev, opts,
                                     remaining_recomps - 1, t_start, total_budget_ms,
                                     rec_dag, rec_ord, rec_ev, extra)) {
            if (rec_ev.peak < best_ev.peak) {
                out_dag = std::move(rec_dag);
                out_order = std::move(rec_ord);
                out_stats = std::move(rec_ev);
                out_recomps_used = best_recomps + extra;
                return true;
            }
        }
    }

    if (found_better) {
        out_dag = std::move(best_dag);
        out_order = std::move(best_ord);
        out_stats = std::move(best_ev);
        out_recomps_used = best_recomps;
        return true;
    }
    return false;
}

// ============================================================================
// Stage 4b: Cross-Recipe Joint Optimization (Greedy Bottleneck + Recipe SA)
// ============================================================================

inline void optimize_value_graph_recipes(const ValueGraph& vg,
                                         const ScheduleOptions& opts,
                                         Clock::time_point t_start,
                                         double time_budget_ms,
                                         std::vector<int>& best_recipe_idx,
                                         std::vector<int>& best_order,
                                         EvalStats& best_stats) {
    const int N = static_cast<int>(vg.values.size());
    std::vector<int> multi_nodes;
    for (int v = 0; v < N; ++v) {
        if (vg.is_start[v]) continue;
        int count = static_cast<int>(vg.recipes[v].size()) +
                    ((vg.has_unit_zero_dep && v == vg.unit_node) ? 1 : 0);
        if (count >= 2) multi_nodes.push_back(v);
    }
    if (multi_nodes.empty()) return;

    Rng rng(opts.seed ^ 0x3c6ef372fe94f82bULL);
    auto done_early = [&]() {
        return opts.early_stop_at_target && best_stats.peak <= opts.target_registers;
    };

    // Helper: if value 1 is non-start and has zero-dep option, try switching unit_node to -2 immediately!
    if (vg.has_unit_zero_dep && vg.unit_node >= 0 && best_recipe_idx[vg.unit_node] != -2) {
        auto try_r = best_recipe_idx;
        try_r[vg.unit_node] = -2;
        if (check_recipe_assignment_acyclic(vg, try_r)) {
            FixedDag fd = value_graph_to_fixed_dag(vg, try_r);
            DagView dv = build_dag_view(fd, opts.prune_dead_nodes);
            auto [ord, ev] = quick_schedule_dag(dv, rng, true);
            if (ev.peak < best_stats.peak ||
                (ev.peak == best_stats.peak && ev.energy() < best_stats.energy())) {
                best_recipe_idx = std::move(try_r);
                best_order = std::move(ord);
                best_stats = std::move(ev);
                if (done_early()) return;
            }
        }
    }

    // Pass 1: Greedy Bottleneck-Targeted Cross-Recipe Improvement
    // Look for values live across peak steps and try alternative recipes for their late consumers or themselves!
    const int max_greedy_rounds = (opts.mode == Mode::Fast) ? 6 : 25;
    for (int round = 0; round < max_greedy_rounds; ++round) {
        if (done_early() || elapsed_ms_since(t_start) > time_budget_ms * 0.55) break;

        FixedDag cur_fd = value_graph_to_fixed_dag(vg, best_recipe_idx);
        DagView cur_dv = build_dag_view(cur_fd, opts.prune_dead_nodes);

        // Identify bottleneck steps
        std::vector<int> bsteps;
        for (int t = 0; t < static_cast<int>(best_stats.step_reg_need.size()); ++t) {
            if (best_stats.step_reg_need[t] == best_stats.peak) bsteps.push_back(t + 1);
        }
        if (bsteps.empty()) break;
        int b_mid = bsteps[bsteps.size() / 2];

        // Collect candidate nodes whose recipe change could shorten a bottleneck live range
        std::vector<int> focus_nodes;
        std::vector<uint8_t> in_focus(static_cast<size_t>(N), 0);
        auto add_focus = [&](int u) {
            if (u >= 0 && u < N && !vg.is_start[u] && cur_dv.active[u] && !in_focus[u]) {
                int cnt = static_cast<int>(vg.recipes[u].size()) +
                          ((vg.has_unit_zero_dep && u == vg.unit_node) ? 1 : 0);
                if (cnt >= 2) {
                    in_focus[u] = 1;
                    focus_nodes.push_back(u);
                }
            }
        };

        for (int x = 0; x < N; ++x) {
            if (!cur_dv.active[x]) continue;
            if (best_stats.birth[x] < b_mid && best_stats.death[x] > b_mid) {
                add_focus(x);
                for (int c : cur_dv.children[x]) {
                    if (best_stats.birth[c] >= b_mid) add_focus(c);
                }
            }
        }
        if (focus_nodes.empty()) break;

        bool improved_round = false;
        int tried = 0;
        const int max_tries = (opts.mode == Mode::Fast) ? 24 : 80;

        for (int u : focus_nodes) {
            if (tried >= max_tries || elapsed_ms_since(t_start) > time_budget_ms * 0.55) break;
            int old_r = best_recipe_idx[u];
            // Build candidate recipe indices for u
            std::vector<int> cand_rs;
            if (vg.has_unit_zero_dep && u == vg.unit_node && old_r != -2) cand_rs.push_back(-2);
            for (int ri = 0; ri < static_cast<int>(vg.recipes[u].size()); ++ri) {
                if (ri == old_r) continue;
                cand_rs.push_back(ri);
            }
            if (cand_rs.size() > 8) {
                // Sort by proximity of operands' births to u's birth (shorter live range!)
                int ub = best_stats.birth[u];
                std::partial_sort(cand_rs.begin(), cand_rs.begin() + 8, cand_rs.end(),
                                  [&](int r1, int r2) {
                    auto rscore = [&](int ri) -> int {
                        if (ri == -2) return -100000;
                        const auto& rc = vg.recipes[u][ri];
                        int ba = (best_stats.birth[rc.a] >= 0) ? best_stats.birth[rc.a] : -1000;
                        int bb = (best_stats.birth[rc.b] >= 0) ? best_stats.birth[rc.b] : -1000;
                        int pen = 0;
                        if (!cur_dv.active[rc.a]) pen += 200;
                        if (!cur_dv.active[rc.b]) pen += 200;
                        if (ba >= ub) pen += 100;
                        if (bb >= ub) pen += 100;
                        pen += std::abs(ub - ba) + std::abs(ub - bb);
                        return pen;
                    };
                    return rscore(r1) < rscore(r2);
                });
                cand_rs.resize(8);
            }

            for (int ri : cand_rs) {
                if (tried >= max_tries || elapsed_ms_since(t_start) > time_budget_ms * 0.55) break;
                tried++;
                best_recipe_idx[u] = ri;
                if (!check_recipe_assignment_acyclic(vg, best_recipe_idx)) {
                    best_recipe_idx[u] = old_r;
                    continue;
                }
                FixedDag nfd = value_graph_to_fixed_dag(vg, best_recipe_idx);
                DagView ndv = build_dag_view(nfd, opts.prune_dead_nodes);
                auto [nord, nev] = quick_schedule_dag(ndv, rng, false);

                bool better = false;
                if (nev.peak < best_stats.peak) better = true;
                else if (nev.peak == best_stats.peak && nev.energy() < best_stats.energy() - 1e-6) better = true;

                if (better) {
                    best_order = std::move(nord);
                    best_stats = std::move(nev);
                    improved_round = true;
                    if (done_early()) return;
                    break;
                } else {
                    best_recipe_idx[u] = old_r;
                }
            }
            if (improved_round) break;
        }
        if (!improved_round) break;
    }

    if (done_early()) return;

    // Pass 2: Joint Recipe-Swap Simulated Annealing (with periodic full reschedule on improvements)
    const int recipe_sa_iters = (opts.mode == Mode::Fast) ? 40 : 400;
    std::vector<int> cur_r = best_recipe_idx;
    EvalStats cur_stats = best_stats;
    double cur_E = cur_stats.energy();
    double best_E = best_stats.energy();

    const double T0 = 3.0e5;
    const double T1 = 100.0;

    for (int iter = 0; iter < recipe_sa_iters; ++iter) {
        if ((iter & 7) == 0 && elapsed_ms_since(t_start) > time_budget_ms * 0.85) break;
        if (done_early()) break;

        double frac = static_cast<double>(iter) / std::max(1, recipe_sa_iters - 1);
        double T = T0 * std::pow(T1 / T0, frac);

        // Pick node to swap recipe: 65% bottleneck-biased, 35% random multi-recipe node
        int u = -1;
        if (rng.next_int(100) < 65 && !cur_stats.step_reg_need.empty()) {
            int n_steps = static_cast<int>(cur_stats.step_reg_need.size());
            int b_step = 1;
            for (int t = 0; t < n_steps; ++t) {
                if (cur_stats.step_reg_need[t] == cur_stats.peak) { b_step = t + 1; break; }
            }
            std::vector<int> bcands;
            for (int mv : multi_nodes) {
                if (cur_stats.birth[mv] >= 0 &&
                    ((cur_stats.birth[mv] <= b_step && cur_stats.death[mv] >= b_step) ||
                     cur_stats.birth[mv] >= b_step)) {
                    bcands.push_back(mv);
                }
            }
            if (!bcands.empty()) u = bcands[rng.next_int(static_cast<int>(bcands.size()))];
        }
        if (u < 0) u = multi_nodes[rng.next_int(static_cast<int>(multi_nodes.size()))];

        int old_ri = cur_r[u];
        int total_opts = static_cast<int>(vg.recipes[u].size()) +
                         ((vg.has_unit_zero_dep && u == vg.unit_node) ? 1 : 0);
        if (total_opts < 2) continue;

        int pick = rng.next_int(total_opts);
        int new_ri = (pick == static_cast<int>(vg.recipes[u].size())) ? -2 : pick;
        if (new_ri == old_ri) continue;

        cur_r[u] = new_ri;
        if (!check_recipe_assignment_acyclic(vg, cur_r)) {
            cur_r[u] = old_ri;
            continue;
        }

        FixedDag nfd = value_graph_to_fixed_dag(vg, cur_r);
        DagView ndv = build_dag_view(nfd, opts.prune_dead_nodes);
        auto [nord, nev] = quick_schedule_dag(ndv, rng, false);
        double nxt_E = nev.energy();
        double dE = nxt_E - cur_E;

        if (dE <= 0.0 || rng.next_double() < std::exp(-dE / T)) {
            cur_E = nxt_E;
            cur_stats = std::move(nev);
            if (cur_E < best_E) {
                best_E = cur_E;
                best_recipe_idx = cur_r;
                best_order = std::move(nord);
                best_stats = cur_stats;
            }
        } else {
            cur_r[u] = old_ri;
        }
    }

    // Final deep polish on the winning recipe DAG (beam + SA) if budget remains!
    if (!done_early() && elapsed_ms_since(t_start) < time_budget_ms) {
        FixedDag win_fd = value_graph_to_fixed_dag(vg, best_recipe_idx);
        DagView win_dv = build_dag_view(win_fd, opts.prune_dead_nodes);
        auto [pord, pev] = solve_dag_view(win_dv, opts, t_start, time_budget_ms,
                                          opts.seed ^ 0xdeadbeef12345678ULL);
        if (pev.peak < best_stats.peak ||
            (pev.peak == best_stats.peak && pev.energy() < best_stats.energy())) {
            best_order = std::move(pord);
            best_stats = std::move(pev);
        }
    }
}

} // namespace detail

// ============================================================================
// Public High-Level Entry Points
// ============================================================================

inline ScheduleResult schedule_fixed_dag(const PuzzleSpec& spec,
                                         const FixedDag& dag,
                                         const ScheduleOptions& opts_in = {}) {
    auto t0 = detail::Clock::now();
    ScheduleOptions opts = opts_in;
    detail::resolve_mode_defaults(opts, dag.num_nodes);

    detail::DagView dv = detail::build_dag_view(dag, opts.prune_dead_nodes);

    // Check acyclicity and compute baseline topological order peak
    std::vector<int> base_order;
    base_order.reserve(static_cast<size_t>(dv.num_active_non_starts));
    {
        std::vector<int> rem(static_cast<size_t>(dv.N), 0);
        std::queue<int> q;
        for (int u = 0; u < dv.N; ++u) {
            if (!dv.active[u]) continue;
            if (dv.is_start[u]) {
                q.push(u);
            } else {
                rem[u] = dv.in_deg[u];
                if (dv.any_unit[u] || rem[u] == 0) q.push(u);
            }
        }
        while (!q.empty()) {
            int u = q.front();
            q.pop();
            if (!dv.is_start[u]) base_order.push_back(u);
            for (int c : dv.children[u]) {
                if (--rem[c] == 0) q.push(c);
            }
        }
    }
    if (static_cast<int>(base_order.size()) != dv.num_active_non_starts) {
        ScheduleResult err_res;
        err_res.error = "FixedDag contains a cycle";
        err_res.elapsed_ms = detail::elapsed_ms_since(t0);
        return err_res;
    }

    int baseline_peak = detail::evaluate_order(dv, base_order).peak;

    double main_budget = (opts.max_recomputations > 0) ? (opts.time_budget_ms * 0.80) : opts.time_budget_ms;
    auto [best_order, best_stats] = detail::solve_dag_view(dv, opts, t0, main_budget, opts.seed);

    FixedDag final_dag = dag;
    int recomps_used = 0;

    if (best_stats.peak > opts.target_registers && opts.max_recomputations > 0) {
        FixedDag rep_dag;
        std::vector<int> rep_ord;
        detail::EvalStats rep_ev;
        int rep_cnt = 0;
        double rep_budget = std::max(opts.time_budget_ms, detail::elapsed_ms_since(t0) + 25.0 * opts.max_recomputations);
        if (detail::try_recomputation_repair(spec, dag, nullptr, best_order, best_stats, opts,
                                             opts.max_recomputations, t0, rep_budget,
                                             rep_dag, rep_ord, rep_ev, rep_cnt)) {
            if (rep_ev.peak < best_stats.peak) {
                final_dag = std::move(rep_dag);
                best_order = std::move(rep_ord);
                best_stats = std::move(rep_ev);
                recomps_used = rep_cnt;
            }
        }
    }

    ScheduleResult res = allocate_registers(spec, final_dag, best_order,
                                            opts.target_registers, opts.verify,
                                            opts.check_competition_limits);
    res.baseline_peak_registers = baseline_peak;
    res.num_recomputations = recomps_used;
    res.elapsed_ms = detail::elapsed_ms_since(t0);
    return res;
}

inline ScheduleResult schedule_value_graph(const PuzzleSpec& spec,
                                           const ValueGraph& vg,
                                           const ScheduleOptions& opts_in = {}) {
    auto t0 = detail::Clock::now();
    ScheduleOptions opts = opts_in;
    const int N = static_cast<int>(vg.values.size());
    detail::resolve_mode_defaults(opts, N);

    // Verify all targets exist in vg
    {
        std::unordered_set<uint64_t> vg_vals(vg.values.begin(), vg.values.end());
        for (uint64_t tv : spec.targets) {
            if (!vg_vals.count(tv)) {
                ScheduleResult err;
                err.error = "target value missing from value set";
                err.elapsed_ms = detail::elapsed_ms_since(t0);
                return err;
            }
        }
    }

    std::vector<int> recipe_idx = vg.default_recipe;
    if (!detail::check_recipe_assignment_acyclic(vg, recipe_idx)) {
        ValueGraph vg_copy = vg;
        if (!compute_acyclic_default_recipes(vg_copy)) {
            ScheduleResult err;
            err.error = "target unreachable from starting_values within value set";
            err.elapsed_ms = detail::elapsed_ms_since(t0);
            return err;
        }
        recipe_idx = vg_copy.default_recipe;
    }

    FixedDag base_fd = detail::value_graph_to_fixed_dag(vg, recipe_idx);
    detail::DagView base_dv = detail::build_dag_view(base_fd, opts.prune_dead_nodes);

    // Baseline BFS topological peak
    std::vector<int> bfs_ord;
    {
        std::vector<int> rem(static_cast<size_t>(base_dv.N), 0);
        std::queue<int> q;
        for (int u = 0; u < base_dv.N; ++u) {
            if (!base_dv.active[u]) continue;
            if (base_dv.is_start[u]) q.push(u);
            else {
                rem[u] = base_dv.in_deg[u];
                if (base_dv.any_unit[u] || rem[u] == 0) q.push(u);
            }
        }
        while (!q.empty()) {
            int u = q.front(); q.pop();
            if (!base_dv.is_start[u]) bfs_ord.push_back(u);
            for (int c : base_dv.children[u]) if (--rem[c] == 0) q.push(c);
        }
    }
    int baseline_peak = detail::evaluate_order(base_dv, bfs_ord).peak;

    double stage1_budget = opts.allow_cross_recipes ? (opts.time_budget_ms * 0.45) : (opts.time_budget_ms * 0.85);
    auto [best_order, best_stats] = detail::solve_dag_view(base_dv, opts, t0, stage1_budget, opts.seed);

    if (opts.allow_cross_recipes &&
        !(opts.early_stop_at_target && best_stats.peak <= opts.target_registers)) {
        double recipe_budget = (opts.max_recomputations > 0) ? (opts.time_budget_ms * 0.82) : opts.time_budget_ms;
        detail::optimize_value_graph_recipes(vg, opts, t0, recipe_budget,
                                             recipe_idx, best_order, best_stats);
    }

    FixedDag final_dag = detail::value_graph_to_fixed_dag(vg, recipe_idx);
    int recomps_used = 0;

    if (best_stats.peak > opts.target_registers && opts.max_recomputations > 0) {
        FixedDag rep_dag;
        std::vector<int> rep_ord;
        detail::EvalStats rep_ev;
        int rep_cnt = 0;
        double rep_budget = std::max(opts.time_budget_ms, detail::elapsed_ms_since(t0) + 25.0 * opts.max_recomputations);
        if (detail::try_recomputation_repair(spec, final_dag, &vg, best_order, best_stats, opts,
                                             opts.max_recomputations, t0, rep_budget,
                                             rep_dag, rep_ord, rep_ev, rep_cnt)) {
            if (rep_ev.peak < best_stats.peak) {
                final_dag = std::move(rep_dag);
                best_order = std::move(rep_ord);
                best_stats = std::move(rep_ev);
                recomps_used = rep_cnt;
            }
        }
    }

    ScheduleResult res = allocate_registers(spec, final_dag, best_order,
                                            opts.target_registers, opts.verify,
                                            opts.check_competition_limits);
    res.baseline_peak_registers = baseline_peak;
    res.num_recomputations = recomps_used;
    res.elapsed_ms = detail::elapsed_ms_since(t0);
    return res;
}

inline ScheduleResult schedule_value_set(const PuzzleSpec& spec,
                                         const std::vector<uint64_t>& value_set,
                                         const ScheduleOptions& opts = {}) {
    auto t0 = detail::Clock::now();
    ValueGraph vg = build_value_graph(spec, value_set, true);
    ScheduleResult res = schedule_value_graph(spec, vg, opts);
    res.elapsed_ms = detail::elapsed_ms_since(t0);
    return res;
}

inline ScheduleResult compact_program(const PuzzleSpec& spec,
                                      const std::vector<Instruction>& program,
                                      const ScheduleOptions& opts_in = {}) {
    auto t0 = detail::Clock::now();
    ScheduleOptions opts = opts_in;
    std::string err;

    FixedDag orig_dag = lift_program_to_fixed_dag(spec, program, &err);
    if (!err.empty()) {
        ScheduleResult er;
        er.error = err;
        er.elapsed_ms = detail::elapsed_ms_since(t0);
        return er;
    }

    // Exact baseline peak of original program's instruction order
    std::vector<int> orig_order;
    orig_order.reserve(program.size());
    for (int u = 0; u < orig_dag.num_nodes; ++u) {
        if (!orig_dag.is_start[u]) orig_order.push_back(u);
    }
    int orig_peak = compute_schedule_peak(orig_dag, orig_order);

    // Lift to deduplicated ValueGraph with cross-recipe discovery
    ValueGraph vg = lift_program_to_value_graph(spec, program, opts.allow_cross_recipes, &err);
    if (!err.empty()) {
        ScheduleResult er;
        er.error = err;
        er.elapsed_ms = detail::elapsed_ms_since(t0);
        return er;
    }

    ScheduleResult vg_res = schedule_value_graph(spec, vg, opts);

    // If original program had recomputations (more nodes than unique values), also check scheduling orig_dag
    // so we NEVER lose feasibility when the original program relied on a recomputation!
    bool has_recomps_in_orig = (orig_dag.num_nodes > static_cast<int>(vg.values.size()));
    ScheduleResult best = std::move(vg_res);

    if (has_recomps_in_orig && (!best.feasible || opts.minimize_peak_strictly)) {
        ScheduleOptions orig_opts = opts;
        orig_opts.max_recomputations = 0; // original DAG already has its recomputations
        if (orig_opts.time_budget_ms > 0) orig_opts.time_budget_ms *= 0.5;
        ScheduleResult orig_res = schedule_fixed_dag(spec, orig_dag, orig_opts);

        bool take_orig = false;
        if (orig_res.valid_program && !best.valid_program) take_orig = true;
        else if (orig_res.feasible && !best.feasible) take_orig = true;
        else if (orig_res.feasible == best.feasible && orig_res.valid_program) {
            if (opts.minimize_peak_strictly) {
                if (orig_res.peak_registers < best.peak_registers ||
                    (orig_res.peak_registers == best.peak_registers &&
                     orig_res.num_instructions < best.num_instructions)) {
                    take_orig = true;
                }
            } else {
                if (orig_res.num_instructions < best.num_instructions ||
                    (orig_res.num_instructions == best.num_instructions &&
                     orig_res.peak_registers < best.peak_registers)) {
                    take_orig = true;
                }
            }
        }
        if (take_orig) best = std::move(orig_res);
    }

    best.baseline_peak_registers = orig_peak;
    best.elapsed_ms = detail::elapsed_ms_since(t0);
    return best;
}

// Fast inner-loop feasibility probe for Wave 2 LNS/Triwalk solvers
inline ScheduleResult try_schedule_48(const PuzzleSpec& spec,
                                      const std::vector<uint64_t>& value_set,
                                      int max_recomputations = 0,
                                      uint64_t seed = 1) {
    ScheduleOptions opts;
    opts.mode = Mode::Fast;
    opts.target_registers = spec.num_registers;
    opts.early_stop_at_target = true;
    opts.allow_cross_recipes = true;
    opts.prune_dead_nodes = true;
    opts.max_recomputations = max_recomputations;
    opts.seed = seed;
    opts.verify = true;
    return schedule_value_set(spec, value_set, opts);
}

} // namespace reg_sched
