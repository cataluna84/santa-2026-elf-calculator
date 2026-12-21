#include "cosynth_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>

#include "reg_sched.hpp"

namespace cosynth {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

reg_sched::PuzzleSpec to_sched_spec(const santa2026::Puzzle& p) {
    reg_sched::PuzzleSpec s;
    s.starting_values.reserve(p.starting_values.size());
    for (int64_t v : p.starting_values) s.starting_values.push_back(static_cast<uint64_t>(v));
    s.targets.reserve(p.targets.size());
    for (int64_t v : p.targets) s.targets.push_back(static_cast<uint64_t>(v));
    s.value_limit = static_cast<uint64_t>(p.value_limit);
    s.num_registers = p.registers;
    return s;
}

std::vector<santa2026::Instruction> convert_program(const std::vector<reg_sched::Instruction>& in) {
    std::vector<santa2026::Instruction> out;
    out.reserve(in.size());
    for (const auto& ins : in) {
        out.push_back(santa2026::Instruction{
            reg_sched::op_to_char(ins.op),
            static_cast<int>(ins.i),
            static_cast<int>(ins.j),
            static_cast<int>(ins.d)});
    }
    return out;
}

bool schedule_and_verify_values(
    const santa2026::Puzzle& puzzle,
    const std::vector<uint64_t>& values,
    uint64_t seed,
    bool thorough_fallback,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak) {
    auto spec = to_sched_spec(puzzle);
    reg_sched::ScheduleOptions opts;
    opts.mode = reg_sched::Mode::Fast;
    opts.target_registers = puzzle.registers;
    opts.early_stop_at_target = true;
    opts.allow_cross_recipes = true;
    opts.prune_dead_nodes = true;
    opts.minimize_peak_strictly = false;
    opts.max_recomputations = 0;
    opts.seed = seed;
    opts.verify = true;

    auto res = reg_sched::schedule_value_set(spec, values, opts);
    if ((!res.feasible || res.peak_registers > puzzle.registers) && thorough_fallback) {
        opts.mode = reg_sched::Mode::Thorough;
        opts.time_budget_ms = 220.0;
        opts.early_stop_at_target = true;
        opts.max_recomputations = 0;
        res = reg_sched::schedule_value_set(spec, values, opts);
        if (!res.feasible || res.peak_registers > puzzle.registers) {
            opts.max_recomputations = 2;
            opts.time_budget_ms = 180.0;
            res = reg_sched::schedule_value_set(spec, values, opts);
        }
    }
    if (!res.feasible || res.program.empty()) return false;
    auto cand = convert_program(res.program);
    auto vr = santa2026::verify_program(puzzle, cand);
    if (!vr.valid || vr.peak_live_regs > puzzle.registers) return false;
    out_prog = std::move(cand);
    out_peak = vr.peak_live_regs;
    return true;
}

// ---------------- Exact Host BankContext & <=3 / <=4 Witness Reconstructor ----------------

struct BankContext {
    std::vector<uint64_t> bank;
    std::vector<D1Entry> d1;
    std::vector<D2Entry> d2;
    uint64_t limit = 0;
    std::unordered_map<uint64_t, uint32_t> le2_map;  // val -> pack_le2_meta(tier, idx)

    void build(const CosynthOracle& oracle) {
        bank = oracle.bank();
        d1 = oracle.d1();
        d2 = oracle.d2();
        limit = oracle.value_limit();
        le2_map.clear();
        le2_map.reserve((bank.size() + d1.size() + d2.size()) * 2 + 16);
        for (uint32_t i = 0; i < static_cast<uint32_t>(bank.size()); ++i) {
            le2_map.emplace(bank[i], pack_le2_meta(0U, i));
        }
        for (uint32_t i = 0; i < static_cast<uint32_t>(d1.size()); ++i) {
            le2_map.emplace(d1[i].val, pack_le2_meta(1U, i));
        }
        for (uint32_t i = 0; i < static_cast<uint32_t>(d2.size()); ++i) {
            le2_map.emplace(d2[i].val, pack_le2_meta(2U, i));
        }
    }

    // Reconstruct x in B U D1 U D2 U D3 into exact supporting values (excluding bank values).
    bool reconstruct_le3(uint64_t x, std::vector<uint64_t>& out_vals) const {
        if (x == 0ULL || x > limit) return false;
        auto it = le2_map.find(x);
        if (it != le2_map.end()) {
            uint8_t tier = unpack_le2_cost(it->second);
            uint32_t idx = unpack_le2_idx(it->second);
            if (tier == 0U) return true;
            if (tier == 1U) {
                out_vals.push_back(x);
                return true;
            }
            if (tier == 2U && idx < d2.size()) {
                out_vals.push_back(d1[d2[idx].u_idx].val);
                out_vals.push_back(x);
                return true;
            }
            return false;
        }

        // Exact D3 inversion over B (<= 48 bank values -> <= 2 us, 0% false positives!)
        uint64_t best_w = 0ULL;
        uint8_t best_w_tier = 99U;
        uint32_t best_w_idx = 0U;

        auto consider_w = [&](uint64_t w) {
            if (w == 0ULL || w == x || w > limit) return;
            auto wit = le2_map.find(w);
            if (wit == le2_map.end()) return;
            uint8_t wt = unpack_le2_cost(wit->second);
            if (wt < best_w_tier) {
                best_w_tier = wt;
                best_w_idx = unpack_le2_idx(wit->second);
                best_w = w;
            }
        };

        // Self ops: x = w + w, x = w * w
        if ((x & 1ULL) == 0ULL) consider_w(x >> 1);
        uint64_t sq = isqrt64(x);
        if (sq >= 2ULL && sq * sq == x) consider_w(sq);

        for (uint64_t b : bank) {
            if (best_w_tier <= 1U) break;
            if (x > b) consider_w(x - b);
            uint64_t s = 0ULL;
            if (add_le_limit(x, b, limit, s)) consider_w(s);
            if (b > x) consider_w(b - x);
            if (b >= 2ULL && (x % b) == 0ULL) consider_w(x / b);
            uint64_t p = 0ULL;
            if (b >= 2ULL && mul_le_limit(x, b, limit, p)) consider_w(p);
            if (x >= 2ULL && b > x && (b % x) == 0ULL) consider_w(b / x);
        }

        if (best_w == 0ULL) return false;
        if (best_w_tier == 1U) {
            out_vals.push_back(best_w);
        } else if (best_w_tier == 2U && best_w_idx < d2.size()) {
            out_vals.push_back(d1[d2[best_w_idx].u_idx].val);
            out_vals.push_back(best_w);
        }
        out_vals.push_back(x);
        return true;
    }

    // Reconstruct a collided hub h in <= 4 ops (tries le3 first, then D2 op D1, then q*b +- r).
    bool reconstruct_hub_le4(uint64_t h, std::vector<uint64_t>& out_vals) const {
        if (reconstruct_le3(h, out_vals)) return true;
        if (h == 0ULL || h > limit) return false;

        // 4-op D2 op D1 (w in le2, u in D1)
        size_t u_lim = std::min<size_t>(d1.size(), 1024U);
        for (size_t i = 0; i < u_lim; ++i) {
            uint64_t u = d1[i].val;
            uint64_t w = 0ULL;
            bool ok = false;
            if (h > u && le2_map.count(h - u)) { w = h - u; ok = true; }
            else if (add_le_limit(h, u, limit, w) && le2_map.count(w)) { ok = true; }
            else if (u > h && le2_map.count(u - h)) { w = u - h; ok = true; }
            else if (u >= 2ULL && (h % u) == 0ULL && le2_map.count(h / u)) { w = h / u; ok = true; }
            if (ok) {
                size_t prev = out_vals.size();
                out_vals.push_back(u);
                if (reconstruct_le3(w, out_vals)) {
                    out_vals.push_back(h);
                    return true;
                }
                out_vals.resize(prev);
            }
        }

        // 4-5 op fallback: h = q * b +- r with b in B, q in le2, r in le2
        for (uint64_t b : bank) {
            if (b < 2ULL || b >= h) continue;
            uint64_t q = h / b;
            uint64_t r = h - q * b;
            if (r > 0ULL && le2_map.count(q) && le2_map.count(r)) {
                size_t prev = out_vals.size();
                if (reconstruct_le3(q, out_vals) && reconstruct_le3(r, out_vals)) {
                    out_vals.push_back(q * b);
                    out_vals.push_back(h);
                    return true;
                }
                out_vals.resize(prev);
            }
            uint64_t r2 = b - r;
            uint64_t q1 = q + 1ULL;
            uint64_t prod = 0ULL;
            if (r > 0ULL && mul_le_limit(q1, b, limit, prod) && le2_map.count(q1) && le2_map.count(r2)) {
                size_t prev = out_vals.size();
                if (reconstruct_le3(q1, out_vals) && reconstruct_le3(r2, out_vals)) {
                    out_vals.push_back(prod);
                    out_vals.push_back(h);
                    return true;
                }
                out_vals.resize(prev);
            }
        }
        return false;
    }

    uint64_t edge_m_val(const HubEdge& e) const {
        if (e.m_tier == 0U && e.m_idx < bank.size()) return bank[e.m_idx];
        if (e.m_tier == 1U && e.m_idx < d1.size()) return d1[e.m_idx].val;
        if (e.m_tier == 2U && e.m_idx < d2.size()) return d2[e.m_idx].val;
        return 0ULL;
    }
};

struct VerifiedCandidate {
    std::vector<int> covered_targets;
    std::vector<uint64_t> needed_values;  // all non-bank values to add (including targets)
    int tpl_kind = -1;                    // 0..7 for single, -2 for hub cluster, -3 for target-as-hub
    bool used_exact_div = false;
    bool used_shifted_hub = false;
};

static int count_new_values(
    const std::vector<uint64_t>& vals,
    const std::unordered_set<uint64_t>& existing) {
    std::unordered_set<uint64_t> uniq;
    uniq.reserve(vals.size() * 2 + 4);
    int cnt = 0;
    for (uint64_t v : vals) {
        if (existing.count(v) == 0U && uniq.insert(v).second) ++cnt;
    }
    return cnt;
}

static bool verify_single_hit(
    const BankContext& ctx,
    const SingleHit& h,
    uint64_t target_val,
    VerifiedCandidate& out) {
    out.covered_targets.clear();
    out.needed_values.clear();
    out.tpl_kind = static_cast<int>(h.tpl);
    out.used_exact_div = (h.div_b_idx != 255U);
    out.used_shifted_hub = false;

    uint64_t Q_target = target_val;
    if (h.div_b_idx != 255U) {
        if (h.div_b_idx >= ctx.bank.size()) return false;
        uint64_t b = ctx.bank[h.div_b_idx];
        if (b < 2ULL || !mul_le_limit(target_val, b, ctx.limit, Q_target)) return false;
    }

    if (h.tpl == TPL_T7B_FACTOR_BILIN) {
        // Q_target = (w1 op w2) * u1 +- u2
        uint64_t w1 = h.q_val, w2 = h.aux_val, u1 = h.m_val, u2 = h.r_val;
        uint64_t inner = 0ULL;
        if (h.aux_sign == 0U) {
            if (!add_le_limit(w1, w2, ctx.limit, inner)) return false;
        } else if (h.aux_sign == 1U) {
            if (!sub_pos(w1, w2, inner)) return false;
        } else {
            if (!sub_pos(w2, w1, inner)) return false;
        }
        uint64_t prod = 0ULL;
        if (!mul_le_limit(inner, u1, ctx.limit, prod)) return false;
        uint64_t final_v = 0ULL;
        if (h.sign == 0U) {
            if (!add_le_limit(prod, u2, ctx.limit, final_v)) return false;
        } else {
            if (!sub_pos(prod, u2, final_v)) return false;
        }
        if (final_v != Q_target) return false;
        if (!ctx.reconstruct_le3(w1, out.needed_values)) return false;
        if (!ctx.reconstruct_le3(w2, out.needed_values)) return false;
        if (!ctx.reconstruct_le3(u1, out.needed_values)) return false;
        if (!ctx.reconstruct_le3(u2, out.needed_values)) return false;
        out.needed_values.push_back(inner);
        out.needed_values.push_back(prod);
        out.needed_values.push_back(Q_target);
        if (h.div_b_idx != 255U) out.needed_values.push_back(target_val);
        out.covered_targets.push_back(static_cast<int>(h.target_idx));
        return true;
    }

    // Standard multiplicative-bilinear: Q_target = q * m (+- r)
    uint64_t prod = 0ULL;
    if (!mul_le_limit(h.q_val, h.m_val, ctx.limit, prod)) return false;
    if (h.r_val == 0ULL) {
        if (prod != Q_target) return false;
        if (!ctx.reconstruct_le3(h.q_val, out.needed_values)) return false;
        if (!ctx.reconstruct_le3(h.m_val, out.needed_values)) return false;
        out.needed_values.push_back(Q_target);
        if (h.div_b_idx != 255U) out.needed_values.push_back(target_val);
        out.covered_targets.push_back(static_cast<int>(h.target_idx));
        return true;
    }
    uint64_t final_v = 0ULL;
    if (h.sign == 0U) {
        if (!add_le_limit(prod, h.r_val, ctx.limit, final_v)) return false;
    } else {
        if (!sub_pos(prod, h.r_val, final_v)) return false;
    }
    if (final_v != Q_target) return false;

    if (!ctx.reconstruct_le3(h.q_val, out.needed_values)) return false;
    if (!ctx.reconstruct_le3(h.m_val, out.needed_values)) return false;
    if (!ctx.reconstruct_le3(h.r_val, out.needed_values)) return false;
    out.needed_values.push_back(prod);
    out.needed_values.push_back(Q_target);
    if (h.div_b_idx != 255U) out.needed_values.push_back(target_val);
    out.covered_targets.push_back(static_cast<int>(h.target_idx));
    return true;
}

static bool verify_hub_group(
    const BankContext& ctx,
    const HubCollisionGroup& grp,
    const std::vector<uint64_t>& targets,
    VerifiedCandidate& out) {
    out.covered_targets.clear();
    out.needed_values.clear();
    out.tpl_kind = -2;
    out.used_exact_div = false;
    out.used_shifted_hub = (grp.shift_d > 0ULL);

    // 1. Reconstruct base hub h_val (<= 4 ops)
    std::vector<uint64_t> hub_vals;
    if (!ctx.reconstruct_hub_le4(grp.h_val, hub_vals)) return false;
    if (grp.shift_d > 0ULL) {
        if (!ctx.reconstruct_le3(grp.shift_d, hub_vals)) return false;
        uint64_t h2 = 0ULL;
        if (!add_le_limit(grp.h_val, grp.shift_d, ctx.limit, h2)) return false;
        hub_vals.push_back(h2);
    }

    // 2. Verify each target edge independently; keep all edges that verify exactly!
    std::vector<uint64_t> edge_vals;
    std::unordered_set<uint32_t> seen_t;
    for (int ei = 0; ei < static_cast<int>(grp.num_edges); ++ei) {
        const HubEdge& e = grp.edges[ei];
        if (e.target_idx >= targets.size() || seen_t.count(e.target_idx)) continue;
        uint64_t T = targets[e.target_idx];
        uint64_t Q_target = T;
        if (e.div_b_idx != 63U) {
            if (e.div_b_idx >= ctx.bank.size()) continue;
            uint64_t b = ctx.bank[e.div_b_idx];
            if (b < 2ULL || !mul_le_limit(T, b, ctx.limit, Q_target)) continue;
        }
        uint64_t m = ctx.edge_m_val(e);
        if (m < 2ULL) continue;
        uint64_t prod = 0ULL;
        if (!mul_le_limit(e.h_val, m, ctx.limit, prod)) continue;
        uint64_t r = 0ULL;
        if (e.sign == 0U) {
            if (Q_target <= prod) continue;
            r = Q_target - prod;
        } else {
            if (prod <= Q_target) continue;
            r = prod - Q_target;
        }

        std::vector<uint64_t> tmp;
        if (!ctx.reconstruct_le3(m, tmp)) continue;
        if (!ctx.reconstruct_le3(r, tmp)) continue;
        tmp.push_back(prod);
        tmp.push_back(Q_target);
        if (e.div_b_idx != 63U) {
            tmp.push_back(T);
            out.used_exact_div = true;
        }
        seen_t.insert(e.target_idx);
        out.covered_targets.push_back(static_cast<int>(e.target_idx));
        edge_vals.insert(edge_vals.end(), tmp.begin(), tmp.end());
    }

    if (out.covered_targets.size() < 2U) return false;
    out.needed_values = std::move(hub_vals);
    out.needed_values.insert(out.needed_values.end(), edge_vals.begin(), edge_vals.end());
    return true;
}

// ---------------- Bank DAG Representation for Phase 1 Evolutionary Co-Design ----------------

struct BankNode {
    uint64_t val = 0;
    uint8_t op = OP_ADD;
    int a = -1;
    int b = -1;
    bool is_start = false;
};

struct BankDag {
    std::vector<BankNode> nodes;
    double fitness = 1e18;

    std::vector<uint64_t> values() const {
        std::vector<uint64_t> v;
        v.reserve(nodes.size());
        for (const auto& n : nodes) v.push_back(n.val);
        return v;
    }

    bool valid_vals(uint64_t limit) const {
        std::unordered_set<uint64_t> s;
        for (const auto& n : nodes) {
            if (n.val == 0ULL || n.val > limit) return false;
            if (!s.insert(n.val).second) return false;
        }
        return true;
    }
};

static bool try_eval_op(uint64_t a, uint64_t b, uint8_t op, uint64_t limit, uint64_t& out) {
    switch (op) {
        case OP_ADD: return add_le_limit(a, b, limit, out);
        case OP_SUB: return sub_pos(a, b, out);
        case OP_MUL: return mul_le_limit(a, b, limit, out);
        case OP_DIV: return exact_div_pos(a, b, out);
        default: return false;
    }
}

static BankDag build_seed_bank(
    const santa2026::Puzzle& puzzle,
    int max_k,
    int strategy,
    std::mt19937_64& rng) {
    uint64_t limit = static_cast<uint64_t>(puzzle.value_limit);
    BankDag bd;
    std::unordered_set<uint64_t> seen;
    for (int64_t sv : puzzle.starting_values) {
        uint64_t v = static_cast<uint64_t>(sv);
        if (seen.insert(v).second) {
            bd.nodes.push_back(BankNode{v, OP_ADD, -1, -1, true});
        }
    }
    // Always add 1 via s0/s0 if not present
    if (!seen.count(1ULL) && !bd.nodes.empty() && static_cast<int>(bd.nodes.size()) < max_k) {
        bd.nodes.push_back(BankNode{1ULL, OP_DIV, 0, 0, false});
        seen.insert(1ULL);
    }

    int max_tbits = 1;
    for (int64_t t : puzzle.targets) {
        max_tbits = std::max(max_tbits, bit_length64(static_cast<uint64_t>(t)));
    }
    int sweet_max_b = std::max(16, (max_tbits + 1) / 2 + 2);  // ~32b for 60b targets!

    // Target bit histogram we want our bank to blanket
    std::vector<int> desired_bits;
    if (strategy == 0) {
        // Dense geometric ladder spanning 2..sweet_max_b with heavy 14..30b focus
        for (int b = 2; b <= sweet_max_b; ++b) desired_bits.push_back(b);
    } else if (strategy == 1) {
        // Small-prime / smooth base + rapid squaring ladder
        for (int b = 2; b <= 10; ++b) desired_bits.push_back(b);
        for (int b = 12; b <= sweet_max_b + 4; b += 2) desired_bits.push_back(b);
    } else if (strategy == 2) {
        // Extra dense around [sweet_max_b - 10 .. sweet_max_b] for 30b x 30b multiplication
        for (int b = 2; b <= 14; b += 2) desired_bits.push_back(b);
        for (int b = std::max(10, sweet_max_b - 12); b <= sweet_max_b + 2; ++b) {
            desired_bits.push_back(b);
            desired_bits.push_back(b);
        }
    } else {
        // Randomized bit targets
        for (int k = 0; k < max_k; ++k) {
            desired_bits.push_back(2 + static_cast<int>(rng() % static_cast<uint64_t>(sweet_max_b + 2)));
        }
    }

    int step_idx = 0;
    while (static_cast<int>(bd.nodes.size()) < max_k) {
        int want_b = desired_bits[static_cast<size_t>(step_idx) % desired_bits.size()];
        ++step_idx;

        uint64_t best_v = 0ULL;
        uint8_t best_op = OP_ADD;
        int best_a = 0, best_b = 0;
        double best_score = 1e18;

        int n = static_cast<int>(bd.nodes.size());
        // Sample candidate pairs (all pairs when n <= 24, random 160 pairs when larger)
        int trials = (n <= 20) ? (n * (n + 1) / 2) : 180;
        for (int tr = 0; tr < trials; ++tr) {
            int i = static_cast<int>(rng() % static_cast<uint64_t>(n));
            int j = static_cast<int>(rng() % static_cast<uint64_t>(n));
            uint64_t a = bd.nodes[i].val;
            uint64_t b = bd.nodes[j].val;
            uint8_t ops[4] = {OP_ADD, OP_SUB, OP_MUL, OP_DIV};
            for (uint8_t op : ops) {
                uint64_t nv = 0ULL;
                if (!try_eval_op(a, b, op, limit, nv)) continue;
                if (seen.count(nv)) continue;
                int nb = bit_length64(nv);
                double sc = std::abs(nb - want_b) * 1.5;
                if (op == OP_MUL) sc -= 0.35;
                if ((nv & 1ULL) == 1ULL && nb >= 8) sc -= 0.20;  // odd numbers give richer coprime residues!
                sc += static_cast<double>(rng() % 1000ULL) * 0.0005;
                if (sc < best_score) {
                    best_score = sc;
                    best_v = nv;
                    best_op = op;
                    best_a = i;
                    best_b = j;
                }
            }
        }
        if (best_v == 0ULL) break;
        bd.nodes.push_back(BankNode{best_v, best_op, best_a, best_b, false});
        seen.insert(best_v);
    }
    return bd;
}

static bool mutate_bank_dag(
    const BankDag& parent,
    uint64_t limit,
    std::mt19937_64& rng,
    BankDag& child) {
    child = parent;
    int n = static_cast<int>(child.nodes.size());
    int n_starts = 0;
    while (n_starts < n && child.nodes[n_starts].is_start) ++n_starts;
    if (n <= n_starts + 2) return false;

    // Pick a leaf node (not referenced by any later node) to mutate cleanly without breaking DAG!
    std::vector<int> used(static_cast<size_t>(n), 0);
    for (int i = n_starts; i < n; ++i) {
        if (child.nodes[i].a >= 0) used[child.nodes[i].a]++;
        if (child.nodes[i].b >= 0) used[child.nodes[i].b]++;
    }
    std::vector<int> leaves;
    for (int i = n_starts; i < n; ++i) {
        if (used[i] == 0 && child.nodes[i].val != 1ULL) leaves.push_back(i);
    }
    if (leaves.empty()) leaves.push_back(n - 1);

    int mut_count = 1 + static_cast<int>(rng() % 2ULL);
    std::unordered_set<uint64_t> seen;
    for (const auto& nd : child.nodes) seen.insert(nd.val);

    for (int mc = 0; mc < mut_count; ++mc) {
        int idx = leaves[rng() % leaves.size()];
        seen.erase(child.nodes[idx].val);
        bool ok = false;
        for (int tries = 0; tries < 40; ++tries) {
            int a = static_cast<int>(rng() % static_cast<uint64_t>(idx));
            int b = static_cast<int>(rng() % static_cast<uint64_t>(idx));
            uint8_t op = static_cast<uint8_t>(rng() % 4ULL);
            uint64_t nv = 0ULL;
            if (!try_eval_op(child.nodes[a].val, child.nodes[b].val, op, limit, nv)) continue;
            if (seen.count(nv)) continue;
            child.nodes[idx].val = nv;
            child.nodes[idx].op = op;
            child.nodes[idx].a = a;
            child.nodes[idx].b = b;
            seen.insert(nv);
            ok = true;
            break;
        }
        if (!ok) {
            seen.insert(child.nodes[idx].val);
        }
    }
    return child.valid_vals(limit);
}

// ---------------- Warm Program SSA DAG Lifting ----------------

struct SsaDag {
    std::vector<uint64_t> vals;
    std::vector<int> pa;
    std::vector<int> pb;
    std::vector<char> op;
    std::vector<bool> is_start;
    std::vector<uint64_t> reach_mask;  // bit i = target i depends on this node
    std::vector<int> target_node;      // target idx -> node idx
    std::vector<int> excl_cost;        // per-target exclusive non-start node count
};

static bool lift_program_to_ssa(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    SsaDag& dag) {
    dag = SsaDag{};
    int n_starts = static_cast<int>(puzzle.starting_values.size());
    std::vector<int> reg_node(static_cast<size_t>(puzzle.registers), -1);
    for (int i = 0; i < n_starts; ++i) {
        dag.vals.push_back(static_cast<uint64_t>(puzzle.starting_values[i]));
        dag.pa.push_back(-1);
        dag.pb.push_back(-1);
        dag.op.push_back('S');
        dag.is_start.push_back(true);
        reg_node[i] = i;
    }
    uint64_t limit = static_cast<uint64_t>(puzzle.value_limit);
    for (const auto& ins : prog) {
        if (ins.i < 0 || ins.i >= puzzle.registers || ins.j < 0 || ins.j >= puzzle.registers ||
            ins.d < 0 || ins.d >= puzzle.registers) return false;
        int u = reg_node[ins.i];
        int v = reg_node[ins.j];
        if (u < 0 || v < 0) return false;
        uint64_t a = dag.vals[u], b = dag.vals[v], nv = 0ULL;
        uint8_t oc = OP_ADD;
        if (ins.op == '+') oc = OP_ADD;
        else if (ins.op == '-') oc = OP_SUB;
        else if (ins.op == '*') oc = OP_MUL;
        else if (ins.op == '/') oc = OP_DIV;
        else return false;
        if (!try_eval_op(a, b, oc, limit, nv)) return false;
        int nid = static_cast<int>(dag.vals.size());
        dag.vals.push_back(nv);
        dag.pa.push_back(u);
        dag.pb.push_back(v);
        dag.op.push_back(ins.op);
        dag.is_start.push_back(false);
        reg_node[ins.d] = nid;
    }

    int N = static_cast<int>(dag.vals.size());
    dag.reach_mask.assign(static_cast<size_t>(N), 0ULL);
    int nT = static_cast<int>(puzzle.targets.size());
    dag.target_node.assign(static_cast<size_t>(nT), -1);

    std::unordered_map<uint64_t, int> first_occ;
    first_occ.reserve(static_cast<size_t>(N) * 2 + 16);
    for (int i = 0; i < N; ++i) first_occ.emplace(dag.vals[i], i);

    for (int ti = 0; ti < nT; ++ti) {
        auto it = first_occ.find(static_cast<uint64_t>(puzzle.targets[ti]));
        if (it == first_occ.end()) return false;
        dag.target_node[ti] = it->second;
        if (ti < 64) dag.reach_mask[it->second] |= (1ULL << ti);
    }
    for (int i = N - 1; i >= n_starts; --i) {
        if (dag.reach_mask[i] != 0ULL) {
            if (dag.pa[i] >= 0) dag.reach_mask[dag.pa[i]] |= dag.reach_mask[i];
            if (dag.pb[i] >= 0) dag.reach_mask[dag.pb[i]] |= dag.reach_mask[i];
        }
    }

    dag.excl_cost.assign(static_cast<size_t>(nT), 0);
    for (int i = n_starts; i < N; ++i) {
        uint64_t m = dag.reach_mask[i];
        if (m != 0ULL && (m & (m - 1ULL)) == 0ULL) {
            int ti = __builtin_ctzll(m);
            if (ti < nT) dag.excl_cost[ti]++;
        }
    }
    return true;
}

// Extract a topologically closed warm-core bank of size <= max_k from an SSA DAG.
static BankDag extract_warm_core_bank(const SsaDag& dag, int max_k) {
    int N = static_cast<int>(dag.vals.size());
    std::vector<int> order;
    order.reserve(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        if (!dag.is_start[i]) order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        int ca = __builtin_popcountll(dag.reach_mask[a]);
        int cb = __builtin_popcountll(dag.reach_mask[b]);
        if (ca != cb) return ca > cb;
        return a < b;
    });

    std::vector<bool> keep(static_cast<size_t>(N), false);
    int kept = 0;
    for (int i = 0; i < N; ++i) {
        if (dag.is_start[i]) { keep[i] = true; ++kept; }
    }

    // Add highest-reach nodes along with their ancestor closure while <= max_k
    for (int u : order) {
        if (keep[u]) continue;
        std::vector<int> stack{u};
        std::vector<int> add_list;
        std::unordered_set<int> vis;
        while (!stack.empty()) {
            int cur = stack.back();
            stack.pop_back();
            if (cur < 0 || keep[cur] || !vis.insert(cur).second) continue;
            add_list.push_back(cur);
            if (dag.pa[cur] >= 0) stack.push_back(dag.pa[cur]);
            if (dag.pb[cur] >= 0) stack.push_back(dag.pb[cur]);
        }
        if (kept + static_cast<int>(add_list.size()) <= max_k) {
            for (int x : add_list) keep[x] = true;
            kept += static_cast<int>(add_list.size());
        }
        if (kept >= max_k) break;
    }

    BankDag bd;
    std::unordered_map<int, int> old_to_new;
    std::unordered_set<uint64_t> seen_vals;
    for (int i = 0; i < N; ++i) {
        if (!keep[i]) continue;
        if (!seen_vals.insert(dag.vals[i]).second) {
            // Map duplicate value to existing index
            for (int j = 0; j < static_cast<int>(bd.nodes.size()); ++j) {
                if (bd.nodes[j].val == dag.vals[i]) { old_to_new[i] = j; break; }
            }
            continue;
        }
        BankNode bn;
        bn.val = dag.vals[i];
        bn.is_start = dag.is_start[i];
        if (!bn.is_start) {
            if (dag.op[i] == '+') bn.op = OP_ADD;
            else if (dag.op[i] == '-') bn.op = OP_SUB;
            else if (dag.op[i] == '*') bn.op = OP_MUL;
            else bn.op = OP_DIV;
            bn.a = old_to_new[dag.pa[i]];
            bn.b = old_to_new[dag.pb[i]];
        }
        old_to_new[i] = static_cast<int>(bd.nodes.size());
        bd.nodes.push_back(bn);
    }
    return bd;
}

// Guaranteed valid radix fallback for any single residual target T not hit by GPU templates.
static void synthesize_fallback_target(
    const BankContext& ctx,
    uint64_t T,
    std::vector<uint64_t>& out_vals) {
    if (ctx.reconstruct_le3(T, out_vals)) return;
    // Choose largest bank value b < T with b >= 2 to peel T = q * b + r recursively
    uint64_t best_b = 0ULL;
    for (uint64_t b : ctx.bank) {
        if (b >= 2ULL && b < T && b > best_b) best_b = b;
    }
    if (best_b < 2ULL) {
        // Fallback binary doubling from 1
        uint64_t cur = 1ULL;
        if (!ctx.le2_map.count(1ULL)) out_vals.push_back(1ULL);
        int hb = bit_length64(T) - 1;
        for (int bit = hb - 1; bit >= 0; --bit) {
            cur = cur + cur;
            out_vals.push_back(cur);
            if ((T >> bit) & 1ULL) {
                cur = cur + 1ULL;
                out_vals.push_back(cur);
            }
        }
        return;
    }
    uint64_t q = T / best_b;
    uint64_t r = T - q * best_b;
    synthesize_fallback_target(ctx, q, out_vals);
    if (r > 0ULL) synthesize_fallback_target(ctx, r, out_vals);
    uint64_t prod = q * best_b;
    out_vals.push_back(prod);
    if (r > 0ULL) out_vals.push_back(T);
}

// ---------------- Phase 2: Cold Synthesis on One Co-Designed Bank ----------------

static bool run_cold_on_bank(
    CosynthOracle& oracle,
    const santa2026::Puzzle& puzzle,
    const BankDag& bank_dag,
    const SolverConfig& cfg,
    uint64_t seed,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak,
    PuzzleAttribution& attr) {
    auto bvals = bank_dag.values();
    if (!oracle.set_bank(bvals, static_cast<uint64_t>(puzzle.value_limit), /*build_d3=*/true)) {
        return false;
    }
    if (attr.d3_bloom_fpr == 0.0) {
        attr.d3_bloom_fpr = oracle.measure_d3_bloom_fpr(65536U, seed ^ 0x55AA55AAULL);
    }

    BankContext ctx;
    ctx.build(oracle);

    std::vector<uint64_t> targets;
    targets.reserve(puzzle.targets.size());
    for (int64_t t : puzzle.targets) targets.push_back(static_cast<uint64_t>(t));
    int nT = static_cast<int>(targets.size());

    // 1. GPU High-Density Single-Target Templates + Exact-Div Dual
    auto raw_singles = oracle.probe_single_templates(
        targets, cfg.include_exact_div, cfg.include_t7b_factor, cfg.include_t8_d3xd3, 12);

    // 2. GPU Multi-Target Backward Hub Collision (cub::DeviceRadixSort)
    auto raw_hubs = oracle.find_backward_hub_collisions(
        targets, cfg.include_exact_div, cfg.include_shifted_hubs, 6, 2048U);

    // Verify all candidates on host
    std::vector<VerifiedCandidate> pool;
    pool.reserve(raw_singles.size() + raw_hubs.size() + 64);

    // Also check direct <=3-op hits for each target right away
    for (int ti = 0; ti < nT; ++ti) {
        VerifiedCandidate vc;
        if (ctx.reconstruct_le3(targets[ti], vc.needed_values)) {
            vc.covered_targets.push_back(ti);
            vc.tpl_kind = 0;
            pool.push_back(std::move(vc));
        }
    }

    // Keep top verified single hits per target
    std::vector<int> per_t_verified(static_cast<size_t>(nT), 0);
    std::sort(raw_singles.begin(), raw_singles.end(), [](const SingleHit& a, const SingleHit& b) {
        if (a.est_cost != b.est_cost) return a.est_cost < b.est_cost;
        return a.tpl < b.tpl;
    });
    for (const auto& sh : raw_singles) {
        if (sh.target_idx >= static_cast<uint16_t>(nT)) continue;
        if (per_t_verified[sh.target_idx] >= 12) continue;
        VerifiedCandidate vc;
        if (verify_single_hit(ctx, sh, targets[sh.target_idx], vc)) {
            per_t_verified[sh.target_idx]++;
            pool.push_back(std::move(vc));
        }
    }

    // Prioritize hub groups with h_tier <= 3 and higher num_targets
    std::sort(raw_hubs.begin(), raw_hubs.end(), [](const HubCollisionGroup& a, const HubCollisionGroup& b) {
        if (a.h_tier != b.h_tier) return a.h_tier < b.h_tier;
        if (a.num_targets != b.num_targets) return a.num_targets > b.num_targets;
        return a.shift_d < b.shift_d;
    });
    int hubs_verified = 0;
    for (const auto& grp : raw_hubs) {
        if (hubs_verified >= 400) break;
        VerifiedCandidate vc;
        if (verify_hub_group(ctx, grp, targets, vc)) {
            ++hubs_verified;
            pool.push_back(std::move(vc));
        }
    }

    // Greedy localized cluster peeling (minimizing exact marginal new ops per target covered!)
    std::unordered_set<uint64_t> active_vals(bvals.begin(), bvals.end());
    std::vector<bool> covered(static_cast<size_t>(nT), false);
    int rem = nT;

    while (rem > 0) {
        // Dynamic Target-as-Hub checks: can an already-emitted target emit an uncovered target cheaply?
        int best_idx = -1;
        double best_ratio = 1e18;
        VerifiedCandidate best_dyn;
        bool use_dyn = false;

        for (int ti = 0; ti < nT; ++ti) {
            if (!covered[ti]) continue;
            uint64_t Ti = targets[ti];
            for (int tj = 0; tj < nT; ++tj) {
                if (covered[tj]) continue;
                uint64_t Tj = targets[tj];
                uint64_t diff = (Tj > Ti) ? (Tj - Ti) : (Ti - Tj);
                std::vector<uint64_t> tmp;
                bool ok = false;
                if (diff > 0ULL && ctx.reconstruct_le3(diff, tmp)) {
                    ok = true;
                } else if (Ti >= 2ULL && (Tj % Ti) == 0ULL && ctx.reconstruct_le3(Tj / Ti, tmp)) {
                    ok = true;
                } else if (Tj >= 2ULL && (Ti % Tj) == 0ULL && ctx.reconstruct_le3(Ti / Tj, tmp)) {
                    ok = true;
                }
                if (ok) {
                    tmp.push_back(Tj);
                    int nc = count_new_values(tmp, active_vals);
                    if (static_cast<double>(nc) < best_ratio) {
                        best_ratio = static_cast<double>(nc);
                        best_dyn = VerifiedCandidate{{tj}, std::move(tmp), -3, false, false};
                        use_dyn = true;
                    }
                }
            }
        }

        for (int pi = 0; pi < static_cast<int>(pool.size()); ++pi) {
            const auto& vc = pool[pi];
            int new_cov = 0;
            for (int t : vc.covered_targets) {
                if (!covered[t]) ++new_cov;
            }
            if (new_cov == 0) continue;
            int nc = count_new_values(vc.needed_values, active_vals);
            // Slight bonus for multi-target clusters to break ties in favor of shared hubs
            double ratio = static_cast<double>(nc) / static_cast<double>(new_cov) - (new_cov >= 2 ? 0.02 : 0.0);
            if (ratio < best_ratio) {
                best_ratio = ratio;
                best_idx = pi;
                use_dyn = false;
            }
        }

        if (use_dyn) {
            for (uint64_t v : best_dyn.needed_values) active_vals.insert(v);
            for (int t : best_dyn.covered_targets) {
                if (!covered[t]) { covered[t] = true; --rem; }
            }
            attr.target_as_hub_hits++;
            attr.cluster_k_hits[1]++;
        } else if (best_idx >= 0) {
            const auto& vc = pool[best_idx];
            int newly = 0;
            for (uint64_t v : vc.needed_values) active_vals.insert(v);
            for (int t : vc.covered_targets) {
                if (!covered[t]) { covered[t] = true; --rem; ++newly; }
            }
            if (vc.tpl_kind >= 0 && vc.tpl_kind < 8) attr.tpl_hits[vc.tpl_kind]++;
            if (vc.used_exact_div) attr.exact_div_hits++;
            if (vc.used_shifted_hub) attr.shifted_hub_hits++;
            int kbin = std::min(4, std::max(1, newly));
            attr.cluster_k_hits[kbin]++;
        } else {
            // Guaranteed fallback for first uncovered target
            for (int ti = 0; ti < nT; ++ti) {
                if (covered[ti]) continue;
                std::vector<uint64_t> fb;
                synthesize_fallback_target(ctx, targets[ti], fb);
                for (uint64_t v : fb) active_vals.insert(v);
                covered[ti] = true;
                --rem;
                attr.cluster_k_hits[1]++;
                break;
            }
        }
    }

    std::vector<uint64_t> vlist(active_vals.begin(), active_vals.end());
    return schedule_and_verify_values(puzzle, vlist, seed, /*thorough_fallback=*/true, out_prog, out_peak);
}

// ---------------- Phase 3: Register-Windowed D3 Multi-Target Warm LNS ----------------

static void run_phase3_warm_lns(
    CosynthOracle& oracle,
    const santa2026::Puzzle& puzzle,
    const SolverConfig& cfg,
    double budget_ms,
    std::mt19937_64& rng,
    std::vector<santa2026::Instruction>& cur_prog,
    int& cur_peak,
    PuzzleAttribution& attr) {
    auto t0 = Clock::now();
    std::vector<uint64_t> targets;
    targets.reserve(puzzle.targets.size());
    for (int64_t t : puzzle.targets) targets.push_back(static_cast<uint64_t>(t));
    int nT = static_cast<int>(targets.size());
    int win_sz = std::min(cfg.lns_window_size, kMaxBank);

    int round = 0;
    while (elapsed_ms(t0) < budget_ms) {
        SsaDag dag;
        if (!lift_program_to_ssa(puzzle, cur_prog, dag)) break;

        // Build current distinct value set
        std::unordered_set<uint64_t> cur_vset(dag.vals.begin(), dag.vals.end());
        int N = static_cast<int>(dag.vals.size());

        // Rank targets by exclusive cost descending
        std::vector<int> t_by_excl(static_cast<size_t>(nT));
        std::iota(t_by_excl.begin(), t_by_excl.end(), 0);
        std::sort(t_by_excl.begin(), t_by_excl.end(), [&](int a, int b) {
            return dag.excl_cost[a] > dag.excl_cost[b];
        });

        // Pick a fresh subset of targets to LEAVE OUT of B_win so they can be ruined & recreated!
        uint64_t ruin_pool_mask = 0ULL;
        int mode = round % 4;
        int n_leave_out = std::min(nT, 8 + static_cast<int>(rng() % 13ULL));
        if (mode == 0) {
            // Focus on highest exclusive-cost targets (with slight jitter after round 0 so windows never repeat)
            int take = std::min(nT, 8 + ((round / 4) % 8));
            std::vector<int> top_pool(t_by_excl.begin(), t_by_excl.begin() + std::min(nT, take + (round > 0 ? 6 : 0)));
            if (round > 0) std::shuffle(top_pool.begin(), top_pool.end(), rng);
            for (int k = 0; k < std::min(take, static_cast<int>(top_pool.size())); ++k) {
                if (top_pool[k] < 64) ruin_pool_mask |= (1ULL << top_pool[k]);
            }
        } else if (mode == 3) {
            // Entanglement-unwinding mode: pick targets sharing rc=2..4 weakly-shared nodes!
            std::vector<uint64_t> weak_masks;
            for (int u = 0; u < N; ++u) {
                if (dag.is_start[u]) continue;
                int rc = __builtin_popcountll(dag.reach_mask[u]);
                if (rc >= 2 && rc <= 4) weak_masks.push_back(dag.reach_mask[u]);
            }
            if (!weak_masks.empty()) {
                std::shuffle(weak_masks.begin(), weak_masks.end(), rng);
                for (uint64_t wm : weak_masks) {
                    if (__builtin_popcountll(ruin_pool_mask | wm) <= std::min(nT - 4, 16)) {
                        ruin_pool_mask |= wm;
                    }
                    if (__builtin_popcountll(ruin_pool_mask) >= 10) break;
                }
            }
            if (__builtin_popcountll(ruin_pool_mask) < 4) {
                for (int k = 0; k < std::min(nT, 10); ++k) {
                    if (t_by_excl[k] < 64) ruin_pool_mask |= (1ULL << t_by_excl[k]);
                }
            }
        } else {
            // Randomized bias toward excl >= 4 targets
            std::vector<int> cands = t_by_excl;
            int split_hi = 0;
            while (split_hi < nT && dag.excl_cost[cands[split_hi]] >= 4) ++split_hi;
            if (split_hi >= 6) {
                std::shuffle(cands.begin(), cands.begin() + split_hi, rng);
                std::shuffle(cands.begin() + split_hi, cands.end(), rng);
            } else {
                std::shuffle(cands.begin(), cands.end(), rng);
            }
            for (int k = 0; k < n_leave_out; ++k) {
                if (cands[k] < 64) ruin_pool_mask |= (1ULL << cands[k]);
            }
        }

        // Select |B_win| <= win_sz backbone nodes from dag NOT exclusively owned by ruin_pool_mask!
        std::vector<int> eligible;
        eligible.reserve(static_cast<size_t>(N));
        for (int u = 0; u < N; ++u) {
            if (dag.is_start[u]) { eligible.push_back(u); continue; }
            uint64_t rm = dag.reach_mask[u];
            if (rm == 0ULL) continue;
            // Safe iff node is ALSO needed by at least one target outside ruin_pool_mask
            if ((rm & ~ruin_pool_mask) != 0ULL) {
                eligible.push_back(u);
            }
        }

        // Sort eligible nodes by diverse non-repeating window strategies
        auto split_it = std::partition(eligible.begin(), eligible.end(), [&](int u) { return dag.is_start[u]; });
        if (mode == 0) {
            std::sort(split_it, eligible.end(), [&](int a, int b) {
                return __builtin_popcountll(dag.reach_mask[a]) > __builtin_popcountll(dag.reach_mask[b]);
            });
            if (round > 0) {
                // Keep top-18 core backbone, randomize remainder from top-70 so each D3 Bloom is fresh
                auto mid = split_it + std::min<std::ptrdiff_t>(18, eligible.end() - split_it);
                auto hi = split_it + std::min<std::ptrdiff_t>(75, eligible.end() - split_it);
                std::shuffle(mid, hi, rng);
            }
        } else if (mode == 1) {
            // Bit-stratified with randomized phase offset
            int phase = static_cast<int>(rng() % 5ULL);
            std::sort(split_it, eligible.end(), [&](int a, int b) {
                int ba = (bit_length64(dag.vals[a]) + phase) % 5;
                int bb = (bit_length64(dag.vals[b]) + phase) % 5;
                if (ba != bb) return ba < bb;
                return __builtin_popcountll(dag.reach_mask[a]) > __builtin_popcountll(dag.reach_mask[b]);
            });
        } else if (mode == 2) {
            std::shuffle(split_it, eligible.end(), rng);
        } else {
            // Scale-diverse backbone favoring mid-range 14..34b values for 60b multiplicative templates
            std::sort(split_it, eligible.end(), [&](int a, int b) {
                int ba = bit_length64(dag.vals[a]);
                int bb = bit_length64(dag.vals[b]);
                bool ma = (ba >= 12 && ba <= 34);
                bool mb = (bb >= 12 && bb <= 34);
                if (ma != mb) return ma > mb;
                return __builtin_popcountll(dag.reach_mask[a]) > __builtin_popcountll(dag.reach_mask[b]);
            });
            auto mid = split_it + std::min<std::ptrdiff_t>(14, eligible.end() - split_it);
            auto hi = split_it + std::min<std::ptrdiff_t>(80, eligible.end() - split_it);
            std::shuffle(mid, hi, rng);
        }

        std::vector<uint64_t> b_win;
        std::unordered_set<uint64_t> b_win_set;
        b_win.reserve(static_cast<size_t>(win_sz));
        for (int u : eligible) {
            if (static_cast<int>(b_win.size()) >= win_sz) break;
            if (b_win_set.insert(dag.vals[u]).second) b_win.push_back(dag.vals[u]);
        }
        if (b_win.size() < 4U) { ++round; continue; }

        // Determine ALL targets whose exclusive nodes don't intersect b_win_set
        std::vector<int> avail_targets;
        std::vector<uint64_t> avail_tvals;
        for (int ti = 0; ti < nT && ti < 64; ++ti) {
            if (ruin_pool_mask & (1ULL << ti)) {
                avail_targets.push_back(ti);
                avail_tvals.push_back(targets[ti]);
            }
        }
        if (avail_targets.empty()) { ++round; continue; }

        // Build 10 GiB D3 Blocked Bloom ONCE for B_win (~100 ms)
        if (!oracle.set_bank(b_win, static_cast<uint64_t>(puzzle.value_limit), /*build_d3=*/true)) {
            ++round;
            continue;
        }
        attr.lns_windows_tried++;
        if (attr.d3_bloom_fpr == 0.0) {
            attr.d3_bloom_fpr = oracle.measure_d3_bloom_fpr(65536U, rng());
        }

        BankContext ctx;
        ctx.build(oracle);

        // Run GPU single templates + GPU multi-target backward hub collisions on avail_tvals!
        auto raw_singles = oracle.probe_single_templates(
            avail_tvals, cfg.include_exact_div, cfg.include_t7b_factor, cfg.include_t8_d3xd3, 10);
        auto raw_hubs = oracle.find_backward_hub_collisions(
            avail_tvals, cfg.include_exact_div, cfg.include_shifted_hubs, 6, 1024U);

        // Helper: compute stripped nodes when ruining target subset C (subset of avail_targets)
        auto try_commit_replacement = [&](
            const std::vector<int>& orig_tidxs,
            const std::vector<uint64_t>& new_vals,
            int tpl_kind,
            bool exact_div,
            bool shifted,
            bool is_multi) -> bool {
            uint64_t cmask = 0ULL;
            for (int ti : orig_tidxs) {
                if (ti < 64) cmask |= (1ULL << ti);
            }
            // Strip all non-start nodes whose reach_mask is strictly contained in cmask!
            std::unordered_set<uint64_t> kept_vals;
            kept_vals.reserve(cur_vset.size() + 32);
            for (int u = 0; u < N; ++u) {
                if (dag.is_start[u] || (dag.reach_mask[u] & ~cmask) != 0ULL) {
                    kept_vals.insert(dag.vals[u]);
                }
            }
            for (uint64_t nv : new_vals) kept_vals.insert(nv);

            // Fast value-set cardinality filter: only invoke scheduler if net value count drops or ties!
            if (kept_vals.size() > cur_vset.size()) return false;
            if (kept_vals.size() == cur_vset.size() && cur_peak < 46) return false;

            std::vector<uint64_t> vlist(kept_vals.begin(), kept_vals.end());
            std::vector<santa2026::Instruction> cand_prog;
            int cand_peak = 99;
            if (!schedule_and_verify_values(puzzle, vlist, rng(), /*thorough_fallback=*/true, cand_prog, cand_peak)) {
                return false;
            }
            int cur_len = static_cast<int>(cur_prog.size());
            int new_len = static_cast<int>(cand_prog.size());
            if (new_len < cur_len || (new_len == cur_len && cand_peak < cur_peak)) {
                cur_prog = std::move(cand_prog);
                cur_peak = cand_peak;
                attr.lns_accepted_moves++;
                if (is_multi) {
                    attr.lns_multi_moves++;
                    int kb = std::min(4, static_cast<int>(orig_tidxs.size()));
                    attr.cluster_k_hits[kb]++;
                } else {
                    attr.lns_k1_moves++;
                    attr.cluster_k_hits[1]++;
                }
                if (tpl_kind >= 0 && tpl_kind < 8) attr.tpl_hits[tpl_kind]++;
                if (exact_div) attr.exact_div_hits++;
                if (shifted) attr.shifted_hub_hits++;
                return true;
            }
            return false;
        };

        bool improved_this_round = false;

        // A. Evaluate multi-target GPU backward hub collisions FIRST (highest leverage: breaks entanglement!)
        std::sort(raw_hubs.begin(), raw_hubs.end(), [](const HubCollisionGroup& a, const HubCollisionGroup& b) {
            if (a.h_tier != b.h_tier) return a.h_tier < b.h_tier;
            if (a.num_targets != b.num_targets) return a.num_targets > b.num_targets;
            return a.shift_d < b.shift_d;
        });
        int hub_tests = 0;
        for (const auto& grp : raw_hubs) {
            if (hub_tests >= 160 || elapsed_ms(t0) >= budget_ms) break;
            // Verify base hub + individual edges so a single low-excl target never vetoes a profitable >=2-target subset
            std::vector<uint64_t> hub_vals;
            if (!ctx.reconstruct_hub_le4(grp.h_val, hub_vals)) continue;
            if (grp.shift_d > 0ULL) {
                if (!ctx.reconstruct_le3(grp.shift_d, hub_vals)) continue;
                uint64_t h2 = 0ULL;
                if (!add_le_limit(grp.h_val, grp.shift_d, ctx.limit, h2)) continue;
                hub_vals.push_back(h2);
            }
            struct VerifiedEdge {
                int orig_ti;
                int edge_gain;
                bool used_div;
                std::vector<uint64_t> vals;
            };
            std::vector<VerifiedEdge> vedges;
            std::unordered_set<uint32_t> seen_lt;
            for (int ei = 0; ei < static_cast<int>(grp.num_edges); ++ei) {
                const HubEdge& e = grp.edges[ei];
                if (e.target_idx >= avail_tvals.size() || !seen_lt.insert(e.target_idx).second) continue;
                uint64_t T = avail_tvals[e.target_idx];
                uint64_t Q_target = T;
                if (e.div_b_idx != 63U) {
                    if (e.div_b_idx >= ctx.bank.size()) continue;
                    uint64_t b = ctx.bank[e.div_b_idx];
                    if (b < 2ULL || !mul_le_limit(T, b, ctx.limit, Q_target)) continue;
                }
                uint64_t m = ctx.edge_m_val(e);
                if (m < 2ULL) continue;
                uint64_t prod = 0ULL;
                if (!mul_le_limit(e.h_val, m, ctx.limit, prod)) continue;
                uint64_t r = 0ULL;
                if (e.sign == 0U) {
                    if (Q_target <= prod) continue;
                    r = Q_target - prod;
                } else {
                    if (prod <= Q_target) continue;
                    r = prod - Q_target;
                }
                std::vector<uint64_t> tmp;
                if (!ctx.reconstruct_le3(m, tmp)) continue;
                if (!ctx.reconstruct_le3(r, tmp)) continue;
                tmp.push_back(prod);
                tmp.push_back(Q_target);
                if (e.div_b_idx != 63U) tmp.push_back(T);
                int orig_ti = avail_targets[e.target_idx];
                int ec = count_new_values(tmp, b_win_set);
                vedges.push_back(VerifiedEdge{orig_ti, dag.excl_cost[orig_ti] - ec, e.div_b_idx != 63U, std::move(tmp)});
            }
            if (vedges.size() < 2U) continue;
            ++hub_tests;
            // Sort edges by individual marginal gain descending; keep the best prefix of size >= 2
            std::sort(vedges.begin(), vedges.end(), [](const VerifiedEdge& a, const VerifiedEdge& b) {
                return a.edge_gain > b.edge_gain;
            });
            std::vector<int> orig_t;
            std::vector<uint64_t> comb_vals = hub_vals;
            bool used_div = false;
            for (size_t vi = 0; vi < vedges.size(); ++vi) {
                if (vi >= 2U && vedges[vi].edge_gain < 0) break;
                orig_t.push_back(vedges[vi].orig_ti);
                comb_vals.insert(comb_vals.end(), vedges[vi].vals.begin(), vedges[vi].vals.end());
                if (vedges[vi].used_div) used_div = true;
            }
            if (try_commit_replacement(orig_t, comb_vals, -2, used_div, grp.shift_d > 0ULL, true)) {
                improved_this_round = true;
                break;
            }
        }
        if (improved_this_round) { ++round; continue; }

        // B. Evaluate k=1 single-target high-density replacements + batch k=2..5 simultaneous ruins!
        std::sort(raw_singles.begin(), raw_singles.end(), [](const SingleHit& a, const SingleHit& b) {
            return a.est_cost < b.est_cost;
        });
        std::vector<VerifiedCandidate> best_per_local_t(avail_tvals.size());
        std::vector<int> best_gain_per_t(avail_tvals.size(), -999);
        std::vector<bool> has_per_t(avail_tvals.size(), false);

        for (const auto& sh : raw_singles) {
            if (sh.target_idx >= avail_tvals.size()) continue;
            int lt = static_cast<int>(sh.target_idx);
            int ot = avail_targets[lt];
            if (has_per_t[lt] && static_cast<int>(sh.est_cost) >= dag.excl_cost[ot] + 2) continue;
            VerifiedCandidate vc;
            if (!verify_single_hit(ctx, sh, avail_tvals[lt], vc)) continue;
            // Exact gain accounting for non-exclusive values already present in cur_vset
            int new_c = count_new_values(vc.needed_values, cur_vset);
            int gain = dag.excl_cost[ot] - new_c;
            if (!has_per_t[lt] || gain > best_gain_per_t[lt]) {
                best_gain_per_t[lt] = gain;
                best_per_local_t[lt] = std::move(vc);
                has_per_t[lt] = true;
            }
        }

        // Try best individual k=1 improving replacements
        std::vector<int> lorder(avail_tvals.size());
        std::iota(lorder.begin(), lorder.end(), 0);
        std::sort(lorder.begin(), lorder.end(), [&](int a, int b) {
            return best_gain_per_t[a] > best_gain_per_t[b];
        });
        for (int lt : lorder) {
            if (!has_per_t[lt] || best_gain_per_t[lt] < 0) break;
            if (elapsed_ms(t0) >= budget_ms) break;
            const auto& vc = best_per_local_t[lt];
            if (try_commit_replacement({avail_targets[lt]}, vc.needed_values, vc.tpl_kind, vc.used_exact_div, false, false)) {
                improved_this_round = true;
                break;
            }
        }

        // C. Try combined batch ruin of top k=3..5 targets together (exposes shared rc=2..4 nodes!)
        if (!improved_this_round && elapsed_ms(t0) < budget_ms) {
            std::vector<int> batch_t;
            std::vector<uint64_t> batch_vals;
            for (int lt : lorder) {
                if (!has_per_t[lt]) continue;
                if (best_gain_per_t[lt] < -1) break;
                batch_t.push_back(avail_targets[lt]);
                const auto& nv = best_per_local_t[lt].needed_values;
                batch_vals.insert(batch_vals.end(), nv.begin(), nv.end());
                if (batch_t.size() >= 4U) break;
            }
            if (batch_t.size() >= 2U) {
                try_commit_replacement(batch_t, batch_vals, -2, false, false, true);
            }
        }

        ++round;
    }
}

}  // namespace

SolveOutput solve_puzzle(
    CosynthOracle& oracle,
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>* init_program,
    const SolverConfig& cfg) {
    auto t_start = Clock::now();
    SolveOutput out;
    out.attr.id = puzzle.id;
    std::mt19937_64 rng(cfg.seed ^ std::hash<std::string>{}(puzzle.id));

    std::vector<uint64_t> targets;
    targets.reserve(puzzle.targets.size());
    for (int64_t t : puzzle.targets) targets.push_back(static_cast<uint64_t>(t));
    uint64_t limit = static_cast<uint64_t>(puzzle.value_limit);

    // Record verified init baseline if provided
    if (init_program && !init_program->empty()) {
        auto vr = santa2026::verify_program(puzzle, *init_program);
        if (vr.valid && vr.peak_live_regs <= puzzle.registers) {
            out.attr.init_ops = vr.length;
            out.attr.init_peak = vr.peak_live_regs;
            out.best_program = *init_program;
            out.attr.best_ops = vr.length;
            out.attr.best_peak = vr.peak_live_regs;
            out.attr.best_source = "init";
        }
    }

    double total_ms_budget = cfg.seconds_per_puzzle * 1000.0;
    double p1_budget_ms = cfg.run_cold ? (total_ms_budget * cfg.phase1_budget_frac) : 0.0;
    double p2_budget_ms = cfg.run_cold ? (total_ms_budget * cfg.phase2_budget_frac) : 0.0;

    // ==================== PHASE 1: Evolutionary/SA Joint Bank Co-Design ====================
    std::vector<BankDag> top_banks;
    if (cfg.run_cold) {
        auto tp1 = Clock::now();
        std::vector<BankDag> seeds;
        // Seed 0: warm-core bank if available
        if (init_program && !init_program->empty()) {
            SsaDag init_dag;
            if (lift_program_to_ssa(puzzle, *init_program, init_dag)) {
                auto wc = extract_warm_core_bank(init_dag, cfg.max_bank_size);
                if (wc.nodes.size() >= puzzle.starting_values.size() + 4U) {
                    seeds.push_back(std::move(wc));
                }
            }
        }
        // Seeds 1..4: diverse fresh geometric / smooth / bit-stratified banks
        for (int st = 0; st < 4; ++st) {
            seeds.push_back(build_seed_bank(puzzle, cfg.max_bank_size, st, rng));
        }

        auto eval_bank = [&](BankDag& bd) -> double {
            auto bv = bd.values();
            if (!oracle.set_bank(bv, limit, /*build_d3=*/false)) return 1e18;
            auto ev = oracle.eval_bank_fast(targets, cfg.include_exact_div);
            double sum = static_cast<double>(bv.size()) * 0.85;
            for (uint8_t c : ev.target_cost) sum += static_cast<double>(c);
            bd.fitness = sum;
            out.attr.phase1_evals++;
            return sum;
        };

        for (auto& s : seeds) eval_bank(s);
        std::sort(seeds.begin(), seeds.end(), [](const BankDag& a, const BankDag& b) {
            return a.fitness < b.fitness;
        });

        BankDag cur = seeds[0];
        top_banks.push_back(seeds[0]);
        for (size_t i = 1; i < seeds.size() && top_banks.size() < static_cast<size_t>(cfg.phase2_top_banks); ++i) {
            top_banks.push_back(seeds[i]);
        }

        // Fast SA mutation loop (< 10 ms/gen using 256 MiB D2 Bloom!)
        for (int gen = 0; gen < cfg.phase1_gens && elapsed_ms(tp1) < p1_budget_ms; ++gen) {
            BankDag child;
            if (!mutate_bank_dag(cur, limit, rng, child)) continue;
            double cf = eval_bank(child);
            double temp = 2.0 * std::pow(0.05, static_cast<double>(gen) / std::max(1, cfg.phase1_gens));
            double diff = cf - cur.fitness;
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            if (diff <= 0.0 || u01(rng) < std::exp(-diff / std::max(0.05, temp))) {
                cur = child;
            }
            // Maintain diverse top_banks
            if (cf < top_banks.back().fitness) {
                auto cv = child.values();
                std::unordered_set<uint64_t> cset(cv.begin(), cv.end());
                bool distinct = true;
                for (auto& tb : top_banks) {
                    int same = 0;
                    for (const auto& nd : tb.nodes) if (cset.count(nd.val)) ++same;
                    if (same >= static_cast<int>(cv.size()) - 3) {
                        if (cf < tb.fitness) tb = child;
                        distinct = false;
                        break;
                    }
                }
                if (distinct) {
                    if (top_banks.size() < static_cast<size_t>(cfg.phase2_top_banks)) {
                        top_banks.push_back(child);
                    } else {
                        top_banks.back() = child;
                    }
                }
                std::sort(top_banks.begin(), top_banks.end(), [](const BankDag& a, const BankDag& b) {
                    return a.fitness < b.fitness;
                });
            }
        }
        out.attr.phase1_ms = elapsed_ms(tp1);
    }

    // ==================== PHASE 2: Cold Localized Hub-Collision Synthesis ====================
    if (cfg.run_cold && !top_banks.empty()) {
        auto tp2 = Clock::now();
        for (size_t bi = 0; bi < top_banks.size(); ++bi) {
            if (bi > 0 && elapsed_ms(tp2) >= p2_budget_ms) break;
            std::vector<santa2026::Instruction> cprog;
            int cpeak = 99;
            if (run_cold_on_bank(oracle, puzzle, top_banks[bi], cfg, rng(), cprog, cpeak, out.attr)) {
                int clen = static_cast<int>(cprog.size());
                if (out.attr.cold_ops < 0 || clen < out.attr.cold_ops ||
                    (clen == out.attr.cold_ops && cpeak < out.attr.cold_peak)) {
                    out.cold_program = std::move(cprog);
                    out.attr.cold_ops = clen;
                    out.attr.cold_peak = cpeak;
                }
            }
        }
        out.attr.phase2_ms = elapsed_ms(tp2);

        if (out.attr.cold_ops >= 0 &&
            (out.attr.best_ops < 0 || out.attr.cold_ops < out.attr.best_ops ||
             (out.attr.cold_ops == out.attr.best_ops && out.attr.cold_peak < out.attr.best_peak))) {
            out.best_program = out.cold_program;
            out.attr.best_ops = out.attr.cold_ops;
            out.attr.best_peak = out.attr.cold_peak;
            out.attr.best_source = "phase12_cold";
        }
    }

    // ==================== PHASE 3: Register-Windowed D3 Multi-Target Warm LNS ====================
    if (cfg.run_lns && !out.best_program.empty()) {
        auto tp3 = Clock::now();
        double rem_ms = std::max(5000.0, total_ms_budget - elapsed_ms(t_start));
        std::vector<santa2026::Instruction> lns_prog = out.best_program;
        int lns_peak = out.attr.best_peak;
        run_phase3_warm_lns(oracle, puzzle, cfg, rem_ms, rng, lns_prog, lns_peak, out.attr);
        out.attr.phase3_ms = elapsed_ms(tp3);

        auto vr = santa2026::verify_program(puzzle, lns_prog);
        if (vr.valid && vr.peak_live_regs <= puzzle.registers) {
            out.lns_program = std::move(lns_prog);
            out.attr.lns_ops = vr.length;
            out.attr.lns_peak = vr.peak_live_regs;
            if (out.attr.best_ops < 0 || vr.length < out.attr.best_ops ||
                (vr.length == out.attr.best_ops && vr.peak_live_regs < out.attr.best_peak)) {
                out.best_program = out.lns_program;
                out.attr.best_ops = vr.length;
                out.attr.best_peak = vr.peak_live_regs;
                out.attr.best_source = "phase3_warm_lns";
            }
        }
    }

    out.attr.total_ms = elapsed_ms(t_start);
    return out;
}

}  // namespace cosynth
