#include "solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>

namespace stamppool {

namespace {

struct PoolSlot {
    uint64_t val = 0ULL;
    int32_t dag_node = -1;
    int16_t birth_step = 0;
    int16_t use_count = 0;
    uint8_t is_start = 0U;
};

struct BasisConfig {
    int small_ops = 5;
    int quarter_ops = 0;
    int half_ops = 14;
    int band_shift = 0;     // shift around B/2
    int p_max = 41;         // <= 42 keeps peak_live <= 46 < 48
    int promote_mode = 2;   // 0=hub, 1=hub+m, 2=hub+m+r
    double hub_bonus = 0.25;
    double spread_weight = 1.0;
    double jitter = 0.0;
    uint64_t rng_seed = 1ULL;
};

int avg_target_bits(const Puzzle& puz) {
    if (puz.targets.empty()) return 40;
    double sum = 0.0;
    for (uint64_t t : puz.targets) sum += static_cast<double>(bit_len64(t));
    return static_cast<int>(std::llround(sum / static_cast<double>(puz.targets.size())));
}

int half_bucket(uint64_t v, uint64_t lo, uint64_t hi) {
    if (v <= lo) return 0;
    if (v >= hi) return 63;
    double lv = std::log2(static_cast<double>(v));
    double l0 = std::log2(static_cast<double>(lo));
    double l1 = std::log2(static_cast<double>(hi));
    if (l1 <= l0 + 1e-9) return 0;
    int b = static_cast<int>(((lv - l0) / (l1 - l0)) * 64.0);
    if (b < 0) b = 0;
    if (b > 63) b = 63;
    return b;
}

bool pool_contains(const std::vector<PoolSlot>& pool, uint64_t val) {
    for (const auto& s : pool) {
        if (s.val == val) return true;
    }
    return false;
}

int find_in_pool(const std::vector<PoolSlot>& pool, uint64_t val) {
    for (int i = 0; i < static_cast<int>(pool.size()); ++i) {
        if (pool[static_cast<std::size_t>(i)].val == val) return i;
    }
    return -1;
}

// ============================================================================
// Phase 1: Compact Concentrated B/2 Stamp-Basis Construction
// ============================================================================

int build_stamp_basis(
    const Puzzle& puz,
    const BasisConfig& cfg,
    uint64_t half_lo,
    uint64_t half_hi,
    int B,
    SSADag& dag,
    std::vector<PoolSlot>& pool) {
    dag.init_from_puzzle(puz);
    pool.clear();
    for (int k = 0; k < dag.n_starts; ++k) {
        PoolSlot ps{};
        ps.val = dag.nodes[static_cast<std::size_t>(k)].val;
        ps.dag_node = k;
        ps.birth_step = 0;
        ps.is_start = 1U;
        pool.push_back(ps);
    }

    std::mt19937_64 rng(cfg.rng_seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    int ops_emitted = 0;

    auto emit_to_pool = [&](uint8_t op, int pi, int pj) -> bool {
        if (static_cast<int>(pool.size()) >= cfg.p_max) return false;
        int32_t nid = dag.add_op(
            op,
            pool[static_cast<std::size_t>(pi)].dag_node,
            pool[static_cast<std::size_t>(pj)].dag_node,
            puz.value_limit);
        if (nid < 0) return false;
        uint64_t v = dag.nodes[static_cast<std::size_t>(nid)].val;
        if (pool_contains(pool, v)) {
            dag.nodes.pop_back();
            return false;
        }
        PoolSlot ps{};
        ps.val = v;
        ps.dag_node = nid;
        ps.birth_step = static_cast<int16_t>(ops_emitted + 1);
        pool.push_back(ps);
        ++ops_emitted;
        return true;
    };

    // 1a. Ensure value 1 is available (sv[0] / sv[0])
    if (!pool_contains(pool, 1ULL) && !pool.empty()) {
        emit_to_pool(OP_DIV, 0, 0);
    }

    // 1b. Small stamp-chain seed (values in [2, 128]) maximizing |D1_small|
    {
        std::unordered_set<uint64_t> d1_small;
        auto add_small_d1 = [&](uint64_t v) {
            for (const auto& s : pool) {
                uint64_t out = 0ULL;
                if (safe_add(v, s.val, 256ULL, out)) d1_small.insert(out);
                if (safe_sub(v, s.val, 256ULL, out)) d1_small.insert(out);
                if (safe_sub(s.val, v, 256ULL, out)) d1_small.insert(out);
                if (safe_mul(v, s.val, 256ULL, out)) d1_small.insert(out);
            }
        };
        for (const auto& s : pool) {
            if (s.val <= 128ULL) add_small_d1(s.val);
        }

        for (int step = 0; step < cfg.small_ops; ++step) {
            if (static_cast<int>(pool.size()) >= cfg.p_max) break;
            double best_sc = -1e18;
            int best_i = -1, best_j = -1;
            uint8_t best_op = OP_ADD;
            uint64_t best_v = 0ULL;

            const int np = static_cast<int>(pool.size());
            std::unordered_set<uint64_t> seen_cand;
            for (int i = 0; i < np; ++i) {
                for (int j = 0; j < np; ++j) {
                    uint64_t a = pool[static_cast<std::size_t>(i)].val;
                    uint64_t b = pool[static_cast<std::size_t>(j)].val;
                    uint8_t ops[4] = {OP_ADD, OP_SUB, OP_MUL, OP_DIV};
                    for (uint8_t op : ops) {
                        if ((op == OP_ADD || op == OP_MUL) && i > j) continue;
                        if (op == OP_SUB && i == j) continue;
                        uint64_t v = 0ULL;
                        if (!safe_apply(op, a, b, 128ULL, v)) continue;
                        if (v < 2ULL || pool_contains(pool, v) || !seen_cand.insert(v).second) continue;

                        int new_cov = 0;
                        for (const auto& s : pool) {
                            if (s.val > 128ULL) continue;
                            uint64_t out = 0ULL;
                            if (safe_add(v, s.val, 256ULL, out) && !d1_small.count(out)) ++new_cov;
                            if (safe_sub(v, s.val, 256ULL, out) && !d1_small.count(out)) ++new_cov;
                            if (safe_sub(s.val, v, 256ULL, out) && !d1_small.count(out)) ++new_cov;
                            if (safe_mul(v, s.val, 256ULL, out) && !d1_small.count(out)) ++new_cov;
                        }
                        double sc = static_cast<double>(new_cov) + cfg.jitter * u01(rng) * 3.0;
                        // Prefer having 2 and 3 early
                        if (v == 2ULL) sc += 5.0;
                        if (v == 3ULL) sc += 2.0;
                        if (sc > best_sc) {
                            best_sc = sc;
                            best_i = i;
                            best_j = j;
                            best_op = op;
                            best_v = v;
                        }
                    }
                }
            }
            if (best_i < 0) break;
            if (emit_to_pool(best_op, best_i, best_j)) {
                add_small_d1(best_v);
            } else {
                break;
            }
        }
    }

    // 1c. Optional quarter-scale seed (around B/4 bits, helps 50b/60b multiplicative D2)
    if (cfg.quarter_ops > 0 && B >= 44) {
        int q_bits = B / 4;
        uint64_t q_lo = 1ULL << std::max(3, q_bits - 2);
        uint64_t q_hi = std::min<uint64_t>(puz.value_limit, uint64_t{1} << std::min(30, q_bits + 2));
        double q_center = static_cast<double>(q_bits);

        for (int step = 0; step < cfg.quarter_ops; ++step) {
            if (static_cast<int>(pool.size()) >= cfg.p_max) break;
            double best_sc = -1e18;
            int best_i = -1, best_j = -1;
            uint8_t best_op = OP_MUL;

            const int np = static_cast<int>(pool.size());
            std::unordered_set<uint64_t> seen;
            for (int i = 0; i < np; ++i) {
                for (int j = 0; j < np; ++j) {
                    uint64_t a = pool[static_cast<std::size_t>(i)].val;
                    uint64_t b = pool[static_cast<std::size_t>(j)].val;
                    uint8_t ops[4] = {OP_ADD, OP_SUB, OP_MUL, OP_DIV};
                    for (uint8_t op : ops) {
                        if ((op == OP_ADD || op == OP_MUL) && i > j) continue;
                        if (op == OP_SUB && i == j) continue;
                        uint64_t v = 0ULL;
                        if (!safe_apply(op, a, b, q_hi, v)) continue;
                        if (v < q_lo || pool_contains(pool, v) || !seen.insert(v).second) continue;

                        double lv = std::log2(static_cast<double>(v));
                        double min_dist = 10.0;
                        for (const auto& s : pool) {
                            if (s.val >= q_lo && s.val <= q_hi) {
                                double d = std::fabs(lv - std::log2(static_cast<double>(s.val)));
                                if (d < min_dist) min_dist = d;
                            }
                        }
                        double sc = min_dist * 4.0 - std::fabs(lv - q_center) + cfg.jitter * u01(rng) * 1.5;
                        if (sc > best_sc) {
                            best_sc = sc;
                            best_i = i;
                            best_j = j;
                            best_op = op;
                        }
                    }
                }
            }
            if (best_i < 0) break;
            if (!emit_to_pool(best_op, best_i, best_j)) break;
        }
    }

    // 1d. Fast bootstrap into [half_lo, half_hi] until >= 2 pool values sit in band
    const double center_log = 0.5 * (std::log2(static_cast<double>(half_lo)) +
                                     std::log2(static_cast<double>(half_hi)));
    for (int boot = 0; boot < 6; ++boot) {
        int in_band = 0;
        for (const auto& s : pool) {
            if (s.val >= half_lo && s.val <= half_hi) ++in_band;
        }
        if (in_band >= 2 || static_cast<int>(pool.size()) >= cfg.p_max) break;

        double best_sc = -1e18;
        int best_i = -1, best_j = -1;
        uint8_t best_op = OP_MUL;

        const int np = static_cast<int>(pool.size());
        std::unordered_set<uint64_t> seen;
        for (int i = 0; i < np; ++i) {
            for (int j = 0; j < np; ++j) {
                uint64_t a = pool[static_cast<std::size_t>(i)].val;
                uint64_t b = pool[static_cast<std::size_t>(j)].val;
                uint8_t ops[4] = {OP_ADD, OP_SUB, OP_MUL, OP_DIV};
                for (uint8_t op : ops) {
                    if ((op == OP_ADD || op == OP_MUL) && i > j) continue;
                    if (op == OP_SUB && i == j) continue;
                    uint64_t v = 0ULL;
                    if (!safe_apply(op, a, b, std::min(puz.value_limit, half_hi), v)) continue;
                    if (pool_contains(pool, v) || !seen.insert(v).second) continue;

                    double lv = std::log2(static_cast<double>(v));
                    bool inside = (v >= half_lo && v <= half_hi);
                    double sc = inside ? (100.0 - std::fabs(lv - center_log) * 4.0)
                                       : (lv - center_log);
                    // Encourage distinctness if one value is already in band
                    if (inside && in_band > 0) {
                        double md = 10.0;
                        for (const auto& s : pool) {
                            if (s.val >= half_lo && s.val <= half_hi) {
                                double d = std::fabs(lv - std::log2(static_cast<double>(s.val)));
                                if (d < md) md = d;
                            }
                        }
                        sc += md * 6.0;
                    }
                    sc += cfg.jitter * u01(rng) * 3.0;
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_i = i;
                        best_j = j;
                        best_op = op;
                    }
                }
            }
        }
        if (best_i < 0) break;
        if (!emit_to_pool(best_op, best_i, best_j)) break;
    }

    // 1e. Kohonen-Corander Concentrated B/2 Stamp-Basis Growth
    std::unordered_set<uint64_t> d1_half;
    std::array<int, 64> bkt_cnt{};
    bkt_cnt.fill(0);

    auto register_in_d1_half = [&](uint64_t v) {
        if (v >= half_lo && v <= half_hi) {
            ++bkt_cnt[static_cast<std::size_t>(half_bucket(v, half_lo, half_hi))];
        }
        for (const auto& s : pool) {
            uint64_t out = 0ULL;
            auto ins = [&](uint64_t w) {
                if (w >= half_lo && w <= half_hi) d1_half.insert(w);
            };
            if (safe_add(v, s.val, puz.value_limit, out)) ins(out);
            if (safe_sub(v, s.val, puz.value_limit, out)) ins(out);
            if (safe_sub(s.val, v, puz.value_limit, out)) ins(out);
            if (safe_mul(v, s.val, puz.value_limit, out)) ins(out);
            if (safe_div(v, s.val, puz.value_limit, out)) ins(out);
            if (safe_div(s.val, v, puz.value_limit, out)) ins(out);
        }
    };
    for (const auto& s : pool) register_in_d1_half(s.val);

    for (int step = 0; step < cfg.half_ops; ++step) {
        if (static_cast<int>(pool.size()) >= cfg.p_max) break;
        const int np = static_cast<int>(pool.size());

        struct Cand {
            uint64_t val;
            int i;
            int j;
            uint8_t op;
        };
        std::vector<Cand> cands;
        cands.reserve(static_cast<std::size_t>(np * np));
        std::unordered_set<uint64_t> seen;

        for (int i = 0; i < np; ++i) {
            for (int j = 0; j < np; ++j) {
                uint64_t a = pool[static_cast<std::size_t>(i)].val;
                uint64_t b = pool[static_cast<std::size_t>(j)].val;
                uint8_t ops[4] = {OP_ADD, OP_SUB, OP_MUL, OP_DIV};
                for (uint8_t op : ops) {
                    if ((op == OP_ADD || op == OP_MUL) && i > j) continue;
                    if (op == OP_SUB && i == j) continue;
                    uint64_t v = 0ULL;
                    if (!safe_apply(op, a, b, half_hi, v)) continue;
                    if (v < half_lo || pool_contains(pool, v) || !seen.insert(v).second) continue;
                    cands.push_back({v, i, j, op});
                }
            }
        }
        if (cands.empty()) break;

        // If too many candidates, subsample deterministically to keep Phase 1 < 5ms
        if (cands.size() > 320U) {
            std::shuffle(cands.begin(), cands.end(), rng);
            cands.resize(320U);
        }

        double best_sc = -1e18;
        Cand best_c = cands[0];

        for (const auto& c : cands) {
            int new_d1 = 0;
            uint64_t v = c.val;
            for (const auto& s : pool) {
                uint64_t out = 0ULL;
                if (safe_add(v, s.val, half_hi, out) && out >= half_lo && !d1_half.count(out)) ++new_d1;
                if (safe_sub(v, s.val, half_hi, out) && out >= half_lo && !d1_half.count(out)) ++new_d1;
                if (safe_sub(s.val, v, half_hi, out) && out >= half_lo && !d1_half.count(out)) ++new_d1;
                if (safe_mul(v, s.val, half_hi, out) && out >= half_lo && !d1_half.count(out)) ++new_d1;
                if (safe_div(v, s.val, half_hi, out) && out >= half_lo && !d1_half.count(out)) ++new_d1;
                if (safe_div(s.val, v, half_hi, out) && out >= half_lo && !d1_half.count(out)) ++new_d1;
            }
            int bkt = half_bucket(v, half_lo, half_hi);
            double spread = 12.0 / (1.0 + static_cast<double>(bkt_cnt[static_cast<std::size_t>(bkt)]));
            // Prefer non-additive diversity slightly (mul/div) to reduce additive collisions
            double div_bonus = (c.op == OP_MUL || c.op == OP_DIV) ? 1.5 : 0.0;
            double sc = static_cast<double>(new_d1)
                      + cfg.spread_weight * spread
                      + div_bonus
                      + cfg.jitter * u01(rng) * static_cast<double>(std::max(1, new_d1)) * 0.25;
            if (sc > best_sc) {
                best_sc = sc;
                best_c = c;
            }
        }

        if (emit_to_pool(best_c.op, best_c.i, best_c.j)) {
            register_in_d1_half(best_c.val);
        } else {
            break;
        }
    }

    return ops_emitted;
}

// ============================================================================
// Exact Host Recipe Materializer (dry-run cost counter & live SSA emitter)
// ============================================================================

int32_t materialize_u_idx(
    int32_t u_idx,
    const std::vector<D1Entry>& host_d1,
    const std::vector<UEntry>& host_u,
    const std::vector<PoolSlot>& pool,
    std::unordered_map<uint64_t, int32_t>& live_map,
    SSADag& dag,
    uint64_t value_limit,
    bool dry_run,
    int& ops_added) {
    if (u_idx < 0 || u_idx >= static_cast<int32_t>(host_u.size())) return -1;
    const UEntry& ue = host_u[static_cast<std::size_t>(u_idx)];
    auto it = live_map.find(ue.val);
    if (it != live_map.end()) return it->second;

    uint8_t cost = u_meta_cost(ue.meta);
    if (cost == 0U) {
        int pi = static_cast<int>(u_meta_p2(ue.meta));
        if (pi < 0 || pi >= static_cast<int>(pool.size())) return -1;
        int32_t nid = pool[static_cast<std::size_t>(pi)].dag_node;
        live_map[ue.val] = nid;
        return nid;
    }

    uint32_t d1_i = u_meta_d1(ue.meta);
    if (d1_i >= host_d1.size()) return -1;
    const D1Entry& d1 = host_d1[static_cast<std::size_t>(d1_i)];

    int32_t d1_node = -1;
    auto it_d1 = live_map.find(d1.val);
    if (it_d1 != live_map.end()) {
        d1_node = it_d1->second;
    } else {
        if (d1.a_idx >= pool.size() || d1.b_idx >= pool.size()) return -1;
        int32_t na = pool[static_cast<std::size_t>(d1.a_idx)].dag_node;
        int32_t nb = pool[static_cast<std::size_t>(d1.b_idx)].dag_node;
        uint64_t chk = 0ULL;
        if (!safe_apply(d1.op, dag.nodes[static_cast<std::size_t>(na)].val,
                        dag.nodes[static_cast<std::size_t>(nb)].val, value_limit, chk) ||
            chk != d1.val) {
            return -1;
        }
        ++ops_added;
        if (dry_run) {
            d1_node = 10000000 + ops_added;
        } else {
            d1_node = dag.add_op(d1.op, na, nb, value_limit);
            if (d1_node < 0) return -1;
        }
        live_map[d1.val] = d1_node;
    }

    if (cost == 1U) {
        return d1_node;
    }

    // cost == 2
    int pi2 = static_cast<int>(u_meta_p2(ue.meta));
    if (pi2 < 0 || pi2 >= static_cast<int>(pool.size())) return -1;
    int32_t p2_node = pool[static_cast<std::size_t>(pi2)].dag_node;
    uint8_t op2 = u_meta_op2(ue.meta);
    uint8_t rev2 = u_meta_rev2(ue.meta);

    uint64_t va = rev2 ? pool[static_cast<std::size_t>(pi2)].val : d1.val;
    uint64_t vb = rev2 ? d1.val : pool[static_cast<std::size_t>(pi2)].val;
    uint64_t chk = 0ULL;
    if (!safe_apply(op2, va, vb, value_limit, chk) || chk != ue.val) return -1;

    ++ops_added;
    int32_t res_node = -1;
    if (dry_run) {
        res_node = 10000000 + ops_added;
    } else {
        int32_t na = rev2 ? p2_node : d1_node;
        int32_t nb = rev2 ? d1_node : p2_node;
        res_node = dag.add_op(op2, na, nb, value_limit);
        if (res_node < 0) return -1;
    }
    live_map[ue.val] = res_node;
    return res_node;
}

int32_t materialize_synth(
    uint64_t expected_val,
    const SynthRecipe& rec,
    const std::vector<D1Entry>& host_d1,
    const std::vector<UEntry>& host_u,
    const std::vector<PoolSlot>& pool,
    std::unordered_map<uint64_t, int32_t>& live_map,
    SSADag& dag,
    uint64_t value_limit,
    bool dry_run,
    int& ops_added) {
    if (rec.kind == SYNTH_ZERO && expected_val == 0ULL) return -2;
    if (rec.kind == SYNTH_NONE) return -1;

    auto it = live_map.find(expected_val);
    if (it != live_map.end()) return it->second;

    if (rec.kind == SYNTH_U_DIRECT) {
        if (rec.u1_idx < 0 || rec.u1_idx >= static_cast<int32_t>(host_u.size())) return -1;
        if (host_u[static_cast<std::size_t>(rec.u1_idx)].val != expected_val) return -1;
        return materialize_u_idx(rec.u1_idx, host_d1, host_u, pool, live_map, dag, value_limit, dry_run, ops_added);
    }

    if (rec.kind == SYNTH_D3_U_OP_P) {
        int32_t u_node = materialize_u_idx(rec.u1_idx, host_d1, host_u, pool, live_map, dag, value_limit, dry_run, ops_added);
        if (u_node < 0) return -1;
        if (rec.p_idx >= pool.size()) return -1;
        int32_t p_node = pool[static_cast<std::size_t>(rec.p_idx)].dag_node;
        bool rev = (rec.op & 0x80U) != 0U;
        uint8_t op = rec.op & 0x7FU;
        uint64_t vu = host_u[static_cast<std::size_t>(rec.u1_idx)].val;
        uint64_t vp = pool[static_cast<std::size_t>(rec.p_idx)].val;
        uint64_t chk = 0ULL;
        if (!safe_apply(op, rev ? vp : vu, rev ? vu : vp, value_limit, chk) || chk != expected_val) return -1;
        ++ops_added;
        int32_t res_node = dry_run ? (10000000 + ops_added)
                                   : dag.add_op(op, rev ? p_node : u_node, rev ? u_node : p_node, value_limit);
        if (res_node < 0) return -1;
        live_map[expected_val] = res_node;
        return res_node;
    }

    if (rec.kind == SYNTH_NN_U_PM_U) {
        int32_t u1_node = materialize_u_idx(rec.u1_idx, host_d1, host_u, pool, live_map, dag, value_limit, dry_run, ops_added);
        int32_t u2_node = materialize_u_idx(rec.u2_idx, host_d1, host_u, pool, live_map, dag, value_limit, dry_run, ops_added);
        if (u1_node < 0 || u2_node < 0) return -1;
        uint64_t v1 = host_u[static_cast<std::size_t>(rec.u1_idx)].val;
        uint64_t v2 = host_u[static_cast<std::size_t>(rec.u2_idx)].val;
        uint64_t chk = 0ULL;
        if (!safe_apply(rec.op, v1, v2, value_limit, chk) || chk != expected_val) return -1;
        ++ops_added;
        int32_t res_node = dry_run ? (10000000 + ops_added)
                                   : dag.add_op(rec.op, u1_node, u2_node, value_limit);
        if (res_node < 0) return -1;
        live_map[expected_val] = res_node;
        return res_node;
    }

    if (rec.kind == SYNTH_P_MUL_U_PM) {
        int32_t q_node = materialize_u_idx(rec.u1_idx, host_d1, host_u, pool, live_map, dag, value_limit, dry_run, ops_added);
        if (q_node < 0 || rec.p_idx >= pool.size()) return -1;
        int32_t p_node = pool[static_cast<std::size_t>(rec.p_idx)].dag_node;
        uint64_t vq = host_u[static_cast<std::size_t>(rec.u1_idx)].val;
        uint64_t vp = pool[static_cast<std::size_t>(rec.p_idx)].val;
        uint64_t prod = 0ULL;
        if (!safe_mul(vq, vp, value_limit, prod)) return -1;

        int32_t prod_node = -1;
        auto it_p = live_map.find(prod);
        if (it_p != live_map.end()) {
            prod_node = it_p->second;
        } else {
            ++ops_added;
            prod_node = dry_run ? (10000000 + ops_added) : dag.add_op(OP_MUL, q_node, p_node, value_limit);
            if (prod_node < 0) return -1;
            live_map[prod] = prod_node;
        }
        if (rec.u2_idx < 0) {
            return (prod == expected_val) ? prod_node : -1;
        }
        int32_t r_node = materialize_u_idx(rec.u2_idx, host_d1, host_u, pool, live_map, dag, value_limit, dry_run, ops_added);
        if (r_node < 0) return -1;
        uint64_t vr = host_u[static_cast<std::size_t>(rec.u2_idx)].val;
        uint64_t chk = 0ULL;
        if (!safe_apply(rec.op, prod, vr, value_limit, chk) || chk != expected_val) return -1;
        ++ops_added;
        int32_t res_node = dry_run ? (10000000 + ops_added)
                                   : dag.add_op(rec.op, prod_node, r_node, value_limit);
        if (res_node < 0) return -1;
        live_map[expected_val] = res_node;
        return res_node;
    }

    if (rec.kind == SYNTH_D3_TREE) {
        if (rec.u1_idx < 0 || rec.u1_idx >= static_cast<int32_t>(host_d1.size()) ||
            rec.u2_idx < 0 || rec.u2_idx >= static_cast<int32_t>(host_d1.size())) return -1;
        auto mat_d1 = [&](int32_t d1_i) -> int32_t {
            const D1Entry& e = host_d1[static_cast<std::size_t>(d1_i)];
            auto it_l = live_map.find(e.val);
            if (it_l != live_map.end()) return it_l->second;
            if (e.a_idx >= pool.size() || e.b_idx >= pool.size()) return -1;
            int32_t na = pool[static_cast<std::size_t>(e.a_idx)].dag_node;
            int32_t nb = pool[static_cast<std::size_t>(e.b_idx)].dag_node;
            uint64_t chk = 0ULL;
            if (!safe_apply(e.op, dag.nodes[static_cast<std::size_t>(na)].val,
                            dag.nodes[static_cast<std::size_t>(nb)].val, value_limit, chk) ||
                chk != e.val) {
                return -1;
            }
            ++ops_added;
            int32_t nid = dry_run ? (10000000 + ops_added) : dag.add_op(e.op, na, nb, value_limit);
            if (nid < 0) return -1;
            live_map[e.val] = nid;
            return nid;
        };
        int32_t n1 = mat_d1(rec.u1_idx);
        int32_t n2 = mat_d1(rec.u2_idx);
        if (n1 < 0 || n2 < 0) return -1;
        uint64_t v1 = host_d1[static_cast<std::size_t>(rec.u1_idx)].val;
        uint64_t v2 = host_d1[static_cast<std::size_t>(rec.u2_idx)].val;
        uint64_t chk = 0ULL;
        if (!safe_apply(rec.op, v1, v2, value_limit, chk) || chk != expected_val) return -1;
        ++ops_added;
        int32_t res_node = dry_run ? (10000000 + ops_added) : dag.add_op(rec.op, n1, n2, value_limit);
        if (res_node < 0) return -1;
        live_map[expected_val] = res_node;
        return res_node;
    }

    return -1;
}

// Evaluate or emit a DirectHitCandidate
bool apply_direct_hit(
    const DirectHitCandidate& cand,
    uint64_t target_val,
    const std::vector<D1Entry>& host_d1,
    const std::vector<UEntry>& host_u,
    const std::vector<PoolSlot>& pool,
    SSADag& dag,
    uint64_t value_limit,
    bool dry_run,
    int& ops_added,
    std::vector<std::pair<uint64_t, int32_t>>& promoted_out) {
    ops_added = 0;
    std::unordered_map<uint64_t, int32_t> live_map;
    for (const auto& s : pool) live_map[s.val] = s.dag_node;

    if (cand.sign == 2) {
        int32_t tn = materialize_synth(
            target_val, cand.h_rec, host_d1, host_u, pool, live_map, dag, value_limit, dry_run, ops_added);
        return tn >= 0;
    }

    int32_t hn = materialize_synth(
        cand.h_val, cand.h_rec, host_d1, host_u, pool, live_map, dag, value_limit, dry_run, ops_added);
    if (hn < 0) return false;
    int32_t mn = materialize_u_idx(
        cand.m_u_idx, host_d1, host_u, pool, live_map, dag, value_limit, dry_run, ops_added);
    if (mn < 0) return false;

    uint64_t mv = host_u[static_cast<std::size_t>(cand.m_u_idx)].val;
    uint64_t prod = 0ULL;
    if (!safe_mul(cand.h_val, mv, value_limit, prod)) return false;

    int32_t pn = -1;
    auto it_p = live_map.find(prod);
    if (it_p != live_map.end()) {
        pn = it_p->second;
    } else {
        ++ops_added;
        pn = dry_run ? (10000000 + ops_added) : dag.add_op(OP_MUL, hn, mn, value_limit);
        if (pn < 0) return false;
        live_map[prod] = pn;
    }

    int32_t rn = -2;
    if (cand.r_val == 0ULL) {
        if (prod != target_val) return false;
    } else {
        rn = materialize_synth(
            cand.r_val, cand.r_rec, host_d1, host_u, pool, live_map, dag, value_limit, dry_run, ops_added);
        if (rn < 0) return false;
        uint8_t fin_op = (cand.sign == 0U) ? OP_ADD : OP_SUB;
        uint64_t chk = 0ULL;
        if (!safe_apply(fin_op, prod, cand.r_val, value_limit, chk) || chk != target_val) return false;
        if (!live_map.count(target_val)) {
            ++ops_added;
            int32_t tn = dry_run ? (10000000 + ops_added) : dag.add_op(fin_op, pn, rn, value_limit);
            if (tn < 0) return false;
            live_map[target_val] = tn;
        }
    }

    if (!dry_run) {
        promoted_out.push_back({cand.h_val, hn});
        promoted_out.push_back({mv, mn});
        if (cand.r_val > 0ULL && rn >= 0) promoted_out.push_back({cand.r_val, rn});
    }
    return true;
}

// Evaluate or emit a MultiHubCandidate (emits h once, then each target leg sequentially)
bool apply_multi_hub(
    const MultiHubCandidate& cand,
    const std::vector<uint64_t>& rem_targets,
    const std::vector<D1Entry>& host_d1,
    const std::vector<UEntry>& host_u,
    const std::vector<PoolSlot>& pool,
    SSADag& dag,
    uint64_t value_limit,
    bool dry_run,
    int& ops_added,
    std::vector<std::pair<uint64_t, int32_t>>& promoted_out) {
    ops_added = 0;
    if (cand.num_legs < 2) return false;

    std::unordered_map<uint64_t, int32_t> base_live;
    for (const auto& s : pool) base_live[s.val] = s.dag_node;

    int32_t hn = materialize_synth(
        cand.h_val, cand.h_rec, host_d1, host_u, pool, base_live, dag, value_limit, dry_run, ops_added);
    if (hn < 0) return false;

    if (!dry_run) {
        promoted_out.push_back({cand.h_val, hn});
    }

    // Emit each target leg with only pool + h kept live across legs (bounds peak_live <= |P| + 4!)
    for (int i = 0; i < cand.num_legs; ++i) {
        const HubTargetLeg& leg = cand.legs[i];
        if (leg.target_idx < 0 || leg.target_idx >= static_cast<int32_t>(rem_targets.size())) return false;
        uint64_t T = rem_targets[static_cast<std::size_t>(leg.target_idx)];

        std::unordered_map<uint64_t, int32_t> leg_live;
        for (const auto& s : pool) leg_live[s.val] = s.dag_node;
        leg_live[cand.h_val] = hn;

        int32_t mn = materialize_u_idx(
            leg.m_u_idx, host_d1, host_u, pool, leg_live, dag, value_limit, dry_run, ops_added);
        if (mn < 0) return false;
        uint64_t mv = host_u[static_cast<std::size_t>(leg.m_u_idx)].val;

        uint64_t prod = 0ULL;
        if (!safe_mul(cand.h_val, mv, value_limit, prod)) return false;

        int32_t pn = -1;
        auto it_p = leg_live.find(prod);
        if (it_p != leg_live.end()) {
            pn = it_p->second;
        } else {
            ++ops_added;
            pn = dry_run ? (10000000 + ops_added) : dag.add_op(OP_MUL, hn, mn, value_limit);
            if (pn < 0) return false;
            leg_live[prod] = pn;
        }

        int32_t rn = -2;
        if (leg.r_val == 0ULL) {
            if (prod != T) return false;
        } else {
            rn = materialize_synth(
                leg.r_val, leg.r_rec, host_d1, host_u, pool, leg_live, dag, value_limit, dry_run, ops_added);
            if (rn < 0) return false;
            uint8_t fin_op = (leg.sign == 0U) ? OP_ADD : OP_SUB;
            uint64_t chk = 0ULL;
            if (!safe_apply(fin_op, prod, leg.r_val, value_limit, chk) || chk != T) return false;
            if (!leg_live.count(T)) {
                ++ops_added;
                int32_t tn = dry_run ? (10000000 + ops_added) : dag.add_op(fin_op, pn, rn, value_limit);
                if (tn < 0) return false;
            }
        }
        if (!dry_run) {
            promoted_out.push_back({mv, mn});
            if (leg.r_val > 0ULL && rn >= 0) promoted_out.push_back({leg.r_val, rn});
        }
    }
    return true;
}

// ============================================================================
// Phase 3: Dynamic Pool Promotion & Register-Lifetime-Aware Phased Retirement
// ============================================================================

void promote_into_pool(
    std::vector<PoolSlot>& pool,
    uint64_t val,
    int32_t dag_node,
    int cur_step,
    int p_max,
    uint64_t half_lo,
    uint64_t half_hi,
    int rem_target_count) {
    if (dag_node < 0 || val == 0ULL) return;
    if (pool_contains(pool, val)) return;
    // Never pollute pool with full B-bit targets/products
    if (val > half_hi) return;
    // Only promote half-band values or small useful deltas
    bool is_half = (val >= half_lo && val <= half_hi);
    bool is_small = (val <= 128ULL);
    if (!is_half && !is_small) return;

    if (static_cast<int>(pool.size()) < p_max) {
        PoolSlot ps{};
        ps.val = val;
        ps.dag_node = dag_node;
        ps.birth_step = static_cast<int16_t>(cur_step);
        pool.push_back(ps);
        return;
    }

    // Count small constants currently in pool so we never starve small deltas
    int small_cnt = 0;
    for (const auto& s : pool) {
        if (s.val <= 128ULL) ++small_cnt;
    }
    if (is_small && small_cnt >= 8) return;

    // Pick victim to retire (prefer non-band bootstrapping intermediates first,
    // then most crowded/redundant value inside the half band)
    int victim = -1;
    double worst_score = 1e18;  // lower score => retire first

    for (int i = 0; i < static_cast<int>(pool.size()); ++i) {
        const PoolSlot& s = pool[static_cast<std::size_t>(i)];
        if (s.val == 1ULL) continue;  // keep 1 alive for fallback & unit deltas
        if (s.val <= 128ULL && small_cnt <= 4 && rem_target_count > 4) continue;

        bool s_half = (s.val >= half_lo && s.val <= half_hi);
        bool s_small = (s.val <= 128ULL);

        double keep_score = 0.0;
        if (!s_half && !s_small) {
            // Early Phase-1 bootstrap node outside both small and half bands: retire FIRST!
            keep_score = -100.0 + 0.01 * static_cast<double>(s.birth_step);
        } else if (s_small) {
            keep_score = 10.0 + 0.1 * static_cast<double>(s.use_count);
        } else {
            // Half-band node: keep value proportional to log-gap to nearest neighbor in pool
            double lv = std::log2(static_cast<double>(s.val));
            double min_gap = 10.0;
            for (int j = 0; j < static_cast<int>(pool.size()); ++j) {
                if (i == j) continue;
                uint64_t u = pool[static_cast<std::size_t>(j)].val;
                if (u >= half_lo && u <= half_hi) {
                    double d = std::fabs(lv - std::log2(static_cast<double>(u)));
                    if (d < min_gap) min_gap = d;
                }
            }
            keep_score = min_gap * 50.0 + 0.05 * static_cast<double>(s.birth_step);
        }

        if (keep_score < worst_score) {
            worst_score = keep_score;
            victim = i;
        }
    }

    if (victim >= 0) {
        // Only retire a half-band member for a new half-band member if new member is not worse,
        // OR always retire non-band bootstrapping nodes!
        if (worst_score < 0.0 || is_half) {
            PoolSlot ps{};
            ps.val = val;
            ps.dag_node = dag_node;
            ps.birth_step = static_cast<int16_t>(cur_step);
            pool[static_cast<std::size_t>(victim)] = ps;
        }
    }
}

// ============================================================================
// Guaranteed Clean Fallback Emitter (100% valid, <= 3 live scratch regs)
// ============================================================================

int32_t emit_binary_from_one(
    uint64_t target,
    int32_t one_node,
    SSADag& dag,
    uint64_t value_limit) {
    if (target == 1ULL) return one_node;
    int bl = bit_len64(target);
    int32_t acc = one_node;
    for (int bit = bl - 2; bit >= 0; --bit) {
        acc = dag.add_op(OP_ADD, acc, acc, value_limit);
        if (acc < 0) return -1;
        if (((target >> bit) & 1ULL) != 0ULL) {
            acc = dag.add_op(OP_ADD, acc, one_node, value_limit);
            if (acc < 0) return -1;
        }
    }
    return acc;
}

int32_t emit_fallback_value(
    uint64_t x,
    const std::vector<D1Entry>& host_d1,
    const std::vector<UEntry>& host_u,
    const std::vector<PoolSlot>& pool,
    SSADag& dag,
    uint64_t value_limit,
    int depth) {
    if (x == 0ULL || x > value_limit) return -1;
    int pi = find_in_pool(pool, x);
    if (pi >= 0) return pool[static_cast<std::size_t>(pi)].dag_node;

    // Check exact match in host_u
    auto it = std::lower_bound(
        host_u.begin(), host_u.end(), x,
        [](const UEntry& e, uint64_t v) { return e.val < v; });
    if (it != host_u.end() && it->val == x) {
        std::unordered_map<uint64_t, int32_t> lm;
        for (const auto& s : pool) lm[s.val] = s.dag_node;
        int dummy = 0;
        int32_t nid = materialize_u_idx(
            static_cast<int32_t>(it - host_u.begin()),
            host_d1, host_u, pool, lm, dag, value_limit, false, dummy);
        if (nid >= 0) return nid;
    }

    // Try p * u +/- rem (reduces bit length dramatically in 1 step!)
    if (depth < 3 && !host_u.empty()) {
        uint64_t best_rem = x;
        int best_p = -1;
        int best_u = -1;
        uint8_t best_op = OP_ADD;

        for (int i = 0; i < static_cast<int>(pool.size()); ++i) {
            uint64_t p = pool[static_cast<std::size_t>(i)].val;
            if (p < 2ULL || p > x) continue;
            uint64_t q = x / p;
            auto u_it = std::lower_bound(
                host_u.begin(), host_u.end(), q,
                [](const UEntry& e, uint64_t v) { return e.val < v; });
            int center = static_cast<int>(u_it - host_u.begin());
            for (int d = -1; d <= 1; ++d) {
                int ui = center + d;
                if (ui < 0 || ui >= static_cast<int>(host_u.size())) continue;
                uint64_t u = host_u[static_cast<std::size_t>(ui)].val;
                uint64_t prod = 0ULL;
                if (!safe_mul(p, u, value_limit, prod)) continue;
                uint64_t rem = (x >= prod) ? (x - prod) : (prod - x);
                if (rem < best_rem) {
                    best_rem = rem;
                    best_p = i;
                    best_u = ui;
                    best_op = (x >= prod) ? OP_ADD : OP_SUB;
                }
            }
        }

        // Also check direct nearest neighbor u +/- rem
        int center = static_cast<int>(it - host_u.begin());
        int best_nn_u = -1;
        uint64_t best_nn_rem = x;
        uint8_t best_nn_op = OP_ADD;
        for (int d = -1; d <= 0; ++d) {
            int ui = center + d;
            if (ui < 0 || ui >= static_cast<int>(host_u.size())) continue;
            uint64_t u = host_u[static_cast<std::size_t>(ui)].val;
            uint64_t rem = (x >= u) ? (x - u) : (u - x);
            if (rem < best_nn_rem) {
                best_nn_rem = rem;
                best_nn_u = ui;
                best_nn_op = (x >= u) ? OP_ADD : OP_SUB;
            }
        }

        if (best_nn_u >= 0 && best_nn_rem <= best_rem && best_nn_rem < (x >> 1)) {
            std::unordered_map<uint64_t, int32_t> lm;
            for (const auto& s : pool) lm[s.val] = s.dag_node;
            int dummy = 0;
            int32_t un = materialize_u_idx(best_nn_u, host_d1, host_u, pool, lm, dag, value_limit, false, dummy);
            if (un >= 0) {
                if (best_nn_rem == 0ULL) return un;
                int32_t rn = emit_fallback_value(best_nn_rem, host_d1, host_u, pool, dag, value_limit, depth + 1);
                if (rn >= 0) {
                    int32_t fin = dag.add_op(best_nn_op, un, rn, value_limit);
                    if (fin >= 0) return fin;
                }
            }
        }

        if (best_p >= 0 && best_rem < (x >> 2)) {
            std::unordered_map<uint64_t, int32_t> lm;
            for (const auto& s : pool) lm[s.val] = s.dag_node;
            int dummy = 0;
            int32_t un = materialize_u_idx(best_u, host_d1, host_u, pool, lm, dag, value_limit, false, dummy);
            if (un >= 0) {
                int32_t pn = dag.add_op(OP_MUL, pool[static_cast<std::size_t>(best_p)].dag_node, un, value_limit);
                if (pn >= 0) {
                    if (best_rem == 0ULL) return pn;
                    int32_t rn = emit_fallback_value(best_rem, host_d1, host_u, pool, dag, value_limit, depth + 1);
                    if (rn >= 0) {
                        int32_t fin = dag.add_op(best_op, pn, rn, value_limit);
                        if (fin >= 0) return fin;
                    }
                }
            }
        }
    }

    // Ultimate 100%-guaranteed binary doubling fallback from 1
    int one_pi = find_in_pool(pool, 1ULL);
    int32_t one_node = (one_pi >= 0)
        ? pool[static_cast<std::size_t>(one_pi)].dag_node
        : dag.add_op(OP_DIV, pool[0].dag_node, pool[0].dag_node, value_limit);
    if (one_node < 0) return -1;
    return emit_binary_from_one(x, one_node, dag, value_limit);
}

// ============================================================================
// Single Complete Cold Solve Run
// ============================================================================

struct SingleRunResult {
    bool ok = false;
    std::vector<Instruction> prog;
    PuzzleSolveStats stats;
};

SingleRunResult run_single_stamppool(
    const Puzzle& puz,
    GpuPoolEngine& gpu,
    const BasisConfig& cfg,
    int max_m,
    int max_regs) {
    SingleRunResult rr{};
    rr.stats.puzzle_id = puz.id;
    rr.stats.best_basis_half_ops = cfg.half_ops;
    rr.stats.best_band_shift = cfg.band_shift;

    const int B = avg_target_bits(puz);
    const int center = std::max(8, B / 2 + cfg.band_shift);
    const uint64_t half_lo = 1ULL << std::max(4, center - 2);
    const uint64_t half_hi = std::min<uint64_t>(puz.value_limit, uint64_t{1} << std::min(60, center + 2));
    const uint64_t m_lo = uint64_t{1} << std::max(3, center - 3);
    const uint64_t m_hi = std::min<uint64_t>(puz.value_limit, uint64_t{1} << std::min(60, center + 3));
    const uint64_t u_max_val = std::min<uint64_t>(puz.value_limit, uint64_t{1} << std::min(61, center + 4));

    SSADag dag;
    std::vector<PoolSlot> pool;
    rr.stats.stamp_basis_ops = build_stamp_basis(puz, cfg, half_lo, half_hi, B, dag, pool);

    // Collect remaining uncovered unique targets
    std::unordered_set<uint64_t> already;
    for (const auto& nd : dag.nodes) already.insert(nd.val);

    std::vector<uint64_t> rem_targets;
    std::unordered_set<uint64_t> uniq_t;
    for (uint64_t t : puz.targets) {
        if (uniq_t.insert(t).second && !already.count(t)) {
            rem_targets.push_back(t);
        }
    }

    // Track per-target marginal ops in emission order for 1st-half vs 2nd-half telemetry
    std::vector<std::pair<double, int>> emitted_ops_bits;  // (ops_for_target, bit_len)
    StepHarvestOutput h_out;
    int step_idx = 0;

    while (!rem_targets.empty()) {
        std::vector<uint64_t> p_vals;
        p_vals.reserve(pool.size());
        for (const auto& s : pool) p_vals.push_back(s.val);

        bool ok_gpu = gpu.harvest_step(
            p_vals, rem_targets, puz.value_limit, m_lo, m_hi, u_max_val, max_m, h_out);
        if (!ok_gpu) return rr;

        if (step_idx == 0) {
            rr.stats.d1_half_init = h_out.stats.n_d1_half;
            rr.stats.d2_half_init = h_out.stats.n_m_half;
        }
        if (h_out.stats.n_d1_half > rr.stats.d1_half_peak) rr.stats.d1_half_peak = h_out.stats.n_d1_half;
        if (h_out.stats.n_m_half > rr.stats.d2_half_peak) rr.stats.d2_half_peak = h_out.stats.n_m_half;
        rr.stats.harvested_2t += h_out.stats.hist_2t;
        rr.stats.harvested_3t += h_out.stats.hist_3t;
        rr.stats.harvested_4t_plus += h_out.stats.hist_4t_plus;

        // Dry-run score top direct hits & top multi-target hubs to get exact marginal ops
        double best_score = 1e18;
        int best_type = 0;  // 0=none, 1=direct, 2=multi_hub
        int best_idx = -1;
        std::vector<std::pair<uint64_t, int32_t>> dummy_prom;

        int n_dir_check = std::min<int>(static_cast<int>(h_out.direct_hits.size()), 256);
        for (int i = 0; i < n_dir_check; ++i) {
            const auto& c = h_out.direct_hits[static_cast<std::size_t>(i)];
            if (c.target_idx < 0 || c.target_idx >= static_cast<int32_t>(rem_targets.size())) continue;
            int ex_ops = 0;
            if (!apply_direct_hit(c, rem_targets[static_cast<std::size_t>(c.target_idx)],
                                  h_out.host_d1, h_out.host_u, pool, dag, puz.value_limit,
                                  true, ex_ops, dummy_prom)) {
                continue;
            }
            double sc = static_cast<double>(ex_ops);
            if (sc < best_score - 1e-6) {
                best_score = sc;
                best_type = 1;
                best_idx = i;
            }
        }

        int n_hub_check = std::min<int>(static_cast<int>(h_out.multi_hubs.size()), 128);
        for (int i = 0; i < n_hub_check; ++i) {
            const auto& mc = h_out.multi_hubs[static_cast<std::size_t>(i)];
            int ex_ops = 0;
            if (!apply_multi_hub(mc, rem_targets, h_out.host_d1, h_out.host_u, pool, dag,
                                 puz.value_limit, true, ex_ops, dummy_prom)) {
                continue;
            }
            double amort = static_cast<double>(ex_ops) / static_cast<double>(mc.num_legs);
            double bonus = cfg.hub_bonus * std::min(1.0, static_cast<double>(mc.num_legs - 1) / 3.0);
            double sc = amort - bonus;
            if (sc < best_score - 1e-6) {
                best_score = sc;
                best_type = 2;
                best_idx = i;
            }
        }

        std::vector<std::pair<uint64_t, int32_t>> promoted;
        std::vector<int> solved_indices;
        int ops_before = static_cast<int>(dag.nodes.size());

        if (best_type == 1) {
            const auto& c = h_out.direct_hits[static_cast<std::size_t>(best_idx)];
            int ex_ops = 0;
            if (apply_direct_hit(c, rem_targets[static_cast<std::size_t>(c.target_idx)],
                                 h_out.host_d1, h_out.host_u, pool, dag, puz.value_limit,
                                 false, ex_ops, promoted)) {
                solved_indices.push_back(c.target_idx);
                ++rr.stats.accepted_1t_direct;
                int actual_ops = static_cast<int>(dag.nodes.size()) - ops_before;
                emitted_ops_bits.push_back({static_cast<double>(actual_ops),
                                            bit_len64(rem_targets[static_cast<std::size_t>(c.target_idx)])});
            }
        } else if (best_type == 2) {
            const auto& mc = h_out.multi_hubs[static_cast<std::size_t>(best_idx)];
            int ex_ops = 0;
            if (apply_multi_hub(mc, rem_targets, h_out.host_d1, h_out.host_u, pool, dag,
                                puz.value_limit, false, ex_ops, promoted)) {
                int k = mc.num_legs;
                if (k == 2) ++rr.stats.accepted_2t_hubs;
                else if (k == 3) ++rr.stats.accepted_3t_hubs;
                else ++rr.stats.accepted_4t_plus_hubs;

                int actual_ops = static_cast<int>(dag.nodes.size()) - ops_before;
                double per_t = static_cast<double>(actual_ops) / static_cast<double>(k);
                for (int li = 0; li < k; ++li) {
                    int ti = mc.legs[li].target_idx;
                    solved_indices.push_back(ti);
                    emitted_ops_bits.push_back({per_t, bit_len64(rem_targets[static_cast<std::size_t>(ti)])});
                }
            }
        }

        // Fallback emitter if no valid GPU candidate succeeded
        if (solved_indices.empty()) {
            uint64_t T = rem_targets[0];
            int32_t tn = emit_fallback_value(T, h_out.host_d1, h_out.host_u, pool, dag, puz.value_limit, 0);
            if (tn < 0 || dag.nodes[static_cast<std::size_t>(tn)].val != T) {
                return rr;
            }
            solved_indices.push_back(0);
            ++rr.stats.fallback_targets;
            int actual_ops = static_cast<int>(dag.nodes.size()) - ops_before;
            emitted_ops_bits.push_back({static_cast<double>(actual_ops), bit_len64(T)});
        }

        // Remove solved targets (and any accidentally covered targets!)
        std::unordered_set<uint64_t> newly_produced;
        for (int ni = ops_before; ni < static_cast<int>(dag.nodes.size()); ++ni) {
            newly_produced.insert(dag.nodes[static_cast<std::size_t>(ni)].val);
        }
        std::vector<uint64_t> next_rem;
        next_rem.reserve(rem_targets.size());
        for (int i = 0; i < static_cast<int>(rem_targets.size()); ++i) {
            bool is_solved = false;
            for (int si : solved_indices) {
                if (si == i) { is_solved = true; break; }
            }
            if (!is_solved && !newly_produced.count(rem_targets[static_cast<std::size_t>(i)])) {
                next_rem.push_back(rem_targets[static_cast<std::size_t>(i)]);
            }
        }
        rem_targets.swap(next_rem);

        // Phase 3: Promote valuable intermediates (h, m, r) and retire dead/crowded pool regs
        int limit_prom = (cfg.promote_mode == 0) ? 1
                       : (cfg.promote_mode == 1) ? 2 : static_cast<int>(promoted.size());
        int n_prom = std::min<int>(static_cast<int>(promoted.size()), limit_prom);
        for (int pi = 0; pi < n_prom; ++pi) {
            promote_into_pool(
                pool, promoted[static_cast<std::size_t>(pi)].first,
                promoted[static_cast<std::size_t>(pi)].second,
                step_idx + 1, cfg.p_max, half_lo, half_hi,
                static_cast<int>(rem_targets.size()));
        }

        ++step_idx;
        if (dag.nodes.size() > static_cast<std::size_t>(kMaxInstructions + dag.n_starts)) {
            return rr;
        }
    }

    // Exact DCE + Backward-Liveness Register Allocation
    AllocResult ar = dce_and_allocate_regs(puz, dag);
    if (!ar.ok || ar.peak_live_regs > max_regs) {
        return rr;
    }

    rr.ok = true;
    rr.prog = std::move(ar.program);
    rr.stats.valid = true;
    rr.stats.best_ops = static_cast<int>(rr.prog.size());
    rr.stats.peak_live_regs = ar.peak_live_regs;
    rr.stats.pruned_ops = ar.pruned_ops;

    // Compute First-Half vs Second-Half telemetry
    int nt = static_cast<int>(emitted_ops_bits.size());
    if (nt >= 2) {
        int mid = nt / 2;
        double ops1 = static_cast<double>(std::max(0, rr.stats.stamp_basis_ops - rr.stats.pruned_ops));
        double bits1 = 0.0;
        for (int i = 0; i < mid; ++i) {
            ops1 += emitted_ops_bits[static_cast<std::size_t>(i)].first;
            bits1 += static_cast<double>(emitted_ops_bits[static_cast<std::size_t>(i)].second);
        }
        double ops2 = 0.0, bits2 = 0.0;
        for (int i = mid; i < nt; ++i) {
            ops2 += emitted_ops_bits[static_cast<std::size_t>(i)].first;
            bits2 += static_cast<double>(emitted_ops_bits[static_cast<std::size_t>(i)].second);
        }
        rr.stats.first_half_ops_per_t = ops1 / static_cast<double>(mid);
        rr.stats.second_half_ops_per_t = ops2 / static_cast<double>(nt - mid);
        rr.stats.first_half_bits_per_op = (ops1 > 0.0) ? (bits1 / ops1) : 0.0;
        rr.stats.second_half_bits_per_op = (ops2 > 0.0) ? (bits2 / ops2) : 0.0;
    }
    double tot_bits = 0.0;
    for (uint64_t t : puz.targets) tot_bits += static_cast<double>(bit_len64(t));
    rr.stats.total_bits_per_op = (rr.stats.best_ops > 0)
        ? (tot_bits / static_cast<double>(rr.stats.best_ops)) : 0.0;

    return rr;
}

std::vector<BasisConfig> make_config_schedule(int B, uint64_t base_seed, int max_regs) {
    int safe_p_hi = std::min(43, max_regs - 4);
    int safe_p_md = std::min(42, max_regs - 5);
    int safe_p_lo = std::min(40, max_regs - 6);
    if (safe_p_hi < 24) safe_p_hi = 24;
    if (safe_p_md < 22) safe_p_md = 22;
    if (safe_p_lo < 20) safe_p_lo = 20;

    const std::array<int, 8> half_opts = (B >= 55)
        ? std::array<int, 8>{24, 28, 20, 30, 22, 26, 18, 32}
        : (B >= 45)
        ? std::array<int, 8>{18, 22, 14, 26, 16, 20, 24, 12}
        : std::array<int, 8>{12, 16, 10, 20, 14, 18, 8, 22};
    const int small_opts[]   = {5, 6, 4, 7, 8};
    const int shift_opts[]   = {0, -1, 1, -2};
    const std::array<int, 3> quarter_opts = (B >= 55) ? std::array<int, 3>{2, 4, 0}
                                          : (B >= 45) ? std::array<int, 3>{0, 2, 3}
                                                      : std::array<int, 3>{0, 0, 1};
    const double hbon_opts[] = {0.35, 0.70, 0.15, 0.0, 1.0};
    const int pmax_opts[]    = {safe_p_hi, safe_p_md, safe_p_lo};
    const int prom_opts[]    = {2, 1, 2};

    std::vector<BasisConfig> out;
    out.reserve(256);
    for (int idx = 0; idx < 256; ++idx) {
        BasisConfig c{};
        c.half_ops      = half_opts[idx % 8];
        c.small_ops     = small_opts[(idx / 2) % 5];
        c.band_shift    = shift_opts[(idx / 3) % 4];
        c.quarter_ops   = quarter_opts[(idx / 4) % 3];
        c.hub_bonus     = hbon_opts[(idx / 5) % 5];
        c.p_max         = pmax_opts[(idx / 7) % 3];
        c.promote_mode  = prom_opts[(idx / 6) % 3];
        c.spread_weight = (idx % 3 == 0) ? 1.0 : ((idx % 3 == 1) ? 1.6 : 0.4);
        c.jitter        = (idx < 8) ? 0.0 : ((idx % 2 == 0) ? 0.35 : 0.85);
        c.rng_seed      = splitmix64(base_seed ^ (static_cast<uint64_t>(idx) * 0x9e3779b97f4a7c15ULL));
        out.push_back(c);
    }
    return out;
}

}  // namespace

SolveOutput solve_puzzle_stamppool(
    const Puzzle& puz,
    GpuPoolEngine& gpu,
    const SolverOptions& opts) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    SolveOutput out{};
    out.stats.puzzle_id = puz.id;

    const int B = avg_target_bits(puz);
    auto schedule = make_config_schedule(B, opts.seed, opts.max_regs);

    int best_ops = std::numeric_limits<int>::max();
    int best_pk = 999;
    int restarts = 0;

    for (int r = 0; r < opts.max_restarts; ++r) {
        double elapsed = std::chrono::duration<double>(Clock::now() - t0).count();
        if (r > 0 && elapsed >= opts.time_budget_sec) break;

        BasisConfig cfg = schedule[static_cast<std::size_t>(r % static_cast<int>(schedule.size()))];
        if (r >= static_cast<int>(schedule.size())) {
            cfg.rng_seed = splitmix64(cfg.rng_seed + static_cast<uint64_t>(r) * 1315423911ULL);
            cfg.jitter = 0.75;
        }

        SingleRunResult rr = run_single_stamppool(puz, gpu, cfg, opts.max_m, opts.max_regs);
        ++restarts;

        // If register cap hit on first run, retry with tighter p_max
        if (!rr.ok && r == 0) {
            cfg.p_max = std::max(20, cfg.p_max - 6);
            rr = run_single_stamppool(puz, gpu, cfg, opts.max_m, std::min(puz.registers, opts.max_regs + 1));
            ++restarts;
        }

        if (rr.ok) {
            if (rr.stats.best_ops < best_ops ||
                (rr.stats.best_ops == best_ops && rr.stats.peak_live_regs < best_pk)) {
                best_ops = rr.stats.best_ops;
                best_pk = rr.stats.peak_live_regs;
                out.best_program = std::move(rr.prog);
                out.stats = rr.stats;
                out.stats.best_restart_idx = r;
                if (opts.verbose) {
                    double now_s = std::chrono::duration<double>(Clock::now() - t0).count();
                    std::printf(
                        "[GPU %d] %s r=%d ops=%d pk=%d basis=%d(pruned=%d) d1h=%d->%d d2h=%d->%d "
                        "hubs_acc=(1T:%d,2T:%d,3T:%d,4T+:%d) fb=%d 1st/2nd=%.2f/%.2f (%.1fs)\n",
                        gpu.device_id(), puz.id.c_str(), r, best_ops, best_pk,
                        out.stats.stamp_basis_ops, out.stats.pruned_ops,
                        out.stats.d1_half_init, out.stats.d1_half_peak,
                        out.stats.d2_half_init, out.stats.d2_half_peak,
                        out.stats.accepted_1t_direct, out.stats.accepted_2t_hubs,
                        out.stats.accepted_3t_hubs, out.stats.accepted_4t_plus_hubs,
                        out.stats.fallback_targets,
                        out.stats.first_half_ops_per_t, out.stats.second_half_ops_per_t,
                        now_s);
                    std::fflush(stdout);
                }
            }
        }
    }

    out.stats.restarts_completed = restarts;
    out.stats.elapsed_sec = std::chrono::duration<double>(Clock::now() - t0).count();
    return out;
}

}  // namespace stamppool
