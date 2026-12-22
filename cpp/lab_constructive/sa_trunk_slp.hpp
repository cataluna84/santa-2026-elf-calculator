#pragma once

// Paradigm B: Whole-DAG Trunk-Mutating Simulated Annealing (`sa_trunk_slp`).
// Supports BOTH Arm B1 (Cold, from fast greedy/mini-beam seed) and Arm B2 (Warm, from head).
// Implements 4 moves with full telemetry:
//   Move 1 (trunk_swap):      Mutate a high-fanout (fo>=2) trunk node + minimal-ripple resynth.
//   Move 2 (pair_hub_merge):  Replace 2 nodes/targets (x, y) with a shared hub h (B1 cap B1, D1, diff, GCD).
//   Move 3 (multi_target_rip): Rip k in {1..4} targets (+ optional shared parent) + joint mini-beam.
//   Move 4 (compact_2for1):   Cross-recipe single-node deletion + exact 2-for-1 internal node substitution.

#include "common.hpp"
#include "heuristics.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lab_c {

struct MoveStats {
    uint64_t proposals = 0;
    uint64_t valid = 0;
    uint64_t accepted = 0;
    uint64_t uphill = 0;
    uint64_t best_impr = 0;
    int64_t ops_saved = 0;
};

struct SaConfig {
    bool warm_start = false;
    std::string init_program_json;  // required if warm_start == true
    double time_limit_sec = 60.0;
    double t_start = 1.65;
    double t_end = 0.08;
    int repair_beam_w = 4;
    uint64_t seed = 20262699ULL;
};

struct SaResult {
    bool valid = false;
    int init_ops = 0;
    int best_ops = 0;
    int peak_live = 0;
    std::string best_json;
    SsaDag best_dag;
    uint64_t total_steps = 0;
    uint64_t total_accepted = 0;
    uint64_t total_uphill = 0;
    uint64_t uphill_cascades = 0;  // best improvements discovered after >=1 uphill accept
    std::array<MoveStats, 4> moves{};  // 0:trunk_swap, 1:pair_hub, 2:multi_rip, 3:compact_2for1
    double elapsed_s = 0.0;
    double time_to_best_s = 0.0;
};

namespace detail_sa {

inline uint64_t dag_val_hash(const SsaDag& dag) noexcept {
    uint64_t h = splitmix64(dag.nodes.size() ^ 0x243f6a8885a308d3ULL);
    for (const auto& nd : dag.nodes) h ^= splitmix64(nd.val);
    return h;
}

inline double avg_trunk_fanout(const SsaDag& dag) {
    auto fo = dag.compute_fanout();
    int sum = 0, cnt = 0;
    for (size_t i = 0; i < dag.nodes.size(); ++i) {
        if (!dag.nodes[i].is_start && fo[i] >= 2) {
            sum += fo[i];
            ++cnt;
        }
    }
    return cnt > 0 ? (static_cast<double>(sum) / static_cast<double>(cnt)) : 0.0;
}

inline double dag_energy(const PuzzleData& pz, const SsaDag& dag, int& out_peak) {
    out_peak = fast_greedy_peak_regs(dag);
    double e = static_cast<double>(dag.num_ops()) - 0.012 * avg_trunk_fanout(dag);
    if (out_peak > pz.registers) {
        e += 4.0 * static_cast<double>(out_peak - pz.registers);
    }
    return e;
}

inline bool append_steps_to_dag(const PuzzleData& pz,
                                const SsaDag& base,
                                const std::vector<ChainStep>& steps,
                                SsaDag& out) {
    out = base;
    std::unordered_set<uint64_t> tset(pz.targets.begin(), pz.targets.end());
    std::unordered_map<uint64_t, int> v2id;
    v2id.reserve(base.nodes.size() * 2 + steps.size() * 2 + 16);
    for (int i = 0; i < static_cast<int>(out.nodes.size()); ++i) {
        v2id[out.nodes[i].val] = i;
    }
    for (const auto& s : steps) {
        if (v2id.find(s.val) != v2id.end()) continue;
        auto ita = v2id.find(s.a);
        auto itb = v2id.find(s.b);
        if (ita == v2id.end() || itb == v2id.end()) return false;
        uint64_t chk = 0;
        if (!eval_op(s.op, s.a, s.b, pz.value_limit, chk) || chk != s.val) return false;
        int id = static_cast<int>(out.nodes.size());
        v2id[s.val] = id;
        out.nodes.push_back(DagNode{s.val, ita->second, itb->second, s.op, false, tset.count(s.val) > 0});
    }
    out.prune_dead();
    return out.covers_all_targets(pz);
}

// Compute mask of targets missing from `dag`.
inline uint64_t missing_target_mask(const PuzzleHeurCtx& ctx, const SsaDag& dag) {
    uint64_t mask = 0;
    for (int ti = 0; ti < ctx.K && ti < 64; ++ti) {
        if (dag.find_val(ctx.pz.targets[ti]) < 0) mask |= (uint64_t{1} << ti);
    }
    return mask;
}

// Delete node `del_u` and compute exact minimal broken downstream cone:
// Any downstream node w whose value still has a valid 1-op cross-recipe among surviving nodes is REWIRED and KEPT!
inline void rip_node_minimal_ripple(const PuzzleHeurCtx& ctx,
                                    const SsaDag& dag,
                                    int del_u,
                                    SsaDag& out_keep,
                                    uint64_t& broken_tmask,
                                    HeurScratch& sc) {
    const int N = static_cast<int>(dag.nodes.size());
    std::vector<uint8_t> dead(static_cast<size_t>(N), 0);
    dead[static_cast<size_t>(del_u)] = 1;

    // Maintain alive values map for O(|alive|) cross-recipe survival checks
    std::vector<uint64_t> alive_vals;
    alive_vals.reserve(static_cast<size_t>(N));
    sc.live_map.clear(static_cast<size_t>(N) + 8);

    std::vector<DagNode> work = dag.nodes;
    std::vector<int> old_to_new(static_cast<size_t>(N), -1);
    out_keep.nodes.clear();
    out_keep.nodes.reserve(static_cast<size_t>(N));

    for (int i = 0; i < N; ++i) {
        if (dead[i]) continue;
        if (work[i].is_start) {
            int nid = static_cast<int>(out_keep.nodes.size());
            old_to_new[i] = nid;
            out_keep.nodes.push_back(work[i]);
            alive_vals.push_back(work[i].val);
            sc.live_map.insert_or_assign(work[i].val, nid);
            continue;
        }
        bool a_ok = !dead[work[i].a];
        bool b_ok = !dead[work[i].b];
        if (a_ok && b_ok) {
            int nid = static_cast<int>(out_keep.nodes.size());
            old_to_new[i] = nid;
            DagNode nd = work[i];
            nd.a = old_to_new[nd.a];
            nd.b = old_to_new[nd.b];
            out_keep.nodes.push_back(nd);
            alive_vals.push_back(nd.val);
            sc.live_map.insert_or_assign(nd.val, nid);
        } else {
            // Try to rewire node i via any valid cross-recipe in alive_vals!
            bool rewired = false;
            build_b1(work[i].val, alive_vals, ctx.vlim, sc.tmp_b1);
            for (const auto& be : sc.tmp_b1) {
                int32_t id_u = sc.live_map.find(be.u);
                if (id_u < 0) continue;
                int32_t id_s = be.self_op ? id_u : sc.live_map.find(be.s);
                if (id_s < 0) continue;
                int lhs = be.self_op ? id_u : (be.u_is_lhs ? id_u : id_s);
                int rhs = be.self_op ? id_u : (be.u_is_lhs ? id_s : id_u);
                uint64_t chk = 0;
                if (eval_op(be.op, out_keep.nodes[lhs].val, out_keep.nodes[rhs].val, ctx.vlim, chk) &&
                    chk == work[i].val) {
                    int nid = static_cast<int>(out_keep.nodes.size());
                    old_to_new[i] = nid;
                    DagNode nd = work[i];
                    nd.a = lhs;
                    nd.b = rhs;
                    nd.op = be.op;
                    out_keep.nodes.push_back(nd);
                    alive_vals.push_back(nd.val);
                    sc.live_map.insert_or_assign(nd.val, nid);
                    rewired = true;
                    break;
                }
            }
            if (!rewired) dead[i] = 1;
        }
    }

    out_keep.prune_dead();
    broken_tmask = missing_target_mask(ctx, out_keep);
}

// ============================================================================
// Move 1: Trunk Node Swap (fanout >= 2) + Minimal-Ripple Multi-Target Re-Synth
// ============================================================================

inline bool propose_trunk_swap(const PuzzleHeurCtx& ctx,
                               const SsaDag& cur,
                               int slack,
                               int beam_w,
                               HeurScratch& sc,
                               Rng& rng,
                               SsaDag& out_cand) {
    auto fo = cur.compute_fanout();
    std::vector<int> trunk_nodes;
    for (int i = 0; i < static_cast<int>(cur.nodes.size()); ++i) {
        if (!cur.nodes[i].is_start && fo[i] >= 2) trunk_nodes.push_back(i);
    }
    if (trunk_nodes.empty()) return false;

    // Pick a trunk node (try up to 3 draws to avoid ripping 100% of targets unless desired)
    int pick_u = trunk_nodes[rng.next_int(static_cast<int>(trunk_nodes.size()))];
    SsaDag keep;
    uint64_t broken = 0;
    const int max_preferred_broken = std::max(5, (ctx.K * 2) / 3);
    const bool allow_deep = (rng.next_double() < 0.20);
    for (int tries = 0; tries < 3; ++tries) {
        rip_node_minimal_ripple(ctx, cur, pick_u, keep, broken, sc);
        if (allow_deep || std::popcount(broken) <= max_preferred_broken) break;
        pick_u = trunk_nodes[rng.next_int(static_cast<int>(trunk_nodes.size()))];
    }

    // Free trunk deletion!
    if (broken == 0) {
        out_cand = std::move(keep);
        return true;
    }

    // Build D1(keep) excluding existing values and excluding old val(pick_u)
    const uint64_t old_val = cur.nodes[pick_u].val;
    std::vector<uint64_t> keep_vals = keep.all_values();
    std::sort(keep_vals.begin(), keep_vals.end());
    keep_vals.erase(std::unique(keep_vals.begin(), keep_vals.end()), keep_vals.end());

    sc.live_map.clear(keep_vals.size() + 8);
    for (size_t i = 0; i < keep_vals.size(); ++i) {
        sc.live_map.insert_if_absent(keep_vals[i], static_cast<int32_t>(i));
    }
    sc.live_map.insert_if_absent(old_val, -2);  // force genuine mutation u' != u!
    sc.d1.build(keep_vals, ctx.vlim, &sc.live_map);
    if (sc.d1.entries.empty()) return false;

    HeurKind hk = static_cast<HeurKind>(rng.next_int(3));
    std::vector<D1Entry> cands_u;
    cands_u.reserve(2);

    if (rng.next_double() < 0.78) {
        eval_state_with_d1(ctx, hk, keep_vals, broken, sc);
        std::vector<RankedCand> ranked;
        rank_d1_candidates(ctx, hk, keep_vals, broken, sc, 10, ranked, &rng, 0.45);
        if (!ranked.empty()) {
            int r0 = (rng.next_double() < 0.55) ? 0 : rng.next_int(static_cast<int>(ranked.size()));
            cands_u.push_back(sc.d1.entries[static_cast<size_t>(ranked[r0].d1_idx)]);
            if (ranked.size() >= 2) {
                int r1 = (r0 + 1 + rng.next_int(static_cast<int>(ranked.size()) - 1)) % static_cast<int>(ranked.size());
                cands_u.push_back(sc.d1.entries[static_cast<size_t>(ranked[r1].d1_idx)]);
            }
        }
    }
    if (cands_u.empty()) {
        cands_u.push_back(sc.d1.entries[rng.next_int(static_cast<int>(sc.d1.entries.size()))]);
    }

    const uint64_t orig_hash = dag_val_hash(cur);
    for (const auto& chosen_e : cands_u) {
        SsaDag seed_dag = keep;
        int id_a = seed_dag.find_val(chosen_e.a);
        int id_b = seed_dag.find_val(chosen_e.b);
        if (id_a < 0 || id_b < 0) continue;
        bool u_is_t = ctx.target_to_idx.count(chosen_e.val) > 0;
        seed_dag.nodes.push_back(DagNode{chosen_e.val, id_a, id_b, chosen_e.op, false, u_is_t});
        uint64_t brk = broken;
        if (u_is_t) {
            int ti = ctx.target_to_idx.at(chosen_e.val);
            if (ti < 64) brk &= ~(uint64_t{1} << ti);
        }

        if (brk == 0) {
            seed_dag.prune_dead();
            if (seed_dag.covers_all_targets(ctx.pz) && dag_val_hash(seed_dag) != orig_hash) {
                out_cand = std::move(seed_dag);
                return true;
            }
            continue;
        }

        std::vector<uint64_t> seed_vals = seed_dag.all_values();
        std::sort(seed_vals.begin(), seed_vals.end());
        seed_vals.erase(std::unique(seed_vals.begin(), seed_vals.end()), seed_vals.end());

        const int max_new = cur.num_ops() - seed_dag.num_ops() + slack;
        if (max_new < std::popcount(brk)) continue;

        std::vector<ChainStep> repair_steps;
        double rjit = (rng.next_double() < 0.5) ? 0.30 : 0.0;
        if (mini_beam_complete(ctx, hk, seed_vals, brk, max_new, beam_w, sc, rng, repair_steps, 32, rjit) &&
            append_steps_to_dag(ctx.pz, seed_dag, repair_steps, out_cand) &&
            dag_val_hash(out_cand) != orig_hash) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// Move 2: Node-Pair Merge / Shared-Hub Injection (targets OR internal nodes!)
// ============================================================================

inline bool is_ancestor_in_dag(const SsaDag& dag, int anc, int desc) {
    if (anc == desc) return true;
    if (anc > desc) return false;
    const int N = static_cast<int>(dag.nodes.size());
    std::vector<uint8_t> vis(static_cast<size_t>(N), 0);
    vis[desc] = 1;
    for (int i = desc; i > anc; --i) {
        if (!vis[i] || dag.nodes[i].is_start) continue;
        if (dag.nodes[i].a >= 0) vis[dag.nodes[i].a] = 1;
        if (dag.nodes[i].b >= 0) vis[dag.nodes[i].b] = 1;
    }
    return vis[anc] != 0;
}

// Find a tight sub-plan synthesizing BOTH vx and vy from base_sorted via shared hub h!
inline bool find_shared_hub_plan(uint64_t vx,
                                 uint64_t vy,
                                 const std::vector<uint64_t>& base_sorted,
                                 uint64_t vlim,
                                 int max_ops,
                                 HeurScratch& sc,
                                 Rng& rng,
                                 std::vector<ChainStep>& best_plan,
                                 const std::unordered_set<uint64_t>* forbid_vals = nullptr) {
    best_plan.clear();
    int best_len = max_ops + 1;

    sc.live_map.clear(base_sorted.size() + 8);
    for (size_t i = 0; i < base_sorted.size(); ++i) {
        sc.live_map.insert_if_absent(base_sorted[i], static_cast<int32_t>(i));
    }
    if (forbid_vals) {
        for (uint64_t fv : *forbid_vals) {
            if (fv != vx && fv != vy) sc.live_map.insert_if_absent(fv, -2);
        }
    }
    sc.d1.build(base_sorted, vlim, &sc.live_map);

    auto record_plan = [&](const std::vector<ChainStep>& plan) {
        if (forbid_vals) {
            bool all_old = true;
            for (const auto& s : plan) {
                if (s.val != vx && s.val != vy && !forbid_vals->count(s.val)) {
                    all_old = false;
                    break;
                }
            }
            if (all_old && plan.size() >= 3) return;
        }
        int len = static_cast<int>(plan.size());
        if (len < best_len || (len == best_len && rng.next_double() < 0.45)) {
            best_len = len;
            best_plan = plan;
        }
    };

    // Build B1(vx, base) and B1(vy, base)
    std::vector<B1Entry> b1x, b1y;
    build_b1(vx, base_sorted, vlim, b1x);
    build_b1(vy, base_sorted, vlim, b1y);

    // Map u -> index in b1x
    sc.b1_tmask_lo.clear(b1x.size() + 32);
    for (int i = 0; i < static_cast<int>(b1x.size()); ++i) {
        sc.b1_tmask_lo.insert_if_absent(b1x[i].u, i);
    }

    auto mk_b1_step = [](uint64_t T, const B1Entry& be) -> ChainStep {
        uint64_t lhs = be.self_op ? be.u : (be.u_is_lhs ? be.u : be.s);
        uint64_t rhs = be.self_op ? be.u : (be.u_is_lhs ? be.s : be.u);
        return ChainStep{T, lhs, rhs, be.op};
    };

    // (2a) Exact B1(vx) cap B1(vy): single hub h makes BOTH vx and vy 1-op!
    for (const auto& by : b1y) {
        int32_t xi = sc.b1_tmask_lo.find(by.u);
        if (xi < 0) continue;
        const auto& bx = b1x[static_cast<size_t>(xi)];
        const uint64_t h = by.u;
        // 3 ops total if h in D1(base)!
        int32_t d1i = sc.d1.find(h);
        if (d1i >= 0 && 3 <= best_len) {
            const auto& e = sc.d1.entries[static_cast<size_t>(d1i)];
            record_plan({ChainStep{e.val, e.a, e.b, e.op}, mk_b1_step(vx, bx), mk_b1_step(vy, by)});
        } else if (4 <= best_len) {
            // 4 ops total if h is 2-op from base!
            std::vector<TargetChain> hc;
            find_chains_2op(h, base_sorted, sc.d1, vlim, hc, 1);
            if (!hc.empty()) {
                record_plan({hc[0].steps[0], hc[0].steps[1], mk_b1_step(vx, bx), mk_b1_step(vy, by)});
            }
        }
    }

    // (2b) Exact shared hub h in D1(base) where vx is 1-op from h and vy is 2-op from base+h (4 ops!)
    //      or symmetric (vy 1-op from h, vx 2-op from base+h)
    auto try_hub_h = [&](const D1Entry& he) {
        if (best_len <= 3) return;
        std::vector<uint64_t> ext = base_sorted;
        auto it = std::lower_bound(ext.begin(), ext.end(), he.val);
        if (it == ext.end() || *it != he.val) ext.insert(it, he.val);

        // Build mini D1(ext) or check 1-op / 2-op from ext
        // Fast check: we only need new pairs involving he.val!
        auto finish_one = [&](uint64_t T, std::vector<ChainStep>& out_c, int cap) -> bool {
            // 1-op from ext (already know if in base D1 or involving he.val)
            int32_t bi = sc.d1.find(T);
            if (bi >= 0) {
                const auto& e = sc.d1.entries[static_cast<size_t>(bi)];
                out_c = {ChainStep{e.val, e.a, e.b, e.op}};
                return true;
            }
            for (uint64_t s : ext) {
                uint64_t w = 0;
                for (Op op : {Op::Add, Op::Sub, Op::Mul, Op::Div}) {
                    if (eval_op(op, he.val, s, vlim, w) && w == T) {
                        out_c = {ChainStep{T, he.val, s, op}};
                        return true;
                    }
                    if (s != he.val && (op == Op::Sub || op == Op::Div) &&
                        eval_op(op, s, he.val, vlim, w) && w == T) {
                        out_c = {ChainStep{T, s, he.val, op}};
                        return true;
                    }
                }
            }
            if (cap < 2) return false;
            // 2-op using he.val -> w -> T: check B1(T, ext) against {he.val op s}
            std::vector<B1Entry> bt;
            build_b1(T, ext, vlim, bt);
            std::unordered_set<uint64_t> bt_u;
            bt_u.reserve(bt.size() * 2 + 8);
            for (const auto& b : bt) bt_u.insert(b.u);
            for (uint64_t s : ext) {
                for (Op op : {Op::Add, Op::Sub, Op::Mul, Op::Div}) {
                    auto check_pair = [&](uint64_t lhs, uint64_t rhs) -> bool {
                        uint64_t w = 0;
                        if (!eval_op(op, lhs, rhs, vlim, w)) return false;
                        if (bt_u.count(w)) {
                            for (const auto& b : bt) {
                                if (b.u == w) {
                                    out_c = {ChainStep{w, lhs, rhs, op}, mk_b1_step(T, b)};
                                    return true;
                                }
                            }
                        }
                        return false;
                    };
                    if (check_pair(he.val, s)) return true;
                    if (s != he.val && (op == Op::Sub || op == Op::Div) && check_pair(s, he.val)) return true;
                }
            }
            return false;
        };

        std::vector<ChainStep> cx, cy;
        if (!finish_one(vx, cx, std::min(2, best_len - 2))) return;
        int rem_cap = best_len - 1 - static_cast<int>(cx.size());
        if (rem_cap < 1) return;
        if (!finish_one(vy, cy, std::min(2, rem_cap))) return;

        std::vector<ChainStep> plan;
        plan.push_back(ChainStep{he.val, he.a, he.b, he.op});
        for (const auto& s : cx) plan.push_back(s);
        for (const auto& s : cy) plan.push_back(s);
        if (static_cast<int>(plan.size()) <= best_len) record_plan(plan);
    };

    // Test every h in D1(base) that hits B1(vx) or B1(vy)!
    {
        int tested = 0;
        for (const auto& bx : b1x) {
            int32_t di = sc.d1.find(bx.u);
            if (di >= 0) {
                try_hub_h(sc.d1.entries[static_cast<size_t>(di)]);
                if (++tested >= 12) break;
            }
        }
        tested = 0;
        for (const auto& by : b1y) {
            int32_t di = sc.d1.find(by.u);
            if (di >= 0) {
                try_hub_h(sc.d1.entries[static_cast<size_t>(di)]);
                if (++tested >= 12) break;
            }
        }
    }

    // (2c) Algebraic GCD shared-factor hub: g = gcd(vx +/- s1, vy +/- s2) for small s1, s2 in {0} U base
    if (best_len > 4) {
        std::vector<uint64_t> offs = {0};
        for (size_t i = 0; i < std::min<size_t>(base_sorted.size(), 12); ++i) {
            offs.push_back(base_sorted[i]);
        }
        int gcd_hits = 0;
        for (uint64_t s1 : offs) {
            for (int sg1 : {-1, 1}) {
                if (s1 == 0 && sg1 == 1) continue;
                uint64_t ax = (sg1 < 0) ? (vx > s1 ? vx - s1 : 0) : (vx <= vlim - s1 ? vx + s1 : 0);
                if (ax < 4) continue;
                for (uint64_t s2 : offs) {
                    for (int sg2 : {-1, 1}) {
                        if (s2 == 0 && sg2 == 1) continue;
                        uint64_t ay = (sg2 < 0) ? (vy > s2 ? vy - s2 : 0) : (vy <= vlim - s2 ? vy + s2 : 0);
                        if (ay < 4) continue;
                        uint64_t g = std::gcd(ax, ay);
                        if (g < 8) continue;
                        int32_t di = sc.d1.find(g);
                        if (di >= 0) {
                            try_hub_h(sc.d1.entries[static_cast<size_t>(di)]);
                            if (++gcd_hits >= 8) break;
                        }
                    }
                    if (gcd_hits >= 8) break;
                }
                if (gcd_hits >= 8) break;
            }
            if (gcd_hits >= 8) break;
        }
    }

    // (2d) Difference hub: build vx in <=3 ops, then build vy from base U chain(vx) (using |vx-vy| etc.)!
    {
        auto try_seq = [&](uint64_t v_first, uint64_t v_second) {
            std::vector<TargetChain> c1;
            TargetChain t1;
            if (find_chain_1op(v_first, sc.d1, t1)) c1.push_back(t1);
            if (c1.empty()) find_chains_2op(v_first, base_sorted, sc.d1, vlim, c1, 3);
            if (c1.empty() && best_len >= 4) find_chains_3op(v_first, base_sorted, sc.d1, vlim, c1, 2);

            for (const auto& ch1 : c1) {
                if (ch1.length + 1 > best_len) continue;
                std::vector<uint64_t> ext = base_sorted;
                for (int k = 0; k < ch1.length; ++k) {
                    auto it = std::lower_bound(ext.begin(), ext.end(), ch1.steps[k].val);
                    if (it == ext.end() || *it != ch1.steps[k].val) ext.insert(it, ch1.steps[k].val);
                }
                D1Table d1_ext;
                GenU64Map lmap(ext.size() * 4 + 16);
                for (size_t i = 0; i < ext.size(); ++i) lmap.insert_if_absent(ext[i], static_cast<int32_t>(i));
                d1_ext.build(ext, vlim, &lmap);

                std::vector<TargetChain> c2;
                TargetChain t2;
                if (find_chain_1op(v_second, d1_ext, t2)) c2.push_back(t2);
                if (c2.empty() && ch1.length + 2 <= best_len) {
                    find_chains_2op(v_second, ext, d1_ext, vlim, c2, 2);
                }
                if (c2.empty() && ch1.length + 3 <= best_len) {
                    find_chains_3op(v_second, ext, d1_ext, vlim, c2, 1);
                }
                for (const auto& ch2 : c2) {
                    if (ch1.length + ch2.length <= best_len) {
                        std::vector<ChainStep> plan;
                        for (int k = 0; k < ch1.length; ++k) plan.push_back(ch1.steps[k]);
                        for (int k = 0; k < ch2.length; ++k) plan.push_back(ch2.steps[k]);
                        record_plan(plan);
                    }
                }
            }
        };
        try_seq(vx, vy);
        try_seq(vy, vx);
    }

    return !best_plan.empty();
}

inline bool propose_pair_hub_merge(const PuzzleHeurCtx& ctx,
                                   const SsaDag& cur,
                                   int slack,
                                   HeurScratch& sc,
                                   Rng& rng,
                                   SsaDag& out_cand) {
    const int N = static_cast<int>(cur.nodes.size());
    std::vector<int> cands;
    for (int i = 0; i < N; ++i) {
        if (!cur.nodes[i].is_start) cands.push_back(i);
    }
    if (cands.size() < 2) return false;

    // Pick pair (x, y) such that neither is an ancestor of the other
    int x = -1, y = -1;
    for (int tries = 0; tries < 12; ++tries) {
        int a = cands[rng.next_int(static_cast<int>(cands.size()))];
        int b = cands[rng.next_int(static_cast<int>(cands.size()))];
        if (a == b) continue;
        if (!is_ancestor_in_dag(cur, a, b) && !is_ancestor_in_dag(cur, b, a)) {
            x = a;
            y = b;
            break;
        }
    }
    if (x < 0 || y < 0) return false;

    // Identify strict downstream descendants of {x, y}
    std::vector<uint8_t> is_down(static_cast<size_t>(N), 0);
    for (int i = std::min(x, y) + 1; i < N; ++i) {
        if (cur.nodes[i].is_start) continue;
        int pa = cur.nodes[i].a, pb = cur.nodes[i].b;
        if (pa == x || pa == y || pb == x || pb == y || is_down[pa] || is_down[pb]) {
            is_down[i] = 1;
        }
    }

    // Identify nodes needed by targets outside {x, y} or by downstream inputs NOT going through {x, y}
    std::vector<uint8_t> keep_base(static_cast<size_t>(N), 0);
    for (int i = N - 1; i >= 0; --i) {
        if (cur.nodes[i].is_start) {
            keep_base[i] = 1;
            continue;
        }
        if (i == x || i == y) continue;
        if (is_down[i]) {
            int pa = cur.nodes[i].a, pb = cur.nodes[i].b;
            if (pa >= 0 && !is_down[pa] && pa != x && pa != y) keep_base[pa] = 1;
            if (pb >= 0 && !is_down[pb] && pb != x && pb != y) keep_base[pb] = 1;
            continue;
        }
        if (cur.nodes[i].is_target) keep_base[i] = 1;
        if (keep_base[i]) {
            if (cur.nodes[i].a >= 0) keep_base[cur.nodes[i].a] = 1;
            if (cur.nodes[i].b >= 0) keep_base[cur.nodes[i].b] = 1;
        }
    }

    // Count how many non-start nodes were ripped (the exclusive cone of {x, y})
    int ripped_ops = 0;
    std::vector<uint64_t> base_vals;
    std::unordered_set<uint64_t> old_excl;
    SsaDag base_dag;
    std::vector<int> old_to_new(static_cast<size_t>(N), -1);
    for (int i = 0; i < N; ++i) {
        if (keep_base[i]) {
            old_to_new[i] = static_cast<int>(base_dag.nodes.size());
            DagNode nd = cur.nodes[i];
            if (!nd.is_start) {
                nd.a = old_to_new[nd.a];
                nd.b = old_to_new[nd.b];
            }
            base_dag.nodes.push_back(nd);
            base_vals.push_back(nd.val);
        } else if (!is_down[i] && !cur.nodes[i].is_start) {
            ++ripped_ops;
            old_excl.insert(cur.nodes[i].val);
        }
    }
    if (ripped_ops < 2) return false;

    std::sort(base_vals.begin(), base_vals.end());
    base_vals.erase(std::unique(base_vals.begin(), base_vals.end()), base_vals.end());

    const uint64_t vx = cur.nodes[x].val;
    const uint64_t vy = cur.nodes[y].val;
    int max_plan_ops = std::min(7, ripped_ops + slack);

    const bool use_forbid = (rng.next_double() < 0.78);
    std::vector<ChainStep> plan;
    if (!find_shared_hub_plan(vx, vy, base_vals, ctx.vlim, max_plan_ops, sc, rng, plan,
                              use_forbid ? &old_excl : nullptr)) {
        return false;
    }

    // Reconstruct full DAG: base_dag + plan + downstream nodes!
    std::unordered_set<uint64_t> tset(ctx.pz.targets.begin(), ctx.pz.targets.end());
    std::unordered_map<uint64_t, int> v2id;
    v2id.reserve(static_cast<size_t>(N) * 2 + 16);
    for (int i = 0; i < static_cast<int>(base_dag.nodes.size()); ++i) {
        v2id[base_dag.nodes[i].val] = i;
    }
    for (const auto& s : plan) {
        if (v2id.find(s.val) != v2id.end()) continue;
        auto ita = v2id.find(s.a);
        auto itb = v2id.find(s.b);
        if (ita == v2id.end() || itb == v2id.end()) return false;
        uint64_t chk = 0;
        if (!eval_op(s.op, s.a, s.b, ctx.vlim, chk) || chk != s.val) return false;
        int id = static_cast<int>(base_dag.nodes.size());
        v2id[s.val] = id;
        base_dag.nodes.push_back(DagNode{s.val, ita->second, itb->second, s.op, false, tset.count(s.val) > 0});
    }
    if (v2id.find(vx) == v2id.end() || v2id.find(vy) == v2id.end()) return false;

    for (int i = 0; i < N; ++i) {
        if (!is_down[i]) continue;
        uint64_t v = cur.nodes[i].val;
        if (v2id.find(v) != v2id.end()) continue;
        auto ita = v2id.find(cur.nodes[cur.nodes[i].a].val);
        auto itb = v2id.find(cur.nodes[cur.nodes[i].b].val);
        if (ita == v2id.end() || itb == v2id.end()) return false;
        int id = static_cast<int>(base_dag.nodes.size());
        v2id[v] = id;
        base_dag.nodes.push_back(DagNode{v, ita->second, itb->second, cur.nodes[i].op, false, tset.count(v) > 0});
    }

    base_dag.prune_dead();
    if (!base_dag.covers_all_targets(ctx.pz)) return false;
    if (dag_val_hash(base_dag) == dag_val_hash(cur)) return false;
    out_cand = std::move(base_dag);
    return true;
}

// ============================================================================
// Move 3: Multi-Target Subset Rip-Out (k in {1..4}) + Joint Mini-Beam Re-Synth
// ============================================================================

inline bool propose_multi_target_rip(const PuzzleHeurCtx& ctx,
                                     const SsaDag& cur,
                                     int slack,
                                     int beam_w,
                                     HeurScratch& sc,
                                     Rng& rng,
                                     SsaDag& out_cand) {
    std::vector<int> t_nodes;
    for (int i = 0; i < static_cast<int>(cur.nodes.size()); ++i) {
        if (cur.nodes[i].is_target && !cur.nodes[i].is_start) t_nodes.push_back(i);
    }
    if (t_nodes.empty()) return false;

    // Choose k in {1, 2, 3, 4}
    int r = rng.next_int(100);
    int k = (r < 25) ? 1 : (r < 65 ? 2 : (r < 90 ? 3 : 4));
    k = std::min<int>(k, static_cast<int>(t_nodes.size()));

    // Pick k targets (50% value-proximity cluster, 50% random)
    std::vector<int> chosen;
    int first_t = t_nodes[rng.next_int(static_cast<int>(t_nodes.size()))];
    chosen.push_back(first_t);
    if (k > 1) {
        if (rng.next_double() < 0.50) {
            uint64_t v0 = cur.nodes[first_t].val;
            std::vector<int> others;
            for (int tn : t_nodes) if (tn != first_t) others.push_back(tn);
            std::sort(others.begin(), others.end(), [&](int a, int b) {
                return abs_diff(cur.nodes[a].val, v0) < abs_diff(cur.nodes[b].val, v0);
            });
            for (int i = 0; i < k - 1 && i < static_cast<int>(others.size()); ++i) {
                chosen.push_back(others[i]);
            }
        } else {
            while (static_cast<int>(chosen.size()) < k) {
                int tn = t_nodes[rng.next_int(static_cast<int>(t_nodes.size()))];
                if (std::find(chosen.begin(), chosen.end(), tn) == chosen.end()) chosen.push_back(tn);
            }
        }
    }

    // Keep all OTHER targets and their ancestors; anything not needed by other targets is ripped!
    const int N = static_cast<int>(cur.nodes.size());
    std::vector<uint8_t> is_ripped_t(static_cast<size_t>(N), 0);
    for (int tn : chosen) is_ripped_t[tn] = 1;

    std::vector<uint8_t> keep_mask(static_cast<size_t>(N), 0);
    for (int i = N - 1; i >= 0; --i) {
        if (cur.nodes[i].is_start) keep_mask[i] = 1;
        if (cur.nodes[i].is_target && !is_ripped_t[i]) keep_mask[i] = 1;
        if (keep_mask[i] && !cur.nodes[i].is_start) {
            keep_mask[cur.nodes[i].a] = 1;
            keep_mask[cur.nodes[i].b] = 1;
        }
    }

    SsaDag keep;
    std::vector<int> remap(static_cast<size_t>(N), -1);
    for (int i = 0; i < N; ++i) {
        if (!keep_mask[i]) continue;
        remap[i] = static_cast<int>(keep.nodes.size());
        DagNode nd = cur.nodes[i];
        if (!nd.is_start) {
            nd.a = remap[nd.a];
            nd.b = remap[nd.b];
        }
        keep.nodes.push_back(nd);
    }

    uint64_t broken = missing_target_mask(ctx, keep);
    if (broken == 0) {
        out_cand = std::move(keep);
        return true;
    }

    std::vector<uint64_t> keep_vals = keep.all_values();
    std::sort(keep_vals.begin(), keep_vals.end());
    keep_vals.erase(std::unique(keep_vals.begin(), keep_vals.end()), keep_vals.end());

    const int max_new = cur.num_ops() - keep.num_ops() + slack;
    if (max_new < std::popcount(broken)) return false;

    HeurKind hk = static_cast<HeurKind>(rng.next_int(3));
    double rjit = (rng.next_double() < 0.65) ? (0.35 + 0.35 * rng.next_double()) : 0.0;
    std::vector<ChainStep> steps;
    if (!mini_beam_complete(ctx, hk, keep_vals, broken, max_new, beam_w, sc, rng, steps, 32, rjit)) {
        return false;
    }
    if (!append_steps_to_dag(ctx.pz, keep, steps, out_cand)) return false;
    return dag_val_hash(out_cand) != dag_val_hash(cur);
}

// ============================================================================
// Move 4: Exact Cross-Recipe Compaction + 2-for-1 Internal Node Substitution
// ============================================================================

inline bool propose_compact_2for1(const PuzzleHeurCtx& ctx,
                                  const SsaDag& cur,
                                  HeurScratch& sc,
                                  Rng& rng,
                                  SsaDag& out_cand,
                                  int max_pairs = 24) {
    // First try single-node cross-recipe elimination
    SsaDag tmp = cur;
    if (compact_ssa_dag_cross_recipes(ctx.pz, tmp) && tmp.num_ops() < cur.num_ops()) {
        out_cand = std::move(tmp);
        return true;
    }

    // Collect non-start, non-target internal nodes
    std::vector<int> internals;
    for (int i = 0; i < static_cast<int>(cur.nodes.size()); ++i) {
        if (!cur.nodes[i].is_start && !cur.nodes[i].is_target) internals.push_back(i);
    }
    if (internals.size() < 2) return false;

    auto fo = cur.compute_fanout();
    const int N = static_cast<int>(cur.nodes.size());

    // Build topologically related pairs (parent-child edges & co-parents of same consumer) first!
    std::vector<std::pair<int, int>> rel_pairs;
    rel_pairs.reserve(static_cast<size_t>(N) * 2);
    auto is_int = [&](int idx) { return idx >= 0 && !cur.nodes[idx].is_start && !cur.nodes[idx].is_target; };
    for (int i = 0; i < N; ++i) {
        if (cur.nodes[i].is_start) continue;
        int pa = cur.nodes[i].a, pb = cur.nodes[i].b;
        if (is_int(i) && is_int(pa) && pa != i) rel_pairs.push_back({pa, i});
        if (is_int(i) && is_int(pb) && pb != i && pb != pa) rel_pairs.push_back({pb, i});
        if (is_int(pa) && is_int(pb) && pa != pb) rel_pairs.push_back({pa, pb});
    }

    const int n_rel = static_cast<int>(rel_pairs.size());
    for (int p = 0; p < max_pairs; ++p) {
        int u1 = -1, u2 = -1;
        if (n_rel > 0 && p < (max_pairs * 3) / 4) {
            auto pr = rel_pairs[rng.next_int(n_rel)];
            u1 = pr.first;
            u2 = pr.second;
        } else {
            u1 = internals[rng.next_int(static_cast<int>(internals.size()))];
            u2 = internals[rng.next_int(static_cast<int>(internals.size()))];
        }
        if (u1 == u2) continue;
        if (fo[u1] > 4 && fo[u2] > 4) continue;

        // Collect all values except u1 and u2, and find nodes directly depending on u1 or u2
        std::vector<uint64_t> sub_vals;
        sub_vals.reserve(static_cast<size_t>(N - 2));
        std::vector<uint64_t> dep_vals;
        for (int i = 0; i < N; ++i) {
            if (i == u1 || i == u2) continue;
            sub_vals.push_back(cur.nodes[i].val);
            if (!cur.nodes[i].is_start &&
                (cur.nodes[i].a == u1 || cur.nodes[i].b == u1 ||
                 cur.nodes[i].a == u2 || cur.nodes[i].b == u2)) {
                dep_vals.push_back(cur.nodes[i].val);
            }
        }
        if (dep_vals.empty()) continue;

        std::sort(sub_vals.begin(), sub_vals.end());
        sub_vals.erase(std::unique(sub_vals.begin(), sub_vals.end()), sub_vals.end());

        sc.live_map.clear(sub_vals.size() + 8);
        for (size_t i = 0; i < sub_vals.size(); ++i) {
            sc.live_map.insert_if_absent(sub_vals[i], static_cast<int32_t>(i));
        }
        sc.d1.build(sub_vals, ctx.vlim, &sc.live_map);

        // Quick B1 filter: w in D1(sub_vals) must lie in B1(d_val, sub_vals) for a broken consumer!
        // Specifically, pick the first broken consumer d0 (it MUST be produced in 1 op from sub_vals U {w}!)
        build_b1(dep_vals[0], sub_vals, ctx.vlim, sc.tmp_b1);
        for (const auto& be : sc.tmp_b1) {
            if (sc.d1.find(be.u) < 0) continue;
            std::vector<uint64_t> trial = sub_vals;
            trial.push_back(be.u);
            SsaDag cand;
            if (value_set_to_ssa_dag(ctx.pz, trial, cand) && cand.num_ops() < cur.num_ops()) {
                out_cand = std::move(cand);
                return true;
            }
        }
    }
    return false;
}

// Fast cold seed builder (time-capped so SA spends >= 90% of budget on trunk-mutating moves!)
inline bool build_fast_cold_seed(const PuzzleHeurCtx& ctx,
                                 double max_seed_sec,
                                 HeurScratch& sc,
                                 Rng& rng,
                                 SsaDag& out_dag) {
    const auto ts0 = Clock::now();
    int best_ops = 1000000;
    bool ok = false;
    std::vector<ChainStep> steps;
    const int cap = std::max(220, ctx.K * 14);

    for (int g = 0; g < 4; ++g) {
        for (HeurKind hk : {HeurKind::H_RESID, HeurKind::H_HCUB_COLD, HeurKind::H_CONE}) {
            if (ok && elapsed_sec(ts0) >= max_seed_sec) return true;
            if (fast_greedy_complete(ctx, hk, ctx.start_sorted, ctx.initial_tmask,
                                     ok ? best_ops - 1 : cap, sc, rng, steps, g * 0.25)) {
                SsaDag base;
                std::unordered_set<uint64_t> tset(ctx.pz.targets.begin(), ctx.pz.targets.end());
                for (uint64_t sv : ctx.start_sorted) {
                    base.nodes.push_back(DagNode{sv, -1, -1, Op::Add, true, tset.count(sv) > 0});
                }
                SsaDag cand;
                if (append_steps_to_dag(ctx.pz, base, steps, cand)) {
                    compact_ssa_dag_cross_recipes(ctx.pz, cand);
                    if (cand.num_ops() < best_ops) {
                        best_ops = cand.num_ops();
                        out_dag = std::move(cand);
                        ok = true;
                    }
                }
            }
        }
    }
    if (!ok && guaranteed_cold_fallback(ctx, steps)) {
        SsaDag base;
        std::unordered_set<uint64_t> tset(ctx.pz.targets.begin(), ctx.pz.targets.end());
        for (uint64_t sv : ctx.start_sorted) {
            base.nodes.push_back(DagNode{sv, -1, -1, Op::Add, true, tset.count(sv) > 0});
        }
        SsaDag cand;
        if (append_steps_to_dag(ctx.pz, base, steps, cand)) {
            compact_ssa_dag_cross_recipes(ctx.pz, cand);
            out_dag = std::move(cand);
            ok = true;
        }
    }
    return ok;
}

}  // namespace detail_sa

inline SaResult run_sa_trunk_slp(const PuzzleHeurCtx& ctx, const SaConfig& cfg) {
    using namespace detail_sa;
    const auto t0 = Clock::now();
    SaResult res;
    Rng rng(cfg.seed);
    HeurScratch sc;

    // 1. Initialize DAG (Warm from head JSON or Cold from fast greedy seed)
    SsaDag cur;
    if (cfg.warm_start) {
        if (!program_json_to_ssa_dag(ctx.pz, cfg.init_program_json, cur)) {
            res.elapsed_s = elapsed_sec(t0);
            return res;
        }
    } else {
        if (!build_fast_cold_seed(ctx, std::min(1.5, cfg.time_limit_sec * 0.15), sc, rng, cur)) {
            res.elapsed_s = elapsed_sec(t0);
            return res;
        }
    }

    auto init_sp = schedule_and_verify_dag(ctx.pz, cur, false, cfg.seed);
    if (!init_sp.valid) {
        res.elapsed_s = elapsed_sec(t0);
        return res;
    }

    res.valid = true;
    res.init_ops = init_sp.ops;
    res.best_ops = init_sp.ops;
    res.peak_live = init_sp.peak_live;
    res.best_json = init_sp.json;
    res.best_dag = cur;

    int cur_peak = 0;
    double cur_E = dag_energy(ctx.pz, cur, cur_peak);

    // Multi-cycle reheated Metropolis SA schedule
    const int n_cycles = std::max(3, std::min(12, static_cast<int>(cfg.time_limit_sec / 10.0) + 1));
    const double cycle_sec = cfg.time_limit_sec / static_cast<double>(n_cycles);
    bool had_uphill_since_best = false;

    for (int cyc = 0; cyc < n_cycles && elapsed_sec(t0) < cfg.time_limit_sec; ++cyc) {
        if (cyc > 0 && rng.next_double() < 0.60) {
            cur = res.best_dag;
            cur_E = dag_energy(ctx.pz, cur, cur_peak);
            had_uphill_since_best = false;
        }

        const double cyc_t0 = elapsed_sec(t0);
        while (elapsed_sec(t0) < cfg.time_limit_sec) {
            double cyc_frac = (elapsed_sec(t0) - cyc_t0) / std::max(0.5, cycle_sec);
            if (cyc_frac >= 1.0) break;

            const double T = cfg.t_start * std::pow(cfg.t_end / cfg.t_start, cyc_frac);
            const int slack = (T > 0.6) ? 4 : ((T > 0.25) ? 3 : 2);

            // Pick move: 0:trunk_swap (40%), 1:pair_hub (25%), 2:multi_rip (25%), 3:compact_2for1 (10%)
            int roll = rng.next_int(100);
            int mv = (roll < 40) ? 0 : (roll < 65 ? 1 : (roll < 90 ? 2 : 3));

            ++res.total_steps;
            ++res.moves[mv].proposals;

            SsaDag cand;
            bool ok = false;
            if (mv == 0) {
                ok = propose_trunk_swap(ctx, cur, slack, cfg.repair_beam_w, sc, rng, cand);
            } else if (mv == 1) {
                ok = propose_pair_hub_merge(ctx, cur, slack, sc, rng, cand);
            } else if (mv == 2) {
                ok = propose_multi_target_rip(ctx, cur, slack, cfg.repair_beam_w, sc, rng, cand);
            } else {
                ok = propose_compact_2for1(ctx, cur, sc, rng, cand, 24);
            }

            if (!ok) continue;
            ++res.moves[mv].valid;

            int cand_peak = 0;
            double cand_E = dag_energy(ctx.pz, cand, cand_peak);
            double dE = cand_E - cur_E;
            const bool is_uphill = (cand.num_ops() > cur.num_ops());

            bool accept = false;
            if (dE <= 0.0) {
                accept = true;
            } else if (cand.num_ops() <= res.best_ops + 5 && rng.next_double() < std::exp(-dE / T)) {
                accept = true;
            }

            if (!accept) continue;

            cur = std::move(cand);
            cur_E = cand_E;
            (void)cand_peak;
            ++res.total_accepted;
            ++res.moves[mv].accepted;
            if (is_uphill) {
                ++res.total_uphill;
                ++res.moves[mv].uphill;
                had_uphill_since_best = true;
            }

            // If we beat or matched best_ops, try immediate cross-recipe compaction and strictly verify!
            if (cur.num_ops() <= res.best_ops) {
                SsaDag polished = cur;
                compact_ssa_dag_cross_recipes(ctx.pz, polished);
                if (polished.num_ops() < res.best_ops) {
                    auto sp = schedule_and_verify_dag(ctx.pz, polished, false, rng.next_u64());
                    if (sp.valid && sp.ops < res.best_ops) {
                        int saved = res.best_ops - sp.ops;
                        res.best_ops = sp.ops;
                        res.peak_live = sp.peak_live;
                        res.best_json = std::move(sp.json);
                        res.best_dag = polished;
                        res.time_to_best_s = elapsed_sec(t0);
                        ++res.moves[mv].best_impr;
                        res.moves[mv].ops_saved += saved;
                        if (had_uphill_since_best) ++res.uphill_cascades;
                        had_uphill_since_best = false;
                        // Keep compacted DAG as current state too!
                        cur = std::move(polished);
                        cur_E = dag_energy(ctx.pz, cur, cur_peak);
                    }
                }
            }
        }
    }

    // Final thorough compaction + 2-for-1 sweep + thorough register scheduling on best DAG
    {
        SsaDag polished = res.best_dag;
        compact_ssa_dag_cross_recipes(ctx.pz, polished);
        SsaDag c2;
        if (propose_compact_2for1(ctx, polished, sc, rng, c2, 80) && c2.num_ops() < polished.num_ops()) {
            polished = std::move(c2);
        }
        auto sp = schedule_and_verify_dag(ctx.pz, polished, true, cfg.seed ^ 0x11223344ULL);
        if (sp.valid && (sp.ops < res.best_ops || (sp.ops == res.best_ops && sp.peak_live < res.peak_live))) {
            res.best_ops = sp.ops;
            res.peak_live = sp.peak_live;
            res.best_json = std::move(sp.json);
            res.best_dag = std::move(polished);
        }
    }

    res.elapsed_s = elapsed_sec(t0);
    return res;
}

}  // namespace lab_c
