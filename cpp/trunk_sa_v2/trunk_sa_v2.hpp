#pragma once

// Stage 2: High-Throughput Incremental Whole-DAG Trunk-Mutating SA (`trunk_sa_v2.hpp`).
// Uses OverlayD1 (zero O(|L|^2) D1 rebuilds during multi-step repair) + 4 high-impact structural moves:
//   Move 0 (trunk_swap):              Internal fo>=2 hub mutation (sqrt(T)/B/3/quotient biased) + ripple repair.
//   Move 1 (mega_hub_ruin_recreate):  k = 3..K/2 mega-hub destruction + alternative shared hub & diff-web synthesis.
//   Move 2 (pair_hub_tdiff):          2-3 node shared-hub merge (B1 cap B1 / bilinear m / GCD) + target_diff_chain.
//   Move 3 (compact_2for1):           Fast topological cross-recipe compaction + 2-for-1 internal substitution.

#include "cold_init.hpp"
#include "common.hpp"
#include "repair_engine.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tsa2 {

struct MoveStats {
    uint64_t proposals = 0;
    uint64_t valid = 0;
    uint64_t accepted = 0;
    uint64_t uphill = 0;
    uint64_t best_impr = 0;
    int64_t ops_saved = 0;
};

struct TrunkSaConfig {
    bool warm_start = false;
    std::string init_program_json;
    double time_limit_sec = 120.0;
    double stage1_frac = 0.16;      // fraction of budget for Stage 1 multi-seed cold init
    double t_start = 1.85;
    double t_end = 0.06;
    uint64_t seed = 20270001ULL;
};

struct TrunkSaResult {
    bool valid = false;
    int init_ops = -1;
    int stage1_seed1_ops = -1;
    int stage1_seed2_ops = -1;
    int stage1_seed3_ops = -1;
    int stage1_best_ops = -1;
    std::string stage1_best_src;
    int best_ops = -1;
    int peak_live = 0;
    std::string best_json;
    SsaDag best_dag;
    uint64_t total_steps = 0;
    uint64_t total_accepted = 0;
    uint64_t total_uphill = 0;
    uint64_t uphill_cascades = 0;
    std::array<MoveStats, 4> moves{};  // 0:trunk_swap, 1:mega_hub_rr, 2:pair_tdiff, 3:compact_2for1
    double stage1_elapsed_s = 0.0;
    double elapsed_s = 0.0;
    double time_to_best_s = 0.0;
};

namespace detail_tsa2 {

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
    double e = static_cast<double>(dag.num_ops()) - 0.015 * avg_trunk_fanout(dag);
    if (out_peak > pz.registers) {
        e += 3.5 * static_cast<double>(out_peak - pz.registers);
    }
    return e;
}

inline uint64_t missing_target_mask(const PuzzleCtx& ctx, const SsaDag& dag) {
    uint64_t mask = 0;
    for (int ti = 0; ti < ctx.K && ti < 64; ++ti) {
        if (dag.find_val(ctx.pz.targets[ti]) < 0) mask |= (uint64_t{1} << ti);
    }
    return mask;
}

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

// Compute for every node i the 64-bit mask of targets that depend on node i (directly or transitively).
inline std::vector<uint64_t> compute_node_target_deps(const PuzzleCtx& ctx, const SsaDag& dag) {
    const int N = static_cast<int>(dag.nodes.size());
    std::vector<uint64_t> dep(static_cast<size_t>(N), 0ULL);
    for (int i = N - 1; i >= 0; --i) {
        if (dag.nodes[i].is_target) {
            auto it = ctx.target_to_idx.find(dag.nodes[i].val);
            if (it != ctx.target_to_idx.end() && it->second < 64) {
                dep[i] |= (uint64_t{1} << it->second);
            }
        }
        if (!dag.nodes[i].is_start && dep[i] != 0) {
            if (dag.nodes[i].a >= 0) dep[dag.nodes[i].a] |= dep[i];
            if (dag.nodes[i].b >= 0) dep[dag.nodes[i].b] |= dep[i];
        }
    }
    return dep;
}

// Rip a set of targets `rip_tmask` and prune everything exclusively serving them!
inline void rip_target_subset(const PuzzleCtx& ctx,
                              const SsaDag& cur,
                              uint64_t rip_tmask,
                              SsaDag& out_keep) {
    const int N = static_cast<int>(cur.nodes.size());
    std::vector<uint8_t> keep_mask(static_cast<size_t>(N), 0);
    for (int i = N - 1; i >= 0; --i) {
        if (cur.nodes[i].is_start) keep_mask[i] = 1;
        if (cur.nodes[i].is_target) {
            auto it = ctx.target_to_idx.find(cur.nodes[i].val);
            bool ripped = (it != ctx.target_to_idx.end() && it->second < 64 &&
                           ((rip_tmask & (uint64_t{1} << it->second)) != 0));
            if (!ripped) keep_mask[i] = 1;
        }
        if (keep_mask[i] && !cur.nodes[i].is_start) {
            if (cur.nodes[i].a >= 0) keep_mask[cur.nodes[i].a] = 1;
            if (cur.nodes[i].b >= 0) keep_mask[cur.nodes[i].b] = 1;
        }
    }

    out_keep.nodes.clear();
    out_keep.nodes.reserve(static_cast<size_t>(N));
    std::vector<int> remap(static_cast<size_t>(N), -1);
    for (int i = 0; i < N; ++i) {
        if (!keep_mask[i]) continue;
        remap[i] = static_cast<int>(out_keep.nodes.size());
        DagNode nd = cur.nodes[i];
        if (!nd.is_start) {
            nd.a = remap[nd.a];
            nd.b = remap[nd.b];
        }
        out_keep.nodes.push_back(nd);
    }
}

// Delete node `del_u` with minimal-ripple cross-recipe survival rewiring!
inline void rip_node_minimal_ripple(const PuzzleCtx& ctx,
                                    const SsaDag& dag,
                                    int del_u,
                                    SsaDag& out_keep,
                                    uint64_t& broken_tmask,
                                    RepairScratch& sc) {
    const int N = static_cast<int>(dag.nodes.size());
    std::vector<uint8_t> dead(static_cast<size_t>(N), 0);
    dead[static_cast<size_t>(del_u)] = 1;

    std::vector<uint64_t> alive_vals;
    alive_vals.reserve(static_cast<size_t>(N));
    GenU64Map alive_map(static_cast<size_t>(N) * 4 + 32);

    std::vector<int> old_to_new(static_cast<size_t>(N), -1);
    out_keep.nodes.clear();
    out_keep.nodes.reserve(static_cast<size_t>(N));

    for (int i = 0; i < N; ++i) {
        if (dead[i]) continue;
        const auto& nd = dag.nodes[i];
        if (nd.is_start) {
            int nid = static_cast<int>(out_keep.nodes.size());
            old_to_new[i] = nid;
            out_keep.nodes.push_back(nd);
            alive_vals.push_back(nd.val);
            alive_map.insert_or_assign(nd.val, nid);
            continue;
        }
        if (!dead[nd.a] && !dead[nd.b]) {
            int nid = static_cast<int>(out_keep.nodes.size());
            old_to_new[i] = nid;
            DagNode copy = nd;
            copy.a = old_to_new[nd.a];
            copy.b = old_to_new[nd.b];
            out_keep.nodes.push_back(copy);
            alive_vals.push_back(copy.val);
            alive_map.insert_or_assign(copy.val, nid);
        } else {
            bool rewired = false;
            build_b1(nd.val, alive_vals, ctx.vlim, sc.b1_buf);
            for (const auto& be : sc.b1_buf) {
                int32_t id_u = alive_map.find(be.u);
                if (id_u < 0) continue;
                int32_t id_s = be.self_op ? id_u : alive_map.find(be.s);
                if (id_s < 0) continue;
                int lhs = be.self_op ? id_u : (be.u_is_lhs ? id_u : id_s);
                int rhs = be.self_op ? id_u : (be.u_is_lhs ? id_s : id_u);
                uint64_t chk = 0;
                if (eval_op(be.op, out_keep.nodes[lhs].val, out_keep.nodes[rhs].val, ctx.vlim, chk) &&
                    chk == nd.val) {
                    int nid = static_cast<int>(out_keep.nodes.size());
                    old_to_new[i] = nid;
                    DagNode copy = nd;
                    copy.a = lhs;
                    copy.b = rhs;
                    copy.op = be.op;
                    out_keep.nodes.push_back(copy);
                    alive_vals.push_back(copy.val);
                    alive_map.insert_or_assign(copy.val, nid);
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

// Helper: pick top `k_cands` replacement hubs in `base_d1` aligned with `broken_mask` (O(1) sampled!).
inline void pick_replacement_hubs(const PuzzleCtx& ctx,
                                  const D1Table& base_d1,
                                  const std::vector<uint64_t>& keep_sorted,
                                  uint64_t broken_mask,
                                  int k_cands,
                                  RepairScratch& sc,
                                  Rng& rng,
                                  std::vector<D1Entry>& out_cands) {
    out_cands.clear();
    if (base_d1.entries.empty()) return;

    // Populate B1 mask for broken targets so B1 hits get priority!
    const int n_brk = std::popcount(broken_mask);
    sc.b1_tmask_lo.clear(static_cast<size_t>(n_brk) * keep_sorted.size() * 2 + 64);
    sc.b1_tmask_hi.clear(static_cast<size_t>(n_brk) * keep_sorted.size() * 2 + 64);
    std::vector<int> candidate_indices;
    candidate_indices.reserve(768);
    GenU64Map seen_idx(1024);

    auto push_idx = [&](int idx) {
        if (idx >= 0 && seen_idx.insert_if_absent(static_cast<uint64_t>(idx + 1), 1)) {
            candidate_indices.push_back(idx);
        }
    };

    // 1. Direct B1(broken) hits in base_d1!
    {
        uint64_t m = broken_mask;
        int chk = 0;
        while (m && chk < 12) {
            int ti = std::countr_zero(m);
            m &= (m - 1);
            ++chk;
            build_b1(ctx.pz.targets[ti], keep_sorted, ctx.vlim, sc.b1_buf);
            for (const auto& be : sc.b1_buf) {
                int32_t di = base_d1.find(be.u);
                if (di >= 0) {
                    sc.add_b1_bit(be.u, ti);
                    push_idx(di);
                }
            }
        }
    }

    // 2. Quotient-aligned candidates: q = round(T_i / m) in base_d1 for top multipliers m in keep!
    {
        uint64_t m = broken_mask;
        int chk = 0;
        while (m && chk < 8) {
            int ti = std::countr_zero(m);
            m &= (m - 1);
            ++chk;
            uint64_t T = ctx.pz.targets[ti];
            int n_m = static_cast<int>(keep_sorted.size());
            int stride = std::max(1, n_m / 24);
            for (int i = 0; i < n_m; i += stride) {
                uint64_t mv = keep_sorted[i];
                if (mv < 4 || mv >= T) continue;
                uint64_t q = (T + (mv >> 1)) / mv;
                int32_t di = base_d1.find(q);
                if (di >= 0) push_idx(di);
                if (q > 2) {
                    di = base_d1.find(q - 1);
                    if (di >= 0) push_idx(di);
                }
                di = base_d1.find(q + 1);
                if (di >= 0) push_idx(di);
            }
        }
    }

    // 3. Stratified random sample of up to 400 entries from base_d1 (favoring sqrt(T) & B/3 bands!)
    const int ne = static_cast<int>(base_d1.entries.size());
    const int stride = std::max(1, ne / 400);
    const int off = rng.next_int(stride);
    for (int i = off; i < ne; i += stride) {
        push_idx(i);
    }

    // Reset overlay temporarily to base for scoring
    sc.ov.reset(&base_d1, keep_sorted, ctx.vlim);
    struct Scored { double s; int idx; };
    std::vector<Scored> scored;
    scored.reserve(candidate_indices.size());
    for (int idx : candidate_indices) {
        const auto& e = base_d1.entries[static_cast<size_t>(idx)];
        double s = score_joint_hub_cand(e.val, ctx, sc.ov, broken_mask, keep_sorted, sc, true);
        s += (rng.next_double() - 0.5) * 1.4;
        scored.push_back({s, idx});
    }

    int take = std::min<int>(k_cands, static_cast<int>(scored.size()));
    if (take <= 0) return;
    std::partial_sort(scored.begin(), scored.begin() + take, scored.end(),
                      [](const Scored& a, const Scored& b) { return a.s > b.s; });
    for (int i = 0; i < take; ++i) {
        out_cands.push_back(base_d1.entries[static_cast<size_t>(scored[i].idx)]);
    }
}

// ============================================================================
// Move 0: Trunk Node Swap (fo >= 2, sqrt(T)/B/3 biased) + Ripple OverlayD1 Repair
// ============================================================================

inline bool propose_trunk_swap(const PuzzleCtx& ctx,
                               const SsaDag& cur,
                               int slack,
                               RepairScratch& sc,
                               Rng& rng,
                               SsaDag& out_cand) {
    auto fo = cur.compute_fanout();
    auto dep = compute_node_target_deps(ctx, cur);
    const int max_dep_pref = std::max(4, std::min(10, ctx.K / 2));

    std::vector<int> trunk_nodes;
    std::vector<int> bounded_scale_hubs;
    std::vector<int> bounded_trunk_nodes;
    for (int i = 0; i < static_cast<int>(cur.nodes.size()); ++i) {
        if (!cur.nodes[i].is_start && fo[i] >= 2) {
            trunk_nodes.push_back(i);
            int dc = std::popcount(dep[i]);
            if (dc >= 1 && dc <= max_dep_pref) {
                bounded_trunk_nodes.push_back(i);
                if (ctx.in_b2_band(cur.nodes[i].val) || ctx.in_b3_band(cur.nodes[i].val)) {
                    bounded_scale_hubs.push_back(i);
                }
            }
        }
    }
    if (trunk_nodes.empty()) return false;

    auto draw_u = [&]() -> int {
        if (!bounded_scale_hubs.empty() && rng.next_double() < 0.60) {
            return bounded_scale_hubs[rng.next_int(static_cast<int>(bounded_scale_hubs.size()))];
        }
        if (!bounded_trunk_nodes.empty() && rng.next_double() < 0.85) {
            return bounded_trunk_nodes[rng.next_int(static_cast<int>(bounded_trunk_nodes.size()))];
        }
        return trunk_nodes[rng.next_int(static_cast<int>(trunk_nodes.size()))];
    };

    int pick_u = draw_u();
    SsaDag keep;
    uint64_t broken = 0;
    const int max_pref = std::max(4, std::min(10, (ctx.K * 3) / 5));
    const bool allow_deep = (rng.next_double() < 0.15);
    for (int tries = 0; tries < 5; ++tries) {
        rip_node_minimal_ripple(ctx, cur, pick_u, keep, broken, sc);
        if (allow_deep || std::popcount(broken) <= max_pref) break;
        pick_u = draw_u();
    }

    if (broken == 0) {
        out_cand = std::move(keep);
        return true;
    }

    const uint64_t old_val = cur.nodes[pick_u].val;
    std::vector<uint64_t> keep_vals = keep.all_values();
    std::sort(keep_vals.begin(), keep_vals.end());
    keep_vals.erase(std::unique(keep_vals.begin(), keep_vals.end()), keep_vals.end());

    // Build BaseD1 ONCE for keep (excluding old_val to force genuine mutation!)
    GenU64Map excl(keep_vals.size() * 4 + 32);
    for (size_t i = 0; i < keep_vals.size(); ++i) excl.insert_if_absent(keep_vals[i], static_cast<int32_t>(i));
    excl.insert_if_absent(old_val, -2);
    sc.base_d1.build(keep_vals, ctx.vlim, &excl);
    if (sc.base_d1.entries.empty()) return false;

    std::vector<D1Entry> cands_u;
    pick_replacement_hubs(ctx, sc.base_d1, keep_vals, broken, 3, sc, rng, cands_u);
    if (cands_u.empty()) return false;

    const uint64_t orig_hash = dag_val_hash(cur);
    int best_ops = cur.num_ops() + slack + 1;
    bool found = false;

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
            if (seed_dag.covers_all_targets(ctx.pz) && seed_dag.num_ops() < best_ops &&
                dag_val_hash(seed_dag) != orig_hash) {
                best_ops = seed_dag.num_ops();
                out_cand = std::move(seed_dag);
                found = true;
            }
            continue;
        }

        const int max_new = best_ops - 1 - seed_dag.num_ops();
        if (max_new < std::popcount(brk)) continue;

        // ZERO BaseD1 rebuild! Just pass keep_vals + add chosen_e.val inside OverlayD1!
        std::vector<ChainStep> rep_steps;
        int best_rep_len = max_new + 1;
        for (int tr = 0; tr < 2; ++tr) {
            sc.ov.reset(&sc.base_d1, keep_vals, ctx.vlim, old_val);
            sc.ov.add_value(chosen_e.val);
            // Run fast incremental repair directly on the pre-loaded overlay?
            // Even cleaner: pass base_live = keep_vals, and let fast_repair_targets add chosen_e.val via 1-step pre-overlay!
            std::vector<ChainStep> steps;
            int cap = std::min(max_new, best_rep_len - 1);
            if (cap < std::popcount(brk)) break;

            // Use a tiny helper: repair directly starting from sc.ov (already has chosen_e.val!)
            uint64_t rem = brk;
            bool ok = true;
            double jit = (tr == 0) ? 0.0 : 0.65;
            auto apply_st = [&](const ChainStep& st) -> bool {
                if (sc.ov.has_live(st.val)) return true;
                if (static_cast<int>(steps.size()) >= cap) return false;
                if (!sc.ov.has_live(st.a) || !sc.ov.has_live(st.b)) return false;
                uint64_t chk = 0;
                if (!eval_op(st.op, st.a, st.b, sc.ov.vlim, chk) || chk != st.val) return false;
                steps.push_back(st);
                sc.ov.add_value(st.val);
                auto it = ctx.target_to_idx.find(st.val);
                if (it != ctx.target_to_idx.end() && it->second < 64) rem &= ~(uint64_t{1} << it->second);
                return true;
            };
            while (rem != 0 && static_cast<int>(steps.size()) < cap) {
                int rem_b = cap - static_cast<int>(steps.size());
                int n_r = std::popcount(rem);
                if (rem_b < n_r) { ok = false; break; }
                bool did = false;
                {
                    uint64_t mm = rem;
                    while (mm) {
                        int ti = std::countr_zero(mm); mm &= (mm - 1);
                        TargetRecipe rec;
                        if (find_1op_recipe(ti, ctx.pz.targets[ti], sc.ov, rec)) {
                            if (!apply_st(rec.steps[0])) { ok = false; break; }
                            did = true; break;
                        }
                    }
                }
                if (!ok) break;
                if (did) continue;
                {
                    uint64_t mm = rem;
                    while (mm) {
                        int ti = std::countr_zero(mm); mm &= (mm - 1);
                        TargetRecipe rec;
                        if (find_2op_recipe(ti, ctx.pz.targets[ti], sc.ov, sc.b1_buf, rec)) {
                            if (!apply_st(rec.steps[0]) || !apply_st(rec.steps[1])) { ok = false; break; }
                            did = true; break;
                        }
                    }
                }
                if (!ok) break;
                if (did) continue;

                // Deep 3..6-op recipe scan
                TargetRecipe best_r;
                double best_s = 1e18;
                bool has_r = false;
                int max_try = std::min(6, rem_b - (n_r - 1));
                if (max_try >= 3) {
                    std::array<int, 64> rtis{};
                    int nrt = 0;
                    uint64_t mm = rem;
                    while (mm) { rtis[nrt++] = std::countr_zero(mm); mm &= (mm - 1); }
                    int soff = rng.next_int(nrt);
                    int nchk = std::min(nrt, 8);
                    for (int c = 0; c < nchk; ++c) {
                        int ti = rtis[(soff + c) % nrt];
                        TargetRecipe rec;
                        if (find_deep_recipe(ti, ctx.pz.targets[ti], ctx, sc.ov, max_try, sc, rec)) {
                            double s = static_cast<double>(rec.len);
                            if (jit > 0.0) s += (rng.next_double() - 0.5) * jit;
                            if (s < best_s) { best_s = s; best_r = rec; has_r = true; if (rec.len <= 3 && jit == 0.0) break; }
                        }
                    }
                }
                if (has_r) {
                    for (int k = 0; k < best_r.len; ++k) if (!apply_st(best_r.steps[k])) { ok = false; break; }
                    if (!ok) break;
                    continue;
                }
                // Recursive fallback for smallest remaining target
                int pti = std::countr_zero(rem);
                if (!build_goal_recursive(ctx.pz.targets[pti], ctx, sc.ov, sc, steps, cap, 24)) { ok = false; break; }
                rem &= ~(uint64_t{1} << pti);
            }
            if (ok && rem == 0 && static_cast<int>(steps.size()) < best_rep_len) {
                best_rep_len = static_cast<int>(steps.size());
                rep_steps = std::move(steps);
            }
        }

        if (!rep_steps.empty()) {
            SsaDag cand;
            if (append_steps_to_dag(ctx.pz, seed_dag, rep_steps, cand) &&
                cand.num_ops() < best_ops && dag_val_hash(cand) != orig_hash) {
                best_ops = cand.num_ops();
                out_cand = std::move(cand);
                found = true;
            }
        }
    }
    return found;
}

// ============================================================================
// Move 1: Mega-Hub Ruin-and-Recreate (k = 3..K/2 Mega-Hub Destruction!)
// Destroys a high-fanout hub h + all k dependent targets + exclusive cone, then
// synthesizes an alternative shared mega-hub h' (or 2-hub pair) + target-diff web!
// ============================================================================

inline bool propose_mega_hub_ruin_recreate(const PuzzleCtx& ctx,
                                           const SsaDag& cur,
                                           int slack,
                                           RepairScratch& sc,
                                           Rng& rng,
                                           SsaDag& out_cand) {
    auto dep = compute_node_target_deps(ctx, cur);
    const int k_min = 2;
    const int k_max = std::max(4, std::min(10, ctx.K / 2));

    std::vector<int> mega_hubs;
    std::vector<int> fallback_hubs;
    for (int i = 0; i < static_cast<int>(cur.nodes.size()); ++i) {
        if (cur.nodes[i].is_start || cur.nodes[i].is_target) continue;
        int c = std::popcount(dep[i]);
        if (c >= k_min && c <= k_max) mega_hubs.push_back(i);
        else if (c >= 2 && c <= std::max(5, (ctx.K * 2) / 3)) fallback_hubs.push_back(i);
    }

    int pick_h = -1;
    uint64_t rip_tmask = 0;
    uint64_t old_hub_val = 0;

    if (!mega_hubs.empty() && rng.next_double() < 0.85) {
        pick_h = mega_hubs[rng.next_int(static_cast<int>(mega_hubs.size()))];
        rip_tmask = dep[pick_h];
        old_hub_val = cur.nodes[pick_h].val;
    } else if (!fallback_hubs.empty()) {
        pick_h = fallback_hubs[rng.next_int(static_cast<int>(fallback_hubs.size()))];
        rip_tmask = dep[pick_h];
        old_hub_val = cur.nodes[pick_h].val;
        // If too many targets (> k_max), subsample k_max proximity-clustered targets from dep[pick_h]
        if (std::popcount(rip_tmask) > k_max) {
            std::vector<int> tis;
            uint64_t m = rip_tmask;
            while (m) { tis.push_back(std::countr_zero(m)); m &= (m - 1); }
            int anchor = tis[rng.next_int(static_cast<int>(tis.size()))];
            uint64_t va = ctx.pz.targets[anchor];
            std::sort(tis.begin(), tis.end(), [&](int a, int b) {
                return abs_diff(ctx.pz.targets[a], va) < abs_diff(ctx.pz.targets[b], va);
            });
            rip_tmask = 0;
            for (int j = 0; j < k_max && j < static_cast<int>(tis.size()); ++j) {
                rip_tmask |= (uint64_t{1} << tis[j]);
            }
        }
    } else {
        // Proximity-clustered k in [3..min(6, K/2)] target rip!
        int k = std::min(ctx.K, 3 + rng.next_int(std::max(1, std::min(5, ctx.K / 2) - 2)));
        int anchor = rng.next_int(ctx.K);
        uint64_t va = ctx.pz.targets[anchor];
        std::vector<int> tis(static_cast<size_t>(ctx.K));
        std::iota(tis.begin(), tis.end(), 0);
        std::sort(tis.begin(), tis.end(), [&](int a, int b) {
            return abs_diff(ctx.pz.targets[a], va) < abs_diff(ctx.pz.targets[b], va);
        });
        for (int j = 0; j < k; ++j) rip_tmask |= (uint64_t{1} << tis[j]);
    }

    SsaDag keep;
    rip_target_subset(ctx, cur, rip_tmask, keep);
    uint64_t broken = missing_target_mask(ctx, keep);
    if (broken == 0) {
        out_cand = std::move(keep);
        return true;
    }

    const int freed_ops = cur.num_ops() - keep.num_ops();
    if (freed_ops < std::popcount(broken)) return false;

    std::vector<uint64_t> keep_vals = keep.all_values();
    std::sort(keep_vals.begin(), keep_vals.end());
    keep_vals.erase(std::unique(keep_vals.begin(), keep_vals.end()), keep_vals.end());

    // Build BaseD1 ONCE for keep (forbidding old_hub_val to force a genuinely new mega-hub!)
    GenU64Map excl(keep_vals.size() * 4 + 32);
    for (size_t i = 0; i < keep_vals.size(); ++i) excl.insert_if_absent(keep_vals[i], static_cast<int32_t>(i));
    if (old_hub_val > 0) excl.insert_if_absent(old_hub_val, -2);
    sc.base_d1.build(keep_vals, ctx.vlim, &excl);

    const uint64_t orig_hash = dag_val_hash(cur);
    int best_ops = cur.num_ops() + slack + 1;
    bool found = false;

    // Strategy A: Direct joint OverlayD1 repair from keep (with old_hub_val forbidden -> discovers new webs!)
    {
        int cap = best_ops - 1 - keep.num_ops();
        std::vector<ChainStep> steps;
        if (cap >= std::popcount(broken) &&
            multi_trial_repair(ctx, sc.base_d1, keep_vals, broken, cap, 2, sc, rng, steps, old_hub_val)) {
            SsaDag cand;
            if (append_steps_to_dag(ctx.pz, keep, steps, cand) &&
                cand.num_ops() < best_ops && dag_val_hash(cand) != orig_hash) {
                best_ops = cand.num_ops();
                out_cand = std::move(cand);
                found = true;
            }
        }
    }

    // Strategy B: Explicitly inject a NEW shared mega-hub h' (from sqrt(T)/B/3/quotient candidates)
    // and jointly rebuild Dep(h) on top of keep U {h'} (zero BaseD1 rebuild via OverlayD1!)
    std::vector<D1Entry> alt_hubs;
    pick_replacement_hubs(ctx, sc.base_d1, keep_vals, broken, 3, sc, rng, alt_hubs);

    for (const auto& he : alt_hubs) {
        SsaDag seed_dag = keep;
        int id_a = seed_dag.find_val(he.a);
        int id_b = seed_dag.find_val(he.b);
        if (id_a < 0 || id_b < 0) continue;
        bool is_t = ctx.target_to_idx.count(he.val) > 0;
        seed_dag.nodes.push_back(DagNode{he.val, id_a, id_b, he.op, false, is_t});
        uint64_t brk = broken;
        if (is_t) {
            int ti = ctx.target_to_idx.at(he.val);
            if (ti < 64) brk &= ~(uint64_t{1} << ti);
        }

        int cap = best_ops - 1 - seed_dag.num_ops();
        if (cap < std::popcount(brk)) continue;

        // Optional 2nd coupled hub h2' in ov.delta when freed_ops >= 10!
        sc.ov.reset(&sc.base_d1, keep_vals, ctx.vlim, old_hub_val);
        sc.ov.add_value(he.val);
        if (freed_ops >= 10 && !sc.ov.delta.empty() && rng.next_double() < 0.45 && cap >= std::popcount(brk) + 2) {
            // Pick best 2nd hub in ov.delta (from sqrt(T)/B/3 band or hitting B1 of brk)
            double bs = -1e18;
            int bi = -1;
            const int nd = static_cast<int>(sc.ov.delta.size());
            const int stride = std::max(1, nd / 96);
            for (int i = 0; i < nd; i += stride) {
                const auto& e2 = sc.ov.delta[i];
                if (sc.ov.has_live(e2.val) || e2.val == old_hub_val) continue;
                double s = score_joint_hub_cand(e2.val, ctx, sc.ov, brk, keep_vals, sc, true);
                if (s > bs) { bs = s; bi = i; }
            }
            if (bi >= 0) {
                const auto& e2 = sc.ov.delta[bi];
                int ia2 = seed_dag.find_val(e2.a), ib2 = seed_dag.find_val(e2.b);
                if (ia2 >= 0 && ib2 >= 0) {
                    bool is_t2 = ctx.target_to_idx.count(e2.val) > 0;
                    seed_dag.nodes.push_back(DagNode{e2.val, ia2, ib2, e2.op, false, is_t2});
                    sc.ov.add_value(e2.val);
                    --cap;
                    if (is_t2) {
                        int ti = ctx.target_to_idx.at(e2.val);
                        if (ti < 64) brk &= ~(uint64_t{1} << ti);
                    }
                }
            }
        }

        // Complete remaining targets on sc.ov (already pre-populated with h' [+ h2'])!
        std::vector<ChainStep> steps;
        uint64_t rem = brk;
        bool ok = true;
        auto apply_st = [&](const ChainStep& st) -> bool {
            if (sc.ov.has_live(st.val)) return true;
            if (static_cast<int>(steps.size()) >= cap) return false;
            if (!sc.ov.has_live(st.a) || !sc.ov.has_live(st.b)) return false;
            uint64_t chk = 0;
            if (!eval_op(st.op, st.a, st.b, sc.ov.vlim, chk) || chk != st.val) return false;
            steps.push_back(st);
            sc.ov.add_value(st.val);
            auto it = ctx.target_to_idx.find(st.val);
            if (it != ctx.target_to_idx.end() && it->second < 64) rem &= ~(uint64_t{1} << it->second);
            return true;
        };

        while (rem != 0 && static_cast<int>(steps.size()) < cap) {
            int rem_b = cap - static_cast<int>(steps.size());
            int n_r = std::popcount(rem);
            if (rem_b < n_r) { ok = false; break; }
            bool did = false;
            {
                uint64_t mm = rem;
                while (mm) {
                    int ti = std::countr_zero(mm); mm &= (mm - 1);
                    TargetRecipe rec;
                    if (find_1op_recipe(ti, ctx.pz.targets[ti], sc.ov, rec)) {
                        if (!apply_st(rec.steps[0])) { ok = false; break; }
                        did = true; break;
                    }
                }
            }
            if (!ok) break;
            if (did) continue;
            {
                uint64_t mm = rem;
                while (mm) {
                    int ti = std::countr_zero(mm); mm &= (mm - 1);
                    TargetRecipe rec;
                    if (find_2op_recipe(ti, ctx.pz.targets[ti], sc.ov, sc.b1_buf, rec)) {
                        if (!apply_st(rec.steps[0]) || !apply_st(rec.steps[1])) { ok = false; break; }
                        did = true; break;
                    }
                }
            }
            if (!ok) break;
            if (did) continue;

            TargetRecipe best_r;
            int best_rl = 99;
            bool has_r = false;
            int max_try = std::min(6, rem_b - (n_r - 1));
            if (max_try >= 3) {
                uint64_t mm = rem;
                int chk = 0;
                while (mm && chk < 8) {
                    int ti = std::countr_zero(mm); mm &= (mm - 1); ++chk;
                    TargetRecipe rec;
                    if (find_deep_recipe(ti, ctx.pz.targets[ti], ctx, sc.ov, max_try, sc, rec)) {
                        if (rec.len < best_rl) { best_rl = rec.len; best_r = rec; has_r = true; if (rec.len <= 3) break; }
                    }
                }
            }
            if (has_r) {
                for (int k = 0; k < best_r.len; ++k) if (!apply_st(best_r.steps[k])) { ok = false; break; }
                if (!ok) break;
                continue;
            }
            int pti = std::countr_zero(rem);
            if (!build_goal_recursive(ctx.pz.targets[pti], ctx, sc.ov, sc, steps, cap, 24)) { ok = false; break; }
            rem &= ~(uint64_t{1} << pti);
        }

        if (ok && rem == 0) {
            SsaDag cand;
            if (append_steps_to_dag(ctx.pz, seed_dag, steps, cand) &&
                cand.num_ops() < best_ops && dag_val_hash(cand) != orig_hash) {
                best_ops = cand.num_ops();
                out_cand = std::move(cand);
                found = true;
            }
        }
    }
    return found;
}

// ============================================================================
// Move 2a: Cone Ruin-and-Recreate (k = 1 or k = 2 target cones + deep 1..6-op & joint hub rebuild!)
// Directly captures exact 1-target & 2-target cone compression on tight 30b/40b DAGs.
// ============================================================================

inline bool propose_cone_rr(const PuzzleCtx& ctx,
                            const SsaDag& cur,
                            int slack,
                            RepairScratch& sc,
                            Rng& rng,
                            SsaDag& out_cand) {
    if (ctx.K < 1) return false;
    const bool do_pair = (ctx.K >= 2 && rng.next_double() < 0.55);

    int t1 = rng.next_int(ctx.K);
    int t2 = -1;
    uint64_t rip_mask = (uint64_t{1} << t1);
    if (do_pair) {
        if (!ctx.pair_diffs.empty() && rng.next_double() < 0.50) {
            int lim = std::min<int>(static_cast<int>(ctx.pair_diffs.size()), std::max(8, ctx.K * 2));
            const auto& pd = ctx.pair_diffs[rng.next_int(lim)];
            t1 = pd.i;
            t2 = pd.j;
            rip_mask = (uint64_t{1} << t1) | (uint64_t{1} << t2);
        } else {
            t2 = (t1 + 1 + rng.next_int(ctx.K - 1)) % ctx.K;
            rip_mask |= (uint64_t{1} << t2);
        }
    }

    SsaDag keep;
    rip_target_subset(ctx, cur, rip_mask, keep);
    uint64_t broken = missing_target_mask(ctx, keep);
    if (broken == 0) {
        out_cand = std::move(keep);
        return true;
    }

    const int freed = cur.num_ops() - keep.num_ops();
    const int n_brk = std::popcount(broken);
    if (freed < n_brk) return false;

    std::vector<uint64_t> keep_vals = keep.all_values();
    std::sort(keep_vals.begin(), keep_vals.end());
    keep_vals.erase(std::unique(keep_vals.begin(), keep_vals.end()), keep_vals.end());

    // Build BaseD1 once for keep
    GenU64Map lmap(keep_vals.size() * 4 + 32);
    for (size_t i = 0; i < keep_vals.size(); ++i) lmap.insert_if_absent(keep_vals[i], static_cast<int32_t>(i));
    sc.base_d1.build(keep_vals, ctx.vlim, &lmap);

    const uint64_t orig_hash = dag_val_hash(cur);
    int best_ops = cur.num_ops() + slack + 1;
    bool found = false;

    auto test_steps = [&](const std::vector<ChainStep>& steps) {
        if (steps.empty()) return;
        SsaDag cand;
        if (append_steps_to_dag(ctx.pz, keep, steps, cand) &&
            cand.num_ops() < best_ops && dag_val_hash(cand) != orig_hash) {
            best_ops = cand.num_ops();
            out_cand = std::move(cand);
            found = true;
        }
    };

    if (n_brk == 1) {
        int ti = std::countr_zero(broken);
        int cap = std::min(6, best_ops - 1 - keep.num_ops());
        sc.ov.reset(&sc.base_d1, keep_vals, ctx.vlim);
        TargetRecipe rec;
        if (cap >= 1 && find_deep_recipe(ti, ctx.pz.targets[ti], ctx, sc.ov, cap, sc, rec)) {
            std::vector<ChainStep> st;
            st.reserve(static_cast<size_t>(rec.len));
            for (int k = 0; k < rec.len; ++k) st.push_back(rec.steps[k]);
            test_steps(st);
        }
        // Also try 1-op alternative hub injection from keep to escape identical-basin local minima!
        std::vector<D1Entry> hubs;
        pick_replacement_hubs(ctx, sc.base_d1, keep_vals, broken, 2, sc, rng, hubs);
        for (const auto& he : hubs) {
            int hcap = std::min(6, best_ops - 2 - keep.num_ops());
            if (hcap < 1) continue;
            sc.ov.reset(&sc.base_d1, keep_vals, ctx.vlim);
            sc.ov.add_value(he.val);
            if (sc.ov.has_live(ctx.pz.targets[ti])) {
                test_steps({ChainStep{he.val, he.a, he.b, he.op}});
                continue;
            }
            TargetRecipe hrec;
            if (find_deep_recipe(ti, ctx.pz.targets[ti], ctx, sc.ov, hcap, sc, hrec)) {
                std::vector<ChainStep> st = {ChainStep{he.val, he.a, he.b, he.op}};
                for (int k = 0; k < hrec.len; ++k) st.push_back(hrec.steps[k]);
                test_steps(st);
            }
        }
        return found;
    }

    // n_brk == 2: try BOTH target orders + joint shared hub injection!
    int a = std::countr_zero(broken);
    int b = std::countr_zero(broken & (broken - 1));
    auto try_two_order = [&](int first_t, int second_t) {
        int cap_tot = best_ops - 1 - keep.num_ops();
        if (cap_tot < 2) return;
        sc.ov.reset(&sc.base_d1, keep_vals, ctx.vlim);
        TargetRecipe r1;
        if (!find_deep_recipe(first_t, ctx.pz.targets[first_t], ctx, sc.ov, std::min(6, cap_tot - 1), sc, r1)) return;
        std::vector<ChainStep> st;
        for (int k = 0; k < r1.len; ++k) {
            st.push_back(r1.steps[k]);
            sc.ov.add_value(r1.steps[k].val);
        }
        if (sc.ov.has_live(ctx.pz.targets[second_t])) {
            test_steps(st);
            return;
        }
        int rem_c = cap_tot - static_cast<int>(st.size());
        if (rem_c < 1) return;
        TargetRecipe r2;
        if (find_deep_recipe(second_t, ctx.pz.targets[second_t], ctx, sc.ov, std::min(6, rem_c), sc, r2)) {
            for (int k = 0; k < r2.len; ++k) st.push_back(r2.steps[k]);
            test_steps(st);
        }
    };
    try_two_order(a, b);
    try_two_order(b, a);

    // Joint shared hub h in base_d1 for (a, b)
    std::vector<D1Entry> hubs;
    pick_replacement_hubs(ctx, sc.base_d1, keep_vals, broken, 2, sc, rng, hubs);
    for (const auto& he : hubs) {
        int cap_tot = best_ops - 1 - keep.num_ops();
        if (cap_tot < 3) continue;
        sc.ov.reset(&sc.base_d1, keep_vals, ctx.vlim);
        sc.ov.add_value(he.val);
        std::vector<ChainStep> st = {ChainStep{he.val, he.a, he.b, he.op}};
        int rem_c = cap_tot - 1;
        TargetRecipe r1, r2;
        bool ok = true;
        if (!sc.ov.has_live(ctx.pz.targets[a])) {
            if (find_deep_recipe(a, ctx.pz.targets[a], ctx, sc.ov, std::min(5, rem_c - 1), sc, r1)) {
                for (int k = 0; k < r1.len; ++k) { st.push_back(r1.steps[k]); sc.ov.add_value(r1.steps[k].val); }
                rem_c -= r1.len;
            } else ok = false;
        }
        if (ok && !sc.ov.has_live(ctx.pz.targets[b])) {
            if (rem_c >= 1 && find_deep_recipe(b, ctx.pz.targets[b], ctx, sc.ov, std::min(5, rem_c), sc, r2)) {
                for (int k = 0; k < r2.len; ++k) st.push_back(r2.steps[k]);
            } else ok = false;
        }
        if (ok) test_steps(st);
    }

    return found;
}

// ============================================================================
// Move 2b/2c: target_diff_chain + pair_hub_merge!
// ============================================================================

inline bool propose_target_diff_chain(const PuzzleCtx& ctx,
                                      const SsaDag& cur,
                                      int slack,
                                      RepairScratch& sc,
                                      Rng& rng,
                                      SsaDag& out_cand) {
    if (ctx.K < 2) return false;

    // Pick a target pair (T_j to rip, T_i to anchor on) biased toward close |T_j - T_i|!
    int ti_anchor = -1, tj_rip = -1;
    if (!ctx.pair_diffs.empty() && rng.next_double() < 0.70) {
        int lim = std::min<int>(static_cast<int>(ctx.pair_diffs.size()), std::max(8, ctx.K * 2));
        const auto& pd = ctx.pair_diffs[rng.next_int(lim)];
        if (rng.next_double() < 0.5) { ti_anchor = pd.i; tj_rip = pd.j; }
        else { ti_anchor = pd.j; tj_rip = pd.i; }
    } else {
        ti_anchor = rng.next_int(ctx.K);
        tj_rip = (ti_anchor + 1 + rng.next_int(ctx.K - 1)) % ctx.K;
    }

    // Optionally rip a 2nd close target T_k too for a 2-step chain T_i -> T_j -> T_k (35% prob)!
    uint64_t rip_tmask = (uint64_t{1} << tj_rip);
    int tk_rip = -1;
    if (ctx.K >= 4 && rng.next_double() < 0.35) {
        uint64_t vj = ctx.pz.targets[tj_rip];
        uint64_t best_d = std::numeric_limits<uint64_t>::max();
        for (int k = 0; k < ctx.K; ++k) {
            if (k == ti_anchor || k == tj_rip) continue;
            uint64_t d = abs_diff(ctx.pz.targets[k], vj);
            if (d < best_d) { best_d = d; tk_rip = k; }
        }
        if (tk_rip >= 0) rip_tmask |= (uint64_t{1} << tk_rip);
    }

    SsaDag keep;
    rip_target_subset(ctx, cur, rip_tmask, keep);
    uint64_t broken = missing_target_mask(ctx, keep);
    if (broken == 0) {
        out_cand = std::move(keep);
        return true;
    }
    const uint64_t Ti = ctx.pz.targets[ti_anchor];
    const uint64_t Tj = ctx.pz.targets[tj_rip];
    if (keep.find_val(Ti) < 0) return false;

    std::vector<uint64_t> keep_vals = keep.all_values();
    std::sort(keep_vals.begin(), keep_vals.end());
    keep_vals.erase(std::unique(keep_vals.begin(), keep_vals.end()), keep_vals.end());

    GenU64Map lmap(keep_vals.size() * 4 + 32);
    for (size_t i = 0; i < keep_vals.size(); ++i) lmap.insert_if_absent(keep_vals[i], static_cast<int32_t>(i));
    sc.base_d1.build(keep_vals, ctx.vlim, &lmap);

    const int max_new = cur.num_ops() - keep.num_ops() + slack;
    if (max_new < std::popcount(broken)) return false;

    const uint64_t orig_hash = dag_val_hash(cur);
    int best_ops = cur.num_ops() + slack + 1;
    bool found = false;

    auto try_tj_plan = [&](const std::vector<ChainStep>& tj_steps) {
        if (tj_steps.empty()) return;
        SsaDag mid;
        if (!append_steps_to_dag(ctx.pz, keep, tj_steps, mid)) {
            // Note: append_steps_to_dag checks covers_all_targets — so if tk_rip is also broken, build manually!
            mid = keep;
            std::unordered_map<uint64_t, int> v2id;
            for (int i = 0; i < static_cast<int>(mid.nodes.size()); ++i) v2id[mid.nodes[i].val] = i;
            for (const auto& s : tj_steps) {
                if (v2id.count(s.val)) continue;
                auto ita = v2id.find(s.a), itb = v2id.find(s.b);
                if (ita == v2id.end() || itb == v2id.end()) return;
                uint64_t chk = 0;
                if (!eval_op(s.op, s.a, s.b, ctx.vlim, chk) || chk != s.val) return;
                int id = static_cast<int>(mid.nodes.size());
                v2id[s.val] = id;
                mid.nodes.push_back(DagNode{s.val, ita->second, itb->second, s.op, false,
                                            ctx.target_to_idx.count(s.val) > 0});
            }
        }
        uint64_t rem = missing_target_mask(ctx, mid);
        if (rem == 0) {
            mid.prune_dead();
            if (mid.num_ops() < best_ops && dag_val_hash(mid) != orig_hash) {
                best_ops = mid.num_ops();
                out_cand = std::move(mid);
                found = true;
            }
            return;
        }
        // Complete tk_rip using OverlayD1 (pre-loaded with tj_steps!)
        int cap = best_ops - 1 - mid.num_ops();
        if (cap < std::popcount(rem)) return;
        sc.ov.reset(&sc.base_d1, keep_vals, ctx.vlim);
        for (const auto& s : tj_steps) sc.ov.add_value(s.val);
        TargetRecipe rec;
        int tk = std::countr_zero(rem);
        if (find_deep_recipe(tk, ctx.pz.targets[tk], ctx, sc.ov, std::min(6, cap), sc, rec)) {
            std::vector<ChainStep> all_steps = tj_steps;
            for (int k = 0; k < rec.len; ++k) all_steps.push_back(rec.steps[k]);
            SsaDag cand;
            if (append_steps_to_dag(ctx.pz, keep, all_steps, cand) &&
                cand.num_ops() < best_ops && dag_val_hash(cand) != orig_hash) {
                best_ops = cand.num_ops();
                out_cand = std::move(cand);
                found = true;
            }
        }
    };

    // (A) Direct additive difference chain: T_j = T_i +/- Delta!
    sc.ov.reset(&sc.base_d1, keep_vals, ctx.vlim);
    {
        uint64_t delta = abs_diff(Tj, Ti);
        Op dop = (Ti < Tj) ? Op::Add : Op::Sub;
        TargetRecipe drec;
        int d_cap = std::min(5, max_new - 1);
        if (d_cap >= 1 && find_deep_recipe(-1, delta, ctx, sc.ov, d_cap, sc, drec)) {
            std::vector<ChainStep> plan;
            for (int k = 0; k < drec.len; ++k) plan.push_back(drec.steps[k]);
            plan.push_back(ChainStep{Tj, Ti, delta, dop});
            try_tj_plan(plan);
        }
    }

    // (B) Scaled target chain: T_j = T_i * m +/- r  OR  T_j = (T_i +/- r) / d!
    if (Tj > Ti && Ti >= 4) {
        uint64_t m = (Tj + (Ti >> 1)) / Ti;
        if (m >= 2 && static_cast<u128>(Ti) * m <= ctx.vlim) {
            uint64_t prod = Ti * m;
            uint64_t r = abs_diff(prod, Tj);
            Op rop = (prod < Tj) ? Op::Add : Op::Sub;
            D1Entry em;
            bool m_live = sc.ov.has_live(m);
            bool m_d1 = !m_live && sc.ov.find(m, em);
            if (m_live || m_d1) {
                std::vector<ChainStep> plan;
                if (m_d1) plan.push_back(ChainStep{em.val, em.a, em.b, em.op});
                plan.push_back(ChainStep{prod, Ti, m, Op::Mul});
                if (r == 0) {
                    try_tj_plan(plan);
                } else {
                    TargetRecipe rrec;
                    if (find_deep_recipe(-1, r, ctx, sc.ov, 3, sc, rrec)) {
                        for (int k = 0; k < rrec.len; ++k) plan.push_back(rrec.steps[k]);
                        plan.push_back(ChainStep{Tj, prod, r, rop});
                        try_tj_plan(plan);
                    }
                }
            }
        }
    } else if (Ti > Tj && Tj >= 4) {
        uint64_t d = (Ti + (Tj >> 1)) / Tj;
        if (d >= 2 && static_cast<u128>(Tj) * d <= ctx.vlim) {
            uint64_t prod = Tj * d;
            uint64_t r = abs_diff(Ti, prod);
            Op rop = (Ti < prod) ? Op::Add : Op::Sub;
            D1Entry ed;
            bool d_live = sc.ov.has_live(d);
            bool d_d1 = !d_live && sc.ov.find(d, ed);
            if (d_live || d_d1) {
                std::vector<ChainStep> plan;
                if (d_d1) plan.push_back(ChainStep{ed.val, ed.a, ed.b, ed.op});
                if (r == 0) {
                    plan.push_back(ChainStep{Tj, Ti, d, Op::Div});
                    try_tj_plan(plan);
                } else {
                    TargetRecipe rrec;
                    if (find_deep_recipe(-1, r, ctx, sc.ov, 3, sc, rrec)) {
                        for (int k = 0; k < rrec.len; ++k) plan.push_back(rrec.steps[k]);
                        plan.push_back(ChainStep{prod, Ti, r, rop});
                        plan.push_back(ChainStep{Tj, prod, d, Op::Div});
                        try_tj_plan(plan);
                    }
                }
            }
        }
    }

    return found;
}

inline bool propose_pair_hub_merge(const PuzzleCtx& ctx,
                                   const SsaDag& cur,
                                   int slack,
                                   RepairScratch& sc,
                                   Rng& rng,
                                   SsaDag& out_cand) {
    const int N = static_cast<int>(cur.nodes.size());
    std::vector<int> cands;
    for (int i = 0; i < N; ++i) {
        if (!cur.nodes[i].is_start) cands.push_back(i);
    }
    if (cands.size() < 2) return false;

    int x = -1, y = -1;
    for (int tries = 0; tries < 14; ++tries) {
        int a = cands[rng.next_int(static_cast<int>(cands.size()))];
        int b = cands[rng.next_int(static_cast<int>(cands.size()))];
        if (a == b) continue;
        if (!is_ancestor_in_dag(cur, a, b) && !is_ancestor_in_dag(cur, b, a)) {
            x = a; y = b; break;
        }
    }
    if (x < 0 || y < 0) return false;

    std::vector<uint8_t> is_down(static_cast<size_t>(N), 0);
    for (int i = std::min(x, y) + 1; i < N; ++i) {
        if (cur.nodes[i].is_start) continue;
        int pa = cur.nodes[i].a, pb = cur.nodes[i].b;
        if (pa == x || pa == y || pb == x || pb == y || is_down[pa] || is_down[pb]) is_down[i] = 1;
    }

    std::vector<uint8_t> keep_base(static_cast<size_t>(N), 0);
    for (int i = N - 1; i >= 0; --i) {
        if (cur.nodes[i].is_start) { keep_base[i] = 1; continue; }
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

    int ripped_ops = 0;
    std::vector<uint64_t> base_vals;
    std::unordered_set<uint64_t> old_excl;
    SsaDag base_dag;
    std::vector<int> old_to_new(static_cast<size_t>(N), -1);
    for (int i = 0; i < N; ++i) {
        if (keep_base[i]) {
            old_to_new[i] = static_cast<int>(base_dag.nodes.size());
            DagNode nd = cur.nodes[i];
            if (!nd.is_start) { nd.a = old_to_new[nd.a]; nd.b = old_to_new[nd.b]; }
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
    const int max_plan = std::min(10, ripped_ops + slack);

    GenU64Map excl(base_vals.size() * 4 + 32);
    for (size_t i = 0; i < base_vals.size(); ++i) excl.insert_if_absent(base_vals[i], static_cast<int32_t>(i));
    if (rng.next_double() < 0.70) {
        for (uint64_t fv : old_excl) {
            if (fv != vx && fv != vy) excl.insert_if_absent(fv, -2);
        }
    }
    sc.base_d1.build(base_vals, ctx.vlim, &excl);

    std::vector<ChainStep> best_plan;
    int best_len = max_plan + 1;

    auto record_plan = [&](const std::vector<ChainStep>& p) {
        int l = static_cast<int>(p.size());
        if (l < best_len || (l == best_len && rng.next_double() < 0.45)) {
            best_len = l;
            best_plan = p;
        }
    };

    // 1. Exact B1(vx) cap B1(vy) in base_d1 (3 ops total!)
    std::vector<B1Entry> b1x, b1y;
    build_b1(vx, base_vals, ctx.vlim, b1x);
    build_b1(vy, base_vals, ctx.vlim, b1y);
    sc.b1_tmask_lo.clear(b1x.size() * 2 + 32);
    for (int i = 0; i < static_cast<int>(b1x.size()); ++i) sc.b1_tmask_lo.insert_if_absent(b1x[i].u, i);
    for (const auto& by : b1y) {
        int32_t xi = sc.b1_tmask_lo.find(by.u);
        if (xi < 0) continue;
        int32_t di = sc.base_d1.find(by.u);
        if (di >= 0 && 3 <= best_len) {
            const auto& e = sc.base_d1.entries[static_cast<size_t>(di)];
            record_plan({ChainStep{e.val, e.a, e.b, e.op},
                         make_b1_step(vx, b1x[static_cast<size_t>(xi)]),
                         make_b1_step(vy, by)});
        }
    }

    // 2. Sequential OverlayD1 pair rebuild (vx then vy, AND vy then vx) — uses full 1..6-op Q*M+/-R + B/3 + div!
    auto try_order = [&](uint64_t v1, uint64_t v2) {
        sc.ov.reset(&sc.base_d1, base_vals, ctx.vlim);
        TargetRecipe r1;
        int cap1 = std::min(6, best_len - 1);
        if (cap1 < 1 || !find_deep_recipe(-1, v1, ctx, sc.ov, cap1, sc, r1)) return;
        std::vector<ChainStep> plan;
        for (int k = 0; k < r1.len; ++k) {
            plan.push_back(r1.steps[k]);
            sc.ov.add_value(r1.steps[k].val);
        }
        int cap2 = std::min(6, best_len - static_cast<int>(plan.size()));
        if (cap2 < 1) return;
        TargetRecipe r2;
        if (sc.ov.has_live(v2)) {
            record_plan(plan);
            return;
        }
        if (find_deep_recipe(-1, v2, ctx, sc.ov, cap2, sc, r2)) {
            for (int k = 0; k < r2.len; ++k) plan.push_back(r2.steps[k]);
            if (static_cast<int>(plan.size()) <= best_len) record_plan(plan);
        }
    };
    try_order(vx, vy);
    try_order(vy, vx);

    // 3. Shared GCD / bilinear hub h in base_d1!
    if (best_len > 4) {
        uint64_t g = std::gcd(vx, vy);
        int32_t di = (g >= 8) ? sc.base_d1.find(g) : -1;
        if (di >= 0) {
            const auto& he = sc.base_d1.entries[static_cast<size_t>(di)];
            sc.ov.reset(&sc.base_d1, base_vals, ctx.vlim);
            sc.ov.add_value(he.val);
            TargetRecipe rx, ry;
            if (find_deep_recipe(-1, vx, ctx, sc.ov, std::min(4, best_len - 2), sc, rx)) {
                std::vector<ChainStep> plan = {ChainStep{he.val, he.a, he.b, he.op}};
                for (int k = 0; k < rx.len; ++k) { plan.push_back(rx.steps[k]); sc.ov.add_value(rx.steps[k].val); }
                int rem_c = best_len - static_cast<int>(plan.size());
                if (rem_c >= 1 && find_deep_recipe(-1, vy, ctx, sc.ov, std::min(4, rem_c), sc, ry)) {
                    for (int k = 0; k < ry.len; ++k) plan.push_back(ry.steps[k]);
                    if (static_cast<int>(plan.size()) <= best_len) record_plan(plan);
                }
            }
        }
    }

    if (best_plan.empty()) return false;

    // Reconstruct full DAG: base_dag + best_plan + downstream nodes!
    std::unordered_set<uint64_t> tset(ctx.pz.targets.begin(), ctx.pz.targets.end());
    std::unordered_map<uint64_t, int> v2id;
    v2id.reserve(static_cast<size_t>(N) * 2 + 16);
    for (int i = 0; i < static_cast<int>(base_dag.nodes.size()); ++i) v2id[base_dag.nodes[i].val] = i;
    for (const auto& s : best_plan) {
        if (v2id.count(s.val)) continue;
        auto ita = v2id.find(s.a), itb = v2id.find(s.b);
        if (ita == v2id.end() || itb == v2id.end()) return false;
        uint64_t chk = 0;
        if (!eval_op(s.op, s.a, s.b, ctx.vlim, chk) || chk != s.val) return false;
        int id = static_cast<int>(base_dag.nodes.size());
        v2id[s.val] = id;
        base_dag.nodes.push_back(DagNode{s.val, ita->second, itb->second, s.op, false, tset.count(s.val) > 0});
    }
    if (!v2id.count(vx) || !v2id.count(vy)) return false;

    for (int i = 0; i < N; ++i) {
        if (!is_down[i]) continue;
        uint64_t v = cur.nodes[i].val;
        if (v2id.count(v)) continue;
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
// Move 3: Fast Topological Cross-Recipe Compaction + 2-for-1 Internal Substitution
// ============================================================================

inline bool propose_compact_2for1(const PuzzleCtx& ctx,
                                  const SsaDag& cur,
                                  RepairScratch& sc,
                                  Rng& rng,
                                  SsaDag& out_cand,
                                  int max_pairs = 20) {
    SsaDag tmp = cur;
    if (fast_compact_dag_topological(ctx.pz, tmp, 3) && tmp.num_ops() < cur.num_ops()) {
        out_cand = std::move(tmp);
        return true;
    }

    const int N = static_cast<int>(cur.nodes.size());
    std::vector<int> internals;
    for (int i = 0; i < N; ++i) {
        if (!cur.nodes[i].is_start && !cur.nodes[i].is_target) internals.push_back(i);
    }
    if (internals.size() < 2) return false;

    auto fo = cur.compute_fanout();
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
        if (n_rel > 0 && p < (max_pairs * 4) / 5) {
            auto pr = rel_pairs[rng.next_int(n_rel)];
            u1 = pr.first; u2 = pr.second;
        } else {
            u1 = internals[rng.next_int(static_cast<int>(internals.size()))];
            u2 = internals[rng.next_int(static_cast<int>(internals.size()))];
        }
        if (u1 == u2) continue;
        if (fo[u1] > 4 && fo[u2] > 4) continue;
        if (u1 > u2) std::swap(u1, u2);

        // Fast topological 2-for-1 check: collect values before the FIRST broken consumer!
        int first_dep = -1;
        std::vector<int> deps;
        for (int i = u1 + 1; i < N; ++i) {
            if (i == u2 || cur.nodes[i].is_start) continue;
            int pa = cur.nodes[i].a, pb = cur.nodes[i].b;
            if (pa == u1 || pb == u1 || pa == u2 || pb == u2) {
                if (first_dep < 0) first_dep = i;
                deps.push_back(i);
            }
        }
        if (first_dep < 0 || deps.size() > 5) continue;

        // Values available strictly before `first_dep` (excluding u1, u2)
        std::vector<uint64_t> pre_vals;
        pre_vals.reserve(static_cast<size_t>(first_dep));
        GenU64Map pre_map(static_cast<size_t>(N) * 4 + 32);
        for (int i = 0; i < first_dep; ++i) {
            if (i == u1 || i == u2) continue;
            pre_vals.push_back(cur.nodes[i].val);
            pre_map.insert_if_absent(cur.nodes[i].val, i);
        }
        std::sort(pre_vals.begin(), pre_vals.end());
        pre_vals.erase(std::unique(pre_vals.begin(), pre_vals.end()), pre_vals.end());

        // Candidate replacement w MUST be in B1(dep[0], pre_vals) AND in D1(pre_vals)!
        // Check B1(dep[0]) directly without building all of D1(pre_vals): check if each be.u has a 1-op recipe in pre_vals!
        // Even faster: build B1(dep[0], pre_vals) and only check D1 when pre_vals is moderate, or check B1(be.u, pre_vals) cap pre_map!
        build_b1(cur.nodes[first_dep].val, pre_vals, ctx.vlim, sc.b1_buf);
        int tested = 0;
        for (const auto& be : sc.b1_buf) {
            if (pre_map.find(be.u) >= 0) continue;
            // Check if w = be.u can be computed in 1 op from pre_vals (in O(|pre_vals|) via build_b1!)
            if (++tested > 64) break;
            build_b1(be.u, pre_vals, ctx.vlim, sc.b1_aux);
            ChainStep w_step{};
            bool w_ok = false;
            for (const auto& bw : sc.b1_aux) {
                if (pre_map.find(bw.u) >= 0 && (bw.self_op || pre_map.find(bw.s) >= 0)) {
                    w_step = make_b1_step(be.u, bw);
                    uint64_t chk = 0;
                    if (eval_op(w_step.op, w_step.a, w_step.b, ctx.vlim, chk) && chk == be.u) {
                        w_ok = true;
                        break;
                    }
                }
            }
            if (!w_ok) continue;

            // Try building full DAG replacing {u1, u2} with single node w inserted right before first_dep!
            SsaDag cand;
            cand.nodes.reserve(static_cast<size_t>(N));
            std::vector<int> old_to_new(static_cast<size_t>(N), -1);
            std::vector<uint64_t> alive_v;
            alive_v.reserve(static_cast<size_t>(N));
            GenU64Map alive_m(static_cast<size_t>(N) * 4 + 32);
            bool all_ok = true;

            for (int i = 0; i < N; ++i) {
                if (i == u1 || i == u2) continue;
                if (i == first_dep) {
                    int wa = alive_m.find(w_step.a);
                    int wb = alive_m.find(w_step.b);
                    if (wa < 0 || wb < 0) { all_ok = false; break; }
                    int wid = static_cast<int>(cand.nodes.size());
                    cand.nodes.push_back(DagNode{w_step.val, wa, wb, w_step.op, false,
                                                 ctx.target_to_idx.count(w_step.val) > 0});
                    alive_v.push_back(w_step.val);
                    alive_m.insert_or_assign(w_step.val, wid);
                }
                const auto& nd = cur.nodes[i];
                if (nd.is_start) {
                    int nid = static_cast<int>(cand.nodes.size());
                    old_to_new[i] = nid;
                    cand.nodes.push_back(nd);
                    alive_v.push_back(nd.val);
                    alive_m.insert_or_assign(nd.val, nid);
                } else if (nd.a != u1 && nd.b != u1 && nd.a != u2 && nd.b != u2) {
                    int nid = static_cast<int>(cand.nodes.size());
                    old_to_new[i] = nid;
                    DagNode copy = nd;
                    copy.a = old_to_new[nd.a];
                    copy.b = old_to_new[nd.b];
                    cand.nodes.push_back(copy);
                    alive_v.push_back(copy.val);
                    alive_m.insert_or_assign(copy.val, nid);
                } else {
                    // Must rewire nd.val from alive_v (which now includes w!)
                    bool rew = false;
                    build_b1(nd.val, alive_v, ctx.vlim, sc.b1_aux);
                    for (const auto& br : sc.b1_aux) {
                        int32_t iu = alive_m.find(br.u);
                        if (iu < 0) continue;
                        int32_t is = br.self_op ? iu : alive_m.find(br.s);
                        if (is < 0) continue;
                        int lhs = br.self_op ? iu : (br.u_is_lhs ? iu : is);
                        int rhs = br.self_op ? iu : (br.u_is_lhs ? is : iu);
                        uint64_t chk = 0;
                        if (eval_op(br.op, cand.nodes[lhs].val, cand.nodes[rhs].val, ctx.vlim, chk) &&
                            chk == nd.val) {
                            int nid = static_cast<int>(cand.nodes.size());
                            old_to_new[i] = nid;
                            DagNode copy = nd;
                            copy.a = lhs;
                            copy.b = rhs;
                            copy.op = br.op;
                            cand.nodes.push_back(copy);
                            alive_v.push_back(copy.val);
                            alive_m.insert_or_assign(copy.val, nid);
                            rew = true;
                            break;
                        }
                    }
                    if (!rew) { all_ok = false; break; }
                }
            }
            if (all_ok) {
                cand.prune_dead();
                if (cand.covers_all_targets(ctx.pz) && cand.num_ops() < cur.num_ops()) {
                    out_cand = std::move(cand);
                    return true;
                }
            }
        }
    }
    return false;
}

// Run a reheated SA window starting from `cur` for `window_sec` seconds!
inline void run_sa_window(const PuzzleCtx& ctx,
                          const TrunkSaConfig& cfg,
                          Clock::time_point t_global,
                          double window_sec,
                          bool warm_move_weights,
                          SsaDag& cur,
                          TrunkSaResult& res,
                          RepairScratch& sc,
                          Rng& rng) {
    const auto t_win = Clock::now();
    int cur_peak = 0;
    double cur_E = dag_energy(ctx.pz, cur, cur_peak);
    bool had_uphill_since_best = false;

    const int n_cycles = std::max(1, std::min(10, static_cast<int>(window_sec / 12.0) + 1));
    const double cycle_sec = window_sec / static_cast<double>(n_cycles);

    for (int cyc = 0; cyc < n_cycles && elapsed_sec(t_win) < window_sec &&
                      elapsed_sec(t_global) < cfg.time_limit_sec; ++cyc) {
        if (cyc > 0 && rng.next_double() < 0.55) {
            cur = res.best_dag;
            cur_E = dag_energy(ctx.pz, cur, cur_peak);
            had_uphill_since_best = false;
        }

        const double cyc_t0 = elapsed_sec(t_win);
        while (elapsed_sec(t_win) < window_sec && elapsed_sec(t_global) < cfg.time_limit_sec) {
            double cyc_frac = (elapsed_sec(t_win) - cyc_t0) / std::max(0.5, cycle_sec);
            if (cyc_frac >= 1.0) break;

            const double T = cfg.t_start * std::pow(cfg.t_end / cfg.t_start, cyc_frac);
            const int slack = (T > 0.7) ? 5 : ((T > 0.25) ? 3 : 2);

            // Move probabilities:
            //   Cold: 0:trunk_swap 36%, 1:mega_hub_rr 28%, 2:pair_tdiff 22%, 3:compact_2for1 14%
            //   Warm: 0:trunk_swap 34%, 1:mega_hub_rr 36%, 2:pair_tdiff 20%, 3:compact_2for1 10%
            int roll = rng.next_int(100);
            int mv = 0;
            if (warm_move_weights) {
                mv = (roll < 26) ? 0 : (roll < 56 ? 1 : (roll < 90 ? 2 : 3));
            } else {
                mv = (roll < 28) ? 0 : (roll < 54 ? 1 : (roll < 88 ? 2 : 3));
            }

            ++res.total_steps;
            ++res.moves[mv].proposals;

            SsaDag cand;
            bool ok = false;
            if (mv == 0) {
                ok = propose_trunk_swap(ctx, cur, slack, sc, rng, cand);
            } else if (mv == 1) {
                ok = propose_mega_hub_ruin_recreate(ctx, cur, slack, sc, rng, cand);
            } else if (mv == 2) {
                double r2 = rng.next_double();
                if (r2 < 0.45) {
                    ok = propose_cone_rr(ctx, cur, slack, sc, rng, cand);
                } else if (r2 < 0.75) {
                    ok = propose_target_diff_chain(ctx, cur, slack, sc, rng, cand);
                } else {
                    ok = propose_pair_hub_merge(ctx, cur, slack, sc, rng, cand);
                }
            } else {
                ok = propose_compact_2for1(ctx, cur, sc, rng, cand, 20);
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
            } else if (cand.num_ops() <= res.best_ops + slack + 2 &&
                       cand_peak <= ctx.pz.registers + 6) {
                double prob = std::exp(-dE / std::max(1e-6, T));
                if (rng.next_double() < prob) accept = true;
            }

            if (!accept) continue;

            cur = std::move(cand);
            cur_E = cand_E;
            cur_peak = cand_peak;
            ++res.total_accepted;
            ++res.moves[mv].accepted;
            if (is_uphill) {
                ++res.total_uphill;
                ++res.moves[mv].uphill;
                had_uphill_since_best = true;
            }

            // Try quick topological compaction when hitting a new low!
            if (cur.num_ops() <= res.best_ops) {
                if (fast_compact_dag_topological(ctx.pz, cur, 2)) {
                    cur_E = dag_energy(ctx.pz, cur, cur_peak);
                }
            }

            // Strictly schedule & verify whenever cur beats (or ties with lower peak) best_ops!
            if (cur.num_ops() < res.best_ops ||
                (cur.num_ops() == res.best_ops && cur_peak < res.peak_live)) {
                auto sp = schedule_and_verify_dag(ctx.pz, cur, (cur.num_ops() < res.best_ops), rng.next_u64());
                if (sp.valid &&
                    (sp.ops < res.best_ops || (sp.ops == res.best_ops && sp.peak_live < res.peak_live))) {
                    if (sp.ops < res.best_ops) {
                        int delta = res.best_ops - sp.ops;
                        res.moves[mv].best_impr++;
                        res.moves[mv].ops_saved += delta;
                        if (had_uphill_since_best) {
                            ++res.uphill_cascades;
                            had_uphill_since_best = false;
                        }
                        res.time_to_best_s = elapsed_sec(t_global);
                    }
                    res.best_ops = sp.ops;
                    res.peak_live = sp.peak_live;
                    res.best_json = std::move(sp.json);
                    res.best_dag = cur;
                }
            }
        }
    }
}

}  // namespace detail_tsa2

inline TrunkSaResult run_trunk_sa_v2(const PuzzleCtx& ctx, const TrunkSaConfig& cfg) {
    using namespace detail_tsa2;
    const auto t0 = Clock::now();
    TrunkSaResult res;
    Rng rng(cfg.seed);
    RepairScratch sc;

    if (cfg.warm_start) {
        SsaDag cur;
        if (!program_json_to_ssa_dag(ctx.pz, cfg.init_program_json, cur)) {
            res.elapsed_s = elapsed_sec(t0);
            return res;
        }
        auto sp = schedule_and_verify_dag(ctx.pz, cur, false, cfg.seed);
        if (!sp.valid) {
            res.elapsed_s = elapsed_sec(t0);
            return res;
        }
        res.valid = true;
        res.init_ops = sp.ops;
        res.best_ops = sp.ops;
        res.peak_live = sp.peak_live;
        res.best_json = sp.json;
        res.best_dag = cur;

        double rem_sec = std::max(0.5, cfg.time_limit_sec - elapsed_sec(t0));
        run_sa_window(ctx, cfg, t0, rem_sec, /*warm_move_weights=*/true, cur, res, sc, rng);
        res.elapsed_s = elapsed_sec(t0);
        return res;
    }

    // COLD MODE: Stage 1 Multi-Scale Cold Init -> Multi-Basin Stage 2 TrunkSA-v2!
    const double s1_budget = std::max(2.0, std::min(32.0, cfg.time_limit_sec * cfg.stage1_frac));
    ColdInitSummary s1 = run_stage1_cold_init(ctx, s1_budget, sc, rng);
    res.stage1_elapsed_s = s1.elapsed_s;
    res.stage1_seed1_ops = s1.seed1_best_ops;
    res.stage1_seed2_ops = s1.seed2_best_ops;
    res.stage1_seed3_ops = s1.seed3_best_ops;

    if (s1.basins.empty()) {
        res.elapsed_s = elapsed_sec(t0);
        return res;
    }

    res.valid = true;
    res.init_ops = s1.basins[0].ops;
    res.stage1_best_ops = s1.basins[0].ops;
    res.stage1_best_src = s1.basins[0].source;
    res.best_ops = s1.basins[0].ops;
    res.peak_live = s1.basins[0].peak_live;
    res.best_json = s1.basins[0].json;
    res.best_dag = s1.basins[0].dag;
    res.time_to_best_s = s1.elapsed_s;

    double rem_total = cfg.time_limit_sec - elapsed_sec(t0);
    if (rem_total <= 0.5) {
        res.elapsed_s = elapsed_sec(t0);
        return res;
    }

    // Multi-basin sprint on top up to 3 diverse cold basins (each gets ~12% of remaining budget)
    const int n_sprint = std::min<int>(3, static_cast<int>(s1.basins.size()));
    if (n_sprint >= 2 && rem_total >= 12.0) {
        const double sprint_each = (rem_total * 0.36) / static_cast<double>(n_sprint);
        for (int b = 0; b < n_sprint && elapsed_sec(t0) < cfg.time_limit_sec; ++b) {
            SsaDag cur = s1.basins[static_cast<size_t>(b)].dag;
            run_sa_window(ctx, cfg, t0, sprint_each, /*warm_move_weights=*/false, cur, res, sc, rng);
        }
    }

    // Deep reheated TrunkSA-v2 on overall best basin for the remaining budget!
    double rem_deep = cfg.time_limit_sec - elapsed_sec(t0);
    if (rem_deep > 0.5) {
        SsaDag cur = res.best_dag;
        run_sa_window(ctx, cfg, t0, rem_deep, /*warm_move_weights=*/false, cur, res, sc, rng);
    }

    res.elapsed_s = elapsed_sec(t0);
    return res;
}

}  // namespace tsa2
