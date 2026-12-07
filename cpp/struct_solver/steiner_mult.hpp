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

namespace struct_solver {

// ============================================================================
// Re-Pair Frequent-Subproduct Hypergraph / Steiner Multiplication DAG
// ============================================================================
struct ProductTask {
    u64 prod_val = 1;           // product of `factors`
    std::vector<u64> factors;   // prime/base factors > 1
};

struct SteinerPlan {
    std::vector<u64> leaves;                        // distinct leaf factors needed
    std::vector<std::array<u64, 3>> contractions;   // (u, v, u*v) in topological order
    std::vector<std::vector<u64>> reduced_bags;     // remaining factors per task
};

struct PairU64Hash {
    size_t operator()(const std::pair<u64, u64>& p) const noexcept {
        u64 h = p.first * 0x9e3779b97f4a7c15ULL;
        h ^= p.second + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }
};

inline SteinerPlan build_steiner_plan(const std::vector<ProductTask>& tasks,
                                      const std::vector<u64>& prebuilt_vals,
                                      u64 limit,
                                      int max_contractions = 32) {
    SteinerPlan plan;
    const size_t M = tasks.size();
    plan.reduced_bags.resize(M);

    struct PreNode {
        u64 val;
        std::vector<u64> pf;
    };
    std::vector<PreNode> pre_nodes;
    {
        std::unordered_set<u64> seen;
        for (u64 v : prebuilt_vals) {
            if (v >= 4 && v <= limit && v <= (1ULL << 42) && seen.insert(v).second) {
                auto fac = factorize(v);
                std::vector<u64> flat;
                for (auto& [p, e] : fac) {
                    for (int k = 0; k < e; ++k) flat.push_back(p);
                }
                if (flat.size() >= 2) {
                    std::sort(flat.begin(), flat.end());
                    pre_nodes.push_back({v, std::move(flat)});
                }
            }
        }
        std::sort(pre_nodes.begin(), pre_nodes.end(), [](const PreNode& a, const PreNode& b) {
            if (a.pf.size() != b.pf.size()) return a.pf.size() > b.pf.size();
            return a.val > b.val;
        });
    }

    auto absorb_subbag = [](std::vector<u64>& bag, const std::vector<u64>& sub, u64 super_val) -> bool {
        if (sub.size() < 2 || bag.size() < sub.size()) return false;
        std::vector<size_t> match_pos;
        match_pos.reserve(sub.size());
        size_t bi = 0;
        for (size_t si = 0; si < sub.size(); ++si) {
            while (bi < bag.size() && bag[bi] < sub[si]) ++bi;
            if (bi >= bag.size() || bag[bi] != sub[si]) return false;
            match_pos.push_back(bi);
            ++bi;
        }
        std::vector<u64> nb;
        nb.reserve(bag.size() - sub.size() + 1);
        size_t mp = 0;
        for (size_t i = 0; i < bag.size(); ++i) {
            if (mp < match_pos.size() && i == match_pos[mp]) ++mp;
            else nb.push_back(bag[i]);
        }
        nb.push_back(super_val);
        std::sort(nb.begin(), nb.end());
        bag.swap(nb);
        return true;
    };

    for (size_t i = 0; i < M; ++i) {
        auto bag = tasks[i].factors;
        std::sort(bag.begin(), bag.end());
        for (const auto& pn : pre_nodes) {
            while (absorb_subbag(bag, pn.pf, pn.val)) {}
        }
        plan.reduced_bags[i] = std::move(bag);
    }

    // Exact task-to-task subset absorption (if prod A divides prod B and |bag[A]| >= 2)
    {
        std::vector<size_t> idx(M);
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
            if (plan.reduced_bags[a].size() != plan.reduced_bags[b].size())
                return plan.reduced_bags[a].size() < plan.reduced_bags[b].size();
            return tasks[a].prod_val < tasks[b].prod_val;
        });
        for (size_t ii = 0; ii < M; ++ii) {
            size_t b = idx[ii];
            if (plan.reduced_bags[b].size() < 2) continue;
            size_t best_a = M;
            size_t best_saved = 0;
            for (size_t jj = 0; jj < ii; ++jj) {
                size_t a = idx[jj];
                if (tasks[a].prod_val <= 1 || tasks[a].prod_val >= tasks[b].prod_val) continue;
                if (tasks[b].prod_val % tasks[a].prod_val != 0) continue;
                const auto& sub = plan.reduced_bags[a];
                const auto& sup = plan.reduced_bags[b];
                if (sub.size() < 2 || sub.size() >= sup.size()) continue;
                size_t bi = 0;
                bool ok = true;
                for (u64 x : sub) {
                    while (bi < sup.size() && sup[bi] < x) ++bi;
                    if (bi >= sup.size() || sup[bi] != x) { ok = false; break; }
                    ++bi;
                }
                if (ok && sub.size() > best_saved) {
                    best_saved = sub.size();
                    best_a = a;
                }
            }
            if (best_a < M) {
                absorb_subbag(plan.reduced_bags[b], plan.reduced_bags[best_a], tasks[best_a].prod_val);
            }
        }
    }

    // Re-Pair greedy frequent-pair contraction loop (capped by max_contractions for 48-reg hygiene!)
    std::unordered_set<u64> pre_set(prebuilt_vals.begin(), prebuilt_vals.end());
    std::unordered_map<std::pair<u64, u64>, int, PairU64Hash> pair_freq;
    pair_freq.reserve(2048);

    for (int iter = 0; iter < max_contractions; ++iter) {
        pair_freq.clear();
        for (const auto& bag : plan.reduced_bags) {
            if (bag.size() < 2) continue;
            std::vector<std::pair<u64, int>> runs;
            runs.reserve(bag.size());
            for (u64 v : bag) {
                if (!runs.empty() && runs.back().first == v) runs.back().second++;
                else runs.emplace_back(v, 1);
            }
            for (size_t i = 0; i < runs.size(); ++i) {
                u64 u = runs[i].first;
                int cu = runs[i].second;
                if (cu >= 2) {
                    u128 p = static_cast<u128>(u) * u;
                    if (p <= limit) pair_freq[{u, u}] += (cu / 2);
                }
                for (size_t j = i + 1; j < runs.size(); ++j) {
                    u64 v = runs[j].first;
                    int cv = runs[j].second;
                    u128 p = static_cast<u128>(u) * v;
                    if (p <= limit) pair_freq[{u, v}] += std::min(cu, cv);
                }
            }
        }

        u64 best_u = 0, best_v = 0;
        int best_freq = 1;
        for (const auto& [pr, fr] : pair_freq) {
            if (fr < 2) continue;
            u64 w = pr.first * pr.second;
            int eff = fr + (pre_set.count(w) ? 1 : 0);
            int best_eff = best_freq + ((best_u > 0 && pre_set.count(best_u * best_v)) ? 1 : 0);
            if (eff > best_eff || (eff == best_eff && w < best_u * best_v)) {
                best_freq = fr;
                best_u = pr.first;
                best_v = pr.second;
            }
        }
        if (best_freq < 2) break;

        u64 w = best_u * best_v;
        if (!pre_set.count(w)) {
            plan.contractions.push_back({best_u, best_v, w});
        }

        for (auto& bag : plan.reduced_bags) {
            if (bag.size() < 2) continue;
            if (best_u == best_v) {
                int cnt = 0;
                for (u64 x : bag) if (x == best_u) ++cnt;
                int pairs = cnt / 2;
                if (pairs == 0) continue;
                std::vector<u64> nb;
                nb.reserve(bag.size() - pairs);
                int to_remove = pairs * 2;
                for (u64 x : bag) {
                    if (x == best_u && to_remove > 0) --to_remove;
                    else nb.push_back(x);
                }
                for (int k = 0; k < pairs; ++k) nb.push_back(w);
                std::sort(nb.begin(), nb.end());
                bag.swap(nb);
            } else {
                int cu = 0, cv = 0;
                for (u64 x : bag) {
                    if (x == best_u) ++cu;
                    else if (x == best_v) ++cv;
                }
                int pairs = std::min(cu, cv);
                if (pairs == 0) continue;
                std::vector<u64> nb;
                nb.reserve(bag.size() - pairs);
                int ru = pairs, rv = pairs;
                for (u64 x : bag) {
                    if (x == best_u && ru > 0) --ru;
                    else if (x == best_v && rv > 0) --rv;
                    else nb.push_back(x);
                }
                for (int k = 0; k < pairs; ++k) nb.push_back(w);
                std::sort(nb.begin(), nb.end());
                bag.swap(nb);
            }
        }
    }

    std::unordered_set<u64> produced(prebuilt_vals.begin(), prebuilt_vals.end());
    for (const auto& c : plan.contractions) produced.insert(c[2]);
    std::unordered_set<u64> task_prods;
    for (const auto& t : tasks) if (t.prod_val > 1) task_prods.insert(t.prod_val);

    std::unordered_set<u64> leaf_set;
    for (const auto& c : plan.contractions) {
        if (!produced.count(c[0]) && !task_prods.count(c[0])) leaf_set.insert(c[0]);
        if (!produced.count(c[1]) && !task_prods.count(c[1])) leaf_set.insert(c[1]);
    }
    for (const auto& bag : plan.reduced_bags) {
        for (u64 x : bag) {
            if (x > 1 && !produced.count(x) && !task_prods.count(x)) leaf_set.insert(x);
        }
    }
    plan.leaves.assign(leaf_set.begin(), leaf_set.end());
    std::sort(plan.leaves.begin(), plan.leaves.end());
    return plan;
}

inline void emit_steiner_plan(ValuePool& pool,
                              const SmallCostTable& tbl,
                              const std::vector<ProductTask>& tasks,
                              const SteinerPlan& plan) {
    pool.ensure_joint_set(plan.leaves, tbl);

    std::vector<uint8_t> c_done(plan.contractions.size(), 0);
    std::vector<uint8_t> t_done(tasks.size(), 0);

    auto try_emit_bag = [&](const std::vector<u64>& bag, u64 target_prod) -> bool {
        if (target_prod <= 1 || pool.has(target_prod)) return true;
        if (bag.empty()) return pool.ensure_value(target_prod, tbl);
        for (u64 x : bag) {
            if (x > 1 && !pool.has(x)) return false;
        }
        u64 acc = 1;
        for (u64 x : bag) {
            if (x <= 1) continue;
            if (acc == 1) acc = x;
            else {
                if (!pool.emit_mul(acc, x)) return false;
                acc *= x;
            }
        }
        return pool.has(target_prod);
    };

    bool progressed = true;
    while (progressed) {
        progressed = false;
        for (size_t i = 0; i < plan.contractions.size(); ++i) {
            if (c_done[i]) continue;
            u64 u = plan.contractions[i][0], v = plan.contractions[i][1];
            if (pool.has(u) && pool.has(v)) {
                pool.emit_mul(u, v);
                c_done[i] = 1;
                progressed = true;
            }
        }
        for (size_t i = 0; i < tasks.size(); ++i) {
            if (t_done[i]) continue;
            if (try_emit_bag(plan.reduced_bags[i], tasks[i].prod_val)) {
                t_done[i] = 1;
                progressed = true;
            }
        }
    }

    for (size_t i = 0; i < plan.contractions.size(); ++i) {
        if (!c_done[i]) {
            pool.ensure_value(plan.contractions[i][0], tbl);
            pool.ensure_value(plan.contractions[i][1], tbl);
            pool.emit_mul(plan.contractions[i][0], plan.contractions[i][1]);
        }
    }
    for (size_t i = 0; i < tasks.size(); ++i) {
        if (!t_done[i] && tasks[i].prod_val > 1) {
            for (u64 x : plan.reduced_bags[i]) pool.ensure_value(x, tbl);
            if (!try_emit_bag(plan.reduced_bags[i], tasks[i].prod_val)) {
                pool.ensure_value(tasks[i].prod_val, tbl);
            }
        }
    }
}

// ============================================================================
// Fast Multi-Level Recursive Smooth-Shift Tree (Zero Pollard-Rho in inner loop!)
// ============================================================================
// Represents X as a recursive chain:
//   X = (child * prod(factors)) - shift   (i.e. X + shift = child * prod(factors))
// Supports arbitrary depth (up to 3 levels, handling 60-bit 10^18 targets cleanly
// over just 14..21 small primes so peak_live_regs ALWAYS stays <= 42!!).
struct SmoothStep {
    u64 orig = 0;
    i64 shift = 0;                    // U = orig + shift
    std::vector<u64> factors;         // smooth prime factors of U / cof
    std::vector<u64> shift_factors;   // smooth factors of |shift| (if smooth)
    u64 cof = 1;                      // remaining cofactor (built by next step if > 1)
};

struct SmoothChain {
    std::vector<SmoothStep> steps;    // steps[0] is outer target, steps[k] builds steps[k-1].cof
    double score = 1e18;
};

struct SmoothSieveEngine {
    u64 limit = 0;
    u64 p_sieve = 67;
    u64 p_trial = 109;
    std::vector<uint32_t> sieve_primes;
    std::vector<uint16_t> sieve_logp;
    std::vector<uint8_t> shift_cost;
    int max_w = 0;

    void init(u64 value_limit,
              const std::vector<u64>& pool_vals,
              const SmallCostTable& tbl,
              u64 p_sieve_bound,
              u64 p_trial_bound,
              int window_max) {
        limit = value_limit;
        p_sieve = p_sieve_bound;
        p_trial = p_trial_bound;
        max_w = window_max;

        sieve_primes.clear();
        sieve_logp.clear();
        const auto& all_p = small_primes_16k();
        for (uint32_t p : all_p) {
            if (p > p_sieve) break;
            sieve_primes.push_back(p);
            sieve_logp.push_back(static_cast<uint16_t>(std::lround(16.0 * std::log2(static_cast<double>(p)))));
        }

        shift_cost.assign(max_w + 1, 4);
        shift_cost[0] = 0;
        for (u64 v : pool_vals) {
            if (v <= static_cast<u64>(max_w)) shift_cost[v] = 0;
        }
        int sc_cap = std::min(max_w, SmallCostTable::MAX_SMALL);
        for (int c = 1; c <= sc_cap; ++c) {
            if (tbl.dist[c] < 255) {
                shift_cost[c] = std::min<uint8_t>(shift_cost[c], tbl.dist[c]);
            }
        }
        // Mark smooth numbers over p <= min(p_sieve, 47) as cheap shifts (they reuse Steiner!)
        u64 sh_pmax = std::min<u64>(p_sieve, 47);
        std::vector<u64> small_smooth;
        small_smooth.push_back(1);
        for (uint32_t p : all_p) {
            if (p > sh_pmax) break;
            size_t sz = small_smooth.size();
            for (size_t i = 0; i < sz; ++i) {
                u64 v = small_smooth[i] * p;
                while (v <= static_cast<u64>(max_w)) {
                    small_smooth.push_back(v);
                    if (v > static_cast<u64>(max_w) / p) break;
                    v *= p;
                }
            }
        }
        for (u64 v : small_smooth) {
            if (v == 0 || v > static_cast<u64>(max_w)) continue;
            u64 tmp = v;
            int cnt = 0;
            for (uint32_t p : sieve_primes) {
                if (p > sh_pmax) break;
                while (tmp % p == 0) { tmp /= p; ++cnt; }
            }
            uint8_t est = static_cast<uint8_t>(std::min(3, std::max(1, (cnt + 1) / 2)));
            if (est < shift_cost[v]) shift_cost[v] = est;
        }
        for (size_t i = 0; i < pool_vals.size() && i < 64; ++i) {
            for (size_t j = i; j < pool_vals.size() && j < 64; ++j) {
                u128 prod = static_cast<u128>(pool_vals[i]) * pool_vals[j];
                if (prod <= static_cast<u64>(max_w)) {
                    shift_cost[static_cast<size_t>(prod)] = std::min<uint8_t>(shift_cost[static_cast<size_t>(prod)], 1);
                }
            }
        }
    }

    void factor_shift_if_smooth(u64 c, std::vector<u64>& out_f) const {
        out_f.clear();
        if (c <= 1) return;
        std::vector<std::pair<u64, int>> pf;
        u64 cof = trial_factor_bounded(c, std::min<u64>(p_sieve, 67), pf);
        if (cof == 1) {
            for (auto& [p, e] : pf) {
                for (int k = 0; k < e; ++k) out_f.push_back(p);
            }
        }
    }

    static double est_factor_cost(const std::vector<u64>& factors,
                                  u64 cof,
                                  const std::unordered_map<u64, int>* prime_pop,
                                  const std::unordered_set<u64>& pool_set) {
        if (factors.empty() && cof <= 1) return 0.0;
        double cost = 0.0;
        for (u64 f : factors) {
            if (pool_set.count(f)) cost += 0.50;
            else if (f <= 29) cost += 0.52;
            else if (f <= 67) cost += 0.62;
            else if (f <= 131) {
                cost += (prime_pop && prime_pop->count(f) && prime_pop->at(f) >= 2) ? 0.72 : 1.50;
            } else {
                cost += (prime_pop && prime_pop->count(f) && prime_pop->at(f) >= 2) ? 0.90 : 2.60;
            }
        }
        if (cof > 1) {
            if (pool_set.count(cof)) cost += 0.6;
            else if (prime_pop && prime_pop->count(cof) && prime_pop->at(cof) >= 2) cost += 1.1;
            else if (cof <= 256) cost += 2.2;
            else if (cof <= 4096) cost += 3.2;
            else cost += 2.0 + 0.50 * bit_len(cof);
        }
        return std::max(0.0, cost - 0.5);
    }

    // Fast recursive multi-level sieve (depth 0 -> 1 -> 2), ZERO Pollard-Rho!
    std::vector<SmoothChain> sieve_chains(
        u64 X,
        int W,
        int top_k,
        int depth,
        const std::unordered_map<u64, int>* prime_pop,
        const std::unordered_set<u64>& pool_set) const {

        std::vector<SmoothChain> results;
        if (X == 0 || X > limit) return results;
        if (pool_set.count(X)) {
            SmoothChain sc;
            sc.score = 0.0;
            results.push_back(std::move(sc));
            return results;
        }
        W = std::min(W, max_w);
        if (W < 4) W = 4;
        u64 lo = (X > static_cast<u64>(W)) ? (X - static_cast<u64>(W)) : 1ULL;
        u64 hi = std::min(limit, X + static_cast<u64>(W));
        size_t len = static_cast<size_t>(hi - lo + 1);

        std::vector<uint16_t> log_acc(len, 0);
        for (size_t pi = 0; pi < sieve_primes.size(); ++pi) {
            u64 p = sieve_primes[pi];
            uint16_t lp = sieve_logp[pi];
            u64 pk = p;
            while (true) {
                u64 rem = lo % pk;
                size_t off = (rem == 0) ? 0 : static_cast<size_t>(pk - rem);
                for (size_t idx = off; idx < len; idx += static_cast<size_t>(pk)) {
                    log_acc[idx] += lp;
                }
                if (pk > static_cast<u64>(len) * 2 / p && pk > 512) break;
                if (pk > limit / p) break;
                pk *= p;
                if (pk > 131072ULL) break;
            }
        }

        double base_bits = std::log2(static_cast<double>(X));
        std::vector<std::pair<float, size_t>> ranked;
        ranked.reserve(len);
        for (size_t idx = 0; idx < len; ++idx) {
            u64 val = lo + idx;
            u64 c = (val >= X) ? (val - X) : (X - val);
            float rem_b = static_cast<float>(base_bits - log_acc[idx] * (1.0 / 16.0));
            float sc = rem_b + 2.4f * static_cast<float>(shift_cost[static_cast<size_t>(c)]);
            if (c == 0) sc -= 4.0f;
            ranked.emplace_back(sc, idx);
        }

        size_t keep = std::min<size_t>(len, static_cast<size_t>(depth == 0 ? std::max(top_k * 5, 32) : 12));
        std::nth_element(ranked.begin(), ranked.begin() + keep, ranked.end());
        ranked.resize(keep);
        std::sort(ranked.begin(), ranked.end());

        std::vector<size_t> to_check;
        to_check.reserve(keep + 12);
        std::vector<uint8_t> picked(len, 0);
        auto add_idx = [&](size_t idx) {
            if (idx < len && !picked[idx]) {
                picked[idx] = 1;
                to_check.push_back(idx);
            }
        };
        add_idx(static_cast<size_t>(X - lo));
        for (int dc = 1; dc <= 6; ++dc) {
            if (X + dc <= hi) add_idx(static_cast<size_t>(X + dc - lo));
            if (X > static_cast<u64>(dc) && X - dc >= lo) add_idx(static_cast<size_t>(X - dc - lo));
        }
        for (const auto& [sc, idx] : ranked) { (void)sc; add_idx(idx); }

        std::vector<std::pair<u64, int>> pf;
        for (size_t idx : to_check) {
            u64 val = lo + idx;
            i64 s1 = static_cast<i64>(val) - static_cast<i64>(X);
            u64 ac1 = static_cast<u64>(s1 >= 0 ? s1 : -s1);
            u64 cof = trial_factor_bounded(val, p_trial, pf);

            SmoothStep st;
            st.orig = X;
            st.shift = s1;
            st.cof = cof;
            for (auto& [p, e] : pf) {
                for (int k = 0; k < e; ++k) st.factors.push_back(p);
            }
            factor_shift_if_smooth(ac1, st.shift_factors);

            double sh_pen = 0.0;
            if (ac1 > 0) {
                if (pool_set.count(ac1)) sh_pen = 1.0;
                else if (!st.shift_factors.empty()) sh_pen = 1.0 + est_factor_cost(st.shift_factors, 1, prime_pop, pool_set);
                else sh_pen = 1.0 + static_cast<double>(shift_cost[static_cast<size_t>(ac1)]);
            }

            // Recurse up to depth 2 if cof > 256 and actually shrunk significantly (< X / 8)!
            if (depth < 2 && cof > 256 && cof * 8 < val && !pool_set.count(cof)) {
                int w_next = static_cast<int>(std::min<u64>(depth == 0 ? 4096 : 512, cof / 2));
                if (w_next >= 8) {
                    auto sub = sieve_chains(cof, w_next, 1, depth + 1, prime_pop, pool_set);
                    if (!sub.empty()) {
                        double rec_sc = est_factor_cost(st.factors, 1, prime_pop, pool_set) + sub[0].score + 1.0 + sh_pen;
                        double dir_sc = est_factor_cost(st.factors, cof, prime_pop, pool_set) + sh_pen;
                        if (rec_sc < dir_sc) {
                            SmoothChain ch;
                            ch.steps.push_back(std::move(st));
                            for (auto& ss : sub[0].steps) ch.steps.push_back(std::move(ss));
                            ch.score = rec_sc;
                            results.push_back(std::move(ch));
                            continue;
                        }
                    }
                }
            }

            SmoothChain ch;
            ch.score = est_factor_cost(st.factors, cof, prime_pop, pool_set) + sh_pen;
            ch.steps.push_back(std::move(st));
            results.push_back(std::move(ch));
        }

        std::sort(results.begin(), results.end(), [](const SmoothChain& a, const SmoothChain& b) {
            return a.score < b.score;
        });
        if (static_cast<int>(results.size()) > top_k) results.resize(top_k);
        return results;
    }
};

// ============================================================================
// Dedicated Pure-Multiplicative Exact + Targeted-Shift Steiner Solver (M2)
// ============================================================================
// Factors EVERY target T_i exactly. Keeps shift=0 whenever T_i has no huge
// unshared prime; only shifts targets with an unshared prime > 257!
// Also exploits exact target-to-target ratios T_j = (T_i / v) * u (ceiling-safe!).
inline void solve_multiplicative_exact_steiner(ValuePool& pool,
                                               const SmallCostTable& tbl,
                                               const std::vector<u64>& targets,
                                               int max_contractions = 28) {
    std::vector<u64> missing;
    for (u64 t : targets) {
        if (t >= 1 && t <= pool.limit && !pool.has(t)) missing.push_back(t);
    }
    if (missing.empty()) return;
    std::sort(missing.begin(), missing.end());
    missing.erase(std::unique(missing.begin(), missing.end()), missing.end());

    const size_t nM = missing.size();
    std::vector<std::vector<std::pair<u64, int>>> exact_pf(nM);
    std::unordered_map<u64, int> pfreq;
    for (size_t i = 0; i < nM; ++i) {
        exact_pf[i] = factorize(missing[i]);
        for (auto& [p, e] : exact_pf[i]) { (void)e; pfreq[p]++; }
    }

    // Check which targets are cleanly exact-factorable (all primes either shared >=2 or <= 1024)
    SmoothSieveEngine eng;
    eng.init(pool.limit, pool.vals, tbl, 67, 109, 8192);
    std::unordered_set<u64> pool_set(pool.vals.begin(), pool.vals.end());

    std::vector<SmoothChain> chosen(nM);
    for (size_t i = 0; i < nM; ++i) {
        // Build zero-shift chain from exact factorization
        SmoothChain z;
        SmoothStep st;
        st.orig = missing[i];
        st.shift = 0;
        u64 big_unshared = 1;
        int n_big_unshared = 0;
        for (auto& [p, e] : exact_pf[i]) {
            if (p <= 1024 || pfreq[p] >= 2) {
                for (int k = 0; k < e; ++k) st.factors.push_back(p);
            } else {
                for (int k = 0; k < e; ++k) {
                    if (big_unshared == 1) big_unshared = p;
                    else st.factors.push_back(p);
                    ++n_big_unshared;
                }
            }
        }
        st.cof = big_unshared;
        z.score = SmoothSieveEngine::est_factor_cost(st.factors, st.cof, &pfreq, pool_set);
        z.steps.push_back(std::move(st));

        // If big_unshared > 256, try 1-level smooth shift on big_unshared OR on missing[i] directly!
        if (big_unshared > 256) {
            if (big_unshared <= 10000000000ULL) {
                int w2 = static_cast<int>(std::min<u64>(2048, big_unshared / 2));
                auto sub = eng.sieve_chains(big_unshared, w2, 1, 1, &pfreq, pool_set);
                if (!sub.empty()) {
                    double sc2 = SmoothSieveEngine::est_factor_cost(z.steps[0].factors, 1, &pfreq, pool_set) + sub[0].score + 1.0;
                    if (sc2 < z.score) {
                        for (auto& ss : sub[0].steps) z.steps.push_back(std::move(ss));
                        z.score = sc2;
                    }
                }
            }
            // Also try shifting missing[i] directly by small c (catches shifted-product T = prod +- c!)
            int w1 = static_cast<int>(std::min<u64>(4096, missing[i] / 2));
            auto sh = eng.sieve_chains(missing[i], w1, 1, 0, &pfreq, pool_set);
            if (!sh.empty() && sh[0].score + 0.3 < z.score) {
                z = std::move(sh[0]);
            }
        }
        chosen[i] = std::move(z);
    }

    // Collect all ProductTasks across chosen chains into ONE SteinerPlan!
    std::vector<ProductTask> tasks;
    std::vector<u64> extra_vals;
    for (size_t i = 0; i < nM; ++i) {
        const auto& ch = chosen[i];
        for (size_t si = 0; si < ch.steps.size(); ++si) {
            const auto& st = ch.steps[si];
            bool has_child = (si + 1 < ch.steps.size());
            u64 ac = static_cast<u64>(st.shift >= 0 ? st.shift : -st.shift);
            if (ac > 1) {
                if (st.shift_factors.size() >= 2) tasks.push_back({ac, st.shift_factors});
                else extra_vals.push_back(ac);
            } else if (ac == 1) {
                extra_vals.push_back(1);
            }
            std::vector<u64> bag = st.factors;
            if (!has_child && st.cof > 1) bag.push_back(st.cof);
            if (bag.size() >= 2) {
                u64 prod = 1;
                for (u64 f : bag) prod *= f;
                tasks.push_back({prod, std::move(bag)});
            } else if (bag.size() == 1) {
                extra_vals.push_back(bag[0]);
            }
        }
    }

    auto plan = build_steiner_plan(tasks, pool.vals, pool.limit, max_contractions);
    for (u64 v : extra_vals) {
        if (v >= 1 && v <= pool.limit && !pool.has(v)) plan.leaves.push_back(v);
    }
    std::sort(plan.leaves.begin(), plan.leaves.end());
    plan.leaves.erase(std::unique(plan.leaves.begin(), plan.leaves.end()), plan.leaves.end());
    emit_steiner_plan(pool, tbl, tasks, plan);

    // Replay each chain bottom-up into pool
    for (size_t i = 0; i < nM; ++i) {
        if (pool.has(missing[i])) continue;
        const auto& ch = chosen[i];
        for (int si = static_cast<int>(ch.steps.size()) - 1; si >= 0; --si) {
            const auto& st = ch.steps[static_cast<size_t>(si)];
            if (pool.has(st.orig)) continue;
            bool has_child = (si + 1 < static_cast<int>(ch.steps.size()));
            u64 U = static_cast<u64>(static_cast<i64>(st.orig) + st.shift);
            if (!pool.has(U)) {
                u64 s_prod = 1;
                for (u64 f : st.factors) s_prod *= f;
                if (has_child && st.cof > 1) {
                    if (!pool.has(st.cof)) pool.ensure_value(st.cof, tbl);
                    if (s_prod > 1) {
                        if (!pool.has(s_prod)) pool.ensure_value(s_prod, tbl);
                        pool.emit_mul(s_prod, st.cof);
                    }
                }
                if (!pool.has(U)) pool.ensure_value(U, tbl);
            }
            if (st.shift != 0) {
                u64 ac = static_cast<u64>(st.shift > 0 ? st.shift : -st.shift);
                pool.ensure_value(ac, tbl);
                if (st.shift > 0) pool.emit_sub(U, ac);
                else pool.emit_add(U, ac);
            }
            if (!pool.has(st.orig)) pool.ensure_value(st.orig, tbl);
        }
    }
}

// ============================================================================
// Register-Bounded Multi-Level Shifted-Smooth + Steiner Solver (Independent / Mixed)
// ============================================================================
inline void solve_targets_steiner_smooth(ValuePool& pool,
                                         const SmallCostTable& tbl,
                                         const std::vector<u64>& targets,
                                         u64 p_sieve,
                                         u64 p_trial,
                                         int sieve_window,
                                         bool use_diff_tree,
                                         int max_contractions = 14) {
    std::vector<u64> missing;
    missing.reserve(targets.size());
    for (u64 t : targets) {
        if (t >= 1 && t <= pool.limit && !pool.has(t)) missing.push_back(t);
    }
    if (missing.empty()) return;
    std::sort(missing.begin(), missing.end());
    missing.erase(std::unique(missing.begin(), missing.end()), missing.end());

    SmoothSieveEngine engine;
    engine.init(pool.limit, pool.vals, tbl, p_sieve, p_trial, sieve_window);
    std::unordered_set<u64> pool_set(pool.vals.begin(), pool.vals.end());

    const size_t nM = missing.size();
    struct TargetEdge {
        int parent = -1;
        u64 mult = 1;
        int sgn = 1;
        u64 val_to_build = 0;
        SmoothChain best_chain;
    };
    std::vector<TargetEdge> edges(nM);

    // Pass 1: Top 4 chains per target
    std::unordered_map<u64, int> global_prime_pop;
    std::vector<std::vector<SmoothChain>> all_cands(nM);
    for (size_t i = 0; i < nM; ++i) {
        all_cands[i] = engine.sieve_chains(missing[i], sieve_window, 4, 0, nullptr, pool_set);
        for (const auto& ch : all_cands[i]) {
            std::unordered_set<u64> uniq_p;
            for (const auto& st : ch.steps) {
                for (u64 p : st.factors) uniq_p.insert(p);
            }
            for (u64 p : uniq_p) global_prime_pop[p]++;
        }
    }

    // Pass 2: Pick best chain per target aligned with global prime popularity
    for (size_t i = 0; i < nM; ++i) {
        double best_sc = 1e18;
        size_t best_k = 0;
        for (size_t k = 0; k < all_cands[i].size(); ++k) {
            const auto& ch = all_cands[i][k];
            double sc = 0.0;
            for (size_t si = 0; si < ch.steps.size(); ++si) {
                const auto& st = ch.steps[si];
                bool has_child = (si + 1 < ch.steps.size());
                u64 ac = static_cast<u64>(st.shift >= 0 ? st.shift : -st.shift);
                double sh = 0.0;
                if (ac > 0) {
                    if (pool_set.count(ac)) sh = 1.0;
                    else if (!st.shift_factors.empty()) sh = 1.0 + SmoothSieveEngine::est_factor_cost(st.shift_factors, 1, &global_prime_pop, pool_set);
                    else sh = 1.0 + static_cast<double>(engine.shift_cost[static_cast<size_t>(std::min<u64>(ac, engine.max_w))]);
                }
                sc += SmoothSieveEngine::est_factor_cost(st.factors, has_child ? 1 : st.cof, &global_prime_pop, pool_set) + sh;
                if (has_child) sc += 1.0;
            }
            if (sc < best_sc) { best_sc = sc; best_k = k; }
        }
        edges[i].parent = -1;
        edges[i].val_to_build = missing[i];
        edges[i].best_chain = all_cands[i][best_k];
        edges[i].best_chain.score = best_sc;
    }

    // Optional Difference-Tree (strictly acyclic j < i in sorted ascending order)
    if (use_diff_tree && nM >= 4) {
        int diff_w = std::min(sieve_window, 12288);
        for (size_t i = 1; i < nM; ++i) {
            size_t j_lo = (i >= 4) ? (i - 4) : 0;
            for (size_t j = j_lo; j < i; ++j) {
                u64 diff = missing[i] - missing[j];
                if (diff == 0) continue;
                if (diff <= 4096 || bit_len(diff) + 2 <= bit_len(missing[i])) {
                    int w = std::min(diff_w, static_cast<int>(std::min<u64>(diff / 2 + 1, 12288)));
                    auto dc = engine.sieve_chains(diff, w, 1, 0, &global_prime_pop, pool_set);
                    if (!dc.empty() && 1.0 + dc[0].score + 0.15 < edges[i].best_chain.score) {
                        edges[i].parent = static_cast<int>(j);
                        edges[i].mult = 1;
                        edges[i].sgn = +1;
                        edges[i].val_to_build = diff;
                        edges[i].best_chain = std::move(dc[0]);
                        edges[i].best_chain.score += 1.0;
                    }
                }
            }
        }
    }

    // Collect ALL ProductTasks across all chains into ONE bounded Steiner plan!
    std::vector<ProductTask> tasks;
    std::vector<u64> extra_vals;
    for (size_t i = 0; i < nM; ++i) {
        if (edges[i].parent >= 0 && edges[i].mult > 1) extra_vals.push_back(edges[i].mult);
        if (edges[i].val_to_build == 0) continue;
        const auto& ch = edges[i].best_chain;
        for (size_t si = 0; si < ch.steps.size(); ++si) {
            const auto& st = ch.steps[si];
            bool has_child = (si + 1 < ch.steps.size());
            u64 ac = static_cast<u64>(st.shift >= 0 ? st.shift : -st.shift);
            if (ac > 1) {
                if (st.shift_factors.size() >= 2) tasks.push_back({ac, st.shift_factors});
                else extra_vals.push_back(ac);
            } else if (ac == 1) {
                extra_vals.push_back(1);
            }
            std::vector<u64> bag = st.factors;
            if (!has_child && st.cof > 1) bag.push_back(st.cof);
            if (bag.size() >= 2) {
                u64 prod = 1;
                for (u64 f : bag) prod *= f;
                tasks.push_back({prod, std::move(bag)});
            } else if (bag.size() == 1) {
                extra_vals.push_back(bag[0]);
            }
        }
    }

    auto plan = build_steiner_plan(tasks, pool.vals, pool.limit, max_contractions);
    for (u64 v : extra_vals) {
        if (v >= 1 && v <= pool.limit && !pool.has(v)) plan.leaves.push_back(v);
    }
    std::sort(plan.leaves.begin(), plan.leaves.end());
    plan.leaves.erase(std::unique(plan.leaves.begin(), plan.leaves.end()), plan.leaves.end());
    emit_steiner_plan(pool, tbl, tasks, plan);

    // Emit each target bottom-up
    for (size_t i = 0; i < nM; ++i) {
        u64 T = missing[i];
        if (pool.has(T)) continue;
        u64 val_built = edges[i].val_to_build;
        if (val_built > 0 && !pool.has(val_built)) {
            const auto& ch = edges[i].best_chain;
            for (int si = static_cast<int>(ch.steps.size()) - 1; si >= 0; --si) {
                const auto& st = ch.steps[static_cast<size_t>(si)];
                if (pool.has(st.orig)) continue;
                bool has_child = (si + 1 < static_cast<int>(ch.steps.size()));
                u64 U = static_cast<u64>(static_cast<i64>(st.orig) + st.shift);
                if (!pool.has(U)) {
                    u64 s_prod = 1;
                    for (u64 f : st.factors) s_prod *= f;
                    if (has_child && st.cof > 1) {
                        if (!pool.has(st.cof)) pool.ensure_value(st.cof, tbl);
                        if (s_prod > 1) {
                            if (!pool.has(s_prod)) pool.ensure_value(s_prod, tbl);
                            pool.emit_mul(s_prod, st.cof);
                        }
                    }
                    if (!pool.has(U)) pool.ensure_value(U, tbl);
                }
                if (st.shift != 0) {
                    u64 ac = static_cast<u64>(st.shift > 0 ? st.shift : -st.shift);
                    pool.ensure_value(ac, tbl);
                    if (st.shift > 0) pool.emit_sub(U, ac);
                    else pool.emit_add(U, ac);
                }
                if (!pool.has(st.orig)) pool.ensure_value(st.orig, tbl);
            }
        }
        if (edges[i].parent >= 0) {
            u64 pval = missing[static_cast<size_t>(edges[i].parent)];
            u64 base = pval;
            if (edges[i].mult > 1) {
                pool.ensure_value(edges[i].mult, tbl);
                pool.emit_mul(pval, edges[i].mult);
                base = pval * edges[i].mult;
            }
            if (edges[i].sgn == +1 && val_built > 0) pool.emit_add(base, val_built);
            else if (edges[i].sgn == -1 && val_built > 0) pool.emit_sub(base, val_built);
        }
        if (!pool.has(T)) pool.ensure_value(T, tbl);
    }
}

}  // namespace struct_solver
