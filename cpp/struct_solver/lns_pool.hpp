#pragma once

#include <algorithm>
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

namespace struct_solver {

// ============================================================================
// Iterative Exclusive-Chain Value-Pool LNS Compressor (<= 48 Regs Guaranteed!)
// ============================================================================
// Given a valid compiled program (<= 48 regs), repeatedly removes each target's
// exclusive dependency chain `excl(t)` and re-synthesizes `t` against the FULL
// remaining live pool `V_other` (and its ~50,000-entry 1-op closure Off1(V_other))!
// Every accepted rewrite is STRICTLY shorter AND strictly verified <= 48 regs!

struct PoolOff1Entry {
    u64 key = 0;
    uint16_t a = 0;
    uint16_t b = 0;
    char op = '+';
    uint16_t prio = 0;  // min(use_cnt[a], use_cnt[b]) so shared/non-exclusive recipes win!
};

struct PoolOff1Table {
    std::vector<PoolOff1Entry> slots;
    size_t mask = 0;
    size_t count_ = 0;

    void init(size_t expected) {
        size_t cap = 1024;
        while (cap < expected * 2 + 64) cap <<= 1;
        // Cap table size to 524288 slots (~8 MB) for L3 cache speed
        if (cap > 524288) cap = 524288;
        slots.assign(cap, PoolOff1Entry{});
        mask = cap - 1;
        count_ = 0;
    }

    bool insert(u64 k, uint16_t a, uint16_t b, char op, uint16_t prio) {
        if (k == 0 || (count_ + 1) * 10 >= slots.size() * 7) return false;
        size_t idx = FlatU64Set::hash_u64(k) & mask;
        while (true) {
            auto& s = slots[idx];
            if (s.key == 0) {
                s.key = k; s.a = a; s.b = b; s.op = op; s.prio = prio;
                ++count_;
                return true;
            }
            if (s.key == k) {
                if (prio > s.prio) {
                    s.a = a; s.b = b; s.op = op; s.prio = prio;
                }
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }

    inline const PoolOff1Entry* find(u64 k) const noexcept {
        if (k == 0 || slots.empty()) return nullptr;
        size_t idx = FlatU64Set::hash_u64(k) & mask;
        while (true) {
            const auto& s = slots[idx];
            if (s.key == k) return &s;
            if (s.key == 0) return nullptr;
            idx = (idx + 1) & mask;
        }
    }
};

// Extract the exact value execution DAG from a verified santa2026::Program:
// Returns unique node values (0..N-1) and each non-start node's producer indices (pa, pb).
struct ExecutedDag {
    std::vector<u64> vals;
    std::vector<uint8_t> is_start;
    std::vector<int> pa;  // -1 for starts or self-div unit
    std::vector<int> pb;
    std::vector<int> use_cnt;
    std::unordered_map<u64, int> val_to_first_node;
    std::vector<int> step_node;  // instruction k -> node id
};

inline ExecutedDag trace_program_dag(const santa2026::Puzzle& puzzle,
                                     const std::vector<santa2026::Instruction>& prog) {
    ExecutedDag d;
    const int nS = static_cast<int>(puzzle.starting_values.size());
    const int nP = static_cast<int>(prog.size());
    d.vals.reserve(static_cast<size_t>(nS + nP));
    d.is_start.reserve(static_cast<size_t>(nS + nP));
    d.pa.reserve(static_cast<size_t>(nS + nP));
    d.pb.reserve(static_cast<size_t>(nS + nP));
    d.use_cnt.assign(static_cast<size_t>(nS + nP), 0);
    d.step_node.resize(static_cast<size_t>(nP), -1);

    std::vector<int> reg_node(static_cast<size_t>(puzzle.registers), -1);
    std::vector<u64> reg_val(static_cast<size_t>(puzzle.registers), 0);

    for (int k = 0; k < nS; ++k) {
        u64 v = static_cast<u64>(puzzle.starting_values[static_cast<size_t>(k)]);
        int nid = static_cast<int>(d.vals.size());
        d.vals.push_back(v);
        d.is_start.push_back(1);
        d.pa.push_back(-1);
        d.pb.push_back(-1);
        reg_node[static_cast<size_t>(k)] = nid;
        reg_val[static_cast<size_t>(k)] = v;
        if (!d.val_to_first_node.count(v)) d.val_to_first_node[v] = nid;
    }

    for (int k = 0; k < nP; ++k) {
        const auto& ins = prog[static_cast<size_t>(k)];
        int na = reg_node[static_cast<size_t>(ins.i)];
        int nb = reg_node[static_cast<size_t>(ins.j)];
        u64 va = reg_val[static_cast<size_t>(ins.i)];
        u64 vb = reg_val[static_cast<size_t>(ins.j)];
        u64 res = 0;
        if (ins.op == '+') res = va + vb;
        else if (ins.op == '-') res = va - vb;
        else if (ins.op == '*') res = va * vb;
        else res = va / vb;

        int nid = static_cast<int>(d.vals.size());
        d.vals.push_back(res);
        d.is_start.push_back(0);
        d.pa.push_back(na);
        d.pb.push_back(nb);
        if (na >= 0) d.use_cnt[static_cast<size_t>(na)]++;
        if (nb >= 0 && nb != na) d.use_cnt[static_cast<size_t>(nb)]++;
        reg_node[static_cast<size_t>(ins.d)] = nid;
        reg_val[static_cast<size_t>(ins.d)] = res;
        d.step_node[static_cast<size_t>(k)] = nid;
        if (!d.val_to_first_node.count(res)) d.val_to_first_node[res] = nid;
    }
    return d;
}

// Re-synthesize a single target X in strictly <= max_new_ops using V_other (cost 0) and FullOff1 (cost 1).
// Appends new intermediate values + X into `new_vals_out` and returns exact op count (or -1 if none <= max_new_ops).
inline int lns_resynth_target(u64 X,
                              u64 limit,
                              int max_new_ops,
                              const std::vector<u64>& all_vals,
                              const std::vector<uint8_t>& is_excl,
                              const std::vector<int>& v_other_ids,
                              const FlatU64Set& v_other_set,
                              const PoolOff1Table& off1,
                              const std::vector<u64>& off1_divs_valid,
                              std::vector<u64>& new_vals_out) {
    new_vals_out.clear();
    if (max_new_ops <= 0 || X == 0 || X > limit) return -1;
    if (v_other_set.contains(X)) return 0;

    auto find_valid_off1 = [&](u64 val) -> const PoolOff1Entry* {
        const PoolOff1Entry* e = off1.find(val);
        if (e != nullptr && !is_excl[e->a] && !is_excl[e->b]) return e;
        return nullptr;
    };

    // --- 1-op check: X in ValidOff1 ---
    if (find_valid_off1(X) != nullptr) {
        new_vals_out.push_back(X);
        return 1;
    }
    if (max_new_ops == 1) return -1;

    // --- 2-op check: X = u op c  or  X = q * c +- r (all in V_other) ---
    struct LnsDirect {
        int cost = 99;
        u64 mid = 0;   // intermediate value in ValidOff1 (or q*c when kind==2)
        u64 c = 0;     // operand in V_other
        int kind = 0;  // 0=direct, 1=mid op c (mid in off1), 2=q*c +- r (q,c,r in V_other)
    };

    auto check_direct_2 = [&](u64 x) -> LnsDirect {
        if (v_other_set.contains(x)) return LnsDirect{0, 0, 0, 0};
        if (find_valid_off1(x) != nullptr) return LnsDirect{1, x, 0, 0};

        for (int cid : v_other_ids) {
            u64 c = all_vals[static_cast<size_t>(cid)];
            u64 u = 0;
            if (safe_sub(x, c, limit, u) && find_valid_off1(u) != nullptr) {
                return LnsDirect{2, u, c, 1};
            }
            if (safe_add(x, c, limit, u) && find_valid_off1(u) != nullptr) {
                return LnsDirect{2, u, c, 1};
            }
            if (c > x && safe_sub(c, x, limit, u) && find_valid_off1(u) != nullptr) {
                return LnsDirect{2, u, c, 1};
            }
            if (c > 1 && x % c == 0 && find_valid_off1(x / c) != nullptr) {
                return LnsDirect{2, x / c, c, 1};
            }
            u128 p = static_cast<u128>(x) * c;
            if (c > 1 && p <= limit && find_valid_off1(static_cast<u64>(p)) != nullptr) {
                return LnsDirect{2, static_cast<u64>(p), c, 1};
            }
            // Also check x = q * c +- r with q, r BOTH in V_other!
            if (c >= 4 && x > c) {
                u64 q = x / c;
                u64 r = x - q * c;
                if (r > 0 && v_other_set.contains(q) && v_other_set.contains(r)) {
                    return LnsDirect{2, q * c, r, 2};
                }
                if (r > 0) {
                    u64 r2 = c - r;
                    u128 hi = static_cast<u128>(q + 1) * c;
                    if (hi <= limit && v_other_set.contains(q + 1) && v_other_set.contains(r2)) {
                        return LnsDirect{2, static_cast<u64>(hi), r2, 2};
                    }
                }
            }
        }
        return LnsDirect{99, 0, 0, 0};
    };

    {
        LnsDirect d2 = check_direct_2(X);
        if (d2.cost <= 2 && d2.cost <= max_new_ops) {
            if (d2.cost == 2) new_vals_out.push_back(d2.mid);
            new_vals_out.push_back(X);
            return d2.cost;
        }
    }
    if (max_new_ops == 2) return -1;

    // --- Backwards Beam Search over V_other (cost 0) + ValidOff1 (cost 1) ---
    struct LStep {
        u64 cur = 0;
        u64 child = 0;
        u64 d = 1;       // 0 => square child*child!
        u64 r = 0;       // offset in V_other U ValidOff1 (or H for factored)
        int sgn = 0;     // +1: val+r, -1: val-r, -2: r-val, 0: exact
        u64 aux_h = 0;   // optional intermediate H = v +- d_off for factored hub!
        int parent = -1;
        int ops_so_far = 0;
    };

    const int beam_width = 20;
    const int max_depth = std::min(max_new_ops, 9);

    std::vector<LStep> arena;
    arena.reserve(static_cast<size_t>(beam_width * (max_depth + 2) * 2));
    arena.push_back(LStep{X, X, 1, 0, 0, 0, -1, 0});

    std::vector<int> frontier = {0};
    std::unordered_map<u64, int> best_seen;
    best_seen.reserve(2048);
    best_seen[X] = 0;

    int best_total = max_new_ops + 1;
    int best_term_node = -1;
    LnsDirect best_term_dir;

    auto h_rem = [](u64 v) -> double {
        if (v <= 1) return 0.0;
        return 0.135 * std::log2(static_cast<double>(v));
    };

    // Sort V_other values into big divisors (>= 2) and small shifts (<= 8192)
    std::vector<u64> vo_vals;
    vo_vals.reserve(v_other_ids.size());
    for (int id : v_other_ids) vo_vals.push_back(all_vals[static_cast<size_t>(id)]);
    std::sort(vo_vals.begin(), vo_vals.end());
    vo_vals.erase(std::unique(vo_vals.begin(), vo_vals.end()), vo_vals.end());

    for (int depth = 0; depth < max_depth && !frontier.empty(); ++depth) {
        struct CN {
            double prio;
            LStep st;
        };
        std::vector<CN> next_cands;
        next_cands.reserve(frontier.size() * 96);

        auto consider = [&](int pnode, u64 cur_val, u64 child_val, u64 d, u64 r, int sgn, u64 aux_h, int add_ops) {
            if (child_val == 0 || child_val > limit) return;
            int ncost = arena[static_cast<size_t>(pnode)].ops_so_far + add_ops;
            if (ncost >= best_total) return;
            auto it = best_seen.find(child_val);
            if (it != best_seen.end() && it->second <= ncost) return;

            LnsDirect dh = check_direct_2(child_val);
            if (dh.cost <= 2 && ncost + dh.cost < best_total) {
                int nid = static_cast<int>(arena.size());
                arena.push_back(LStep{cur_val, child_val, d, r, sgn, aux_h, pnode, ncost});
                best_seen[child_val] = ncost;
                best_total = ncost + dh.cost;
                best_term_node = nid;
                best_term_dir = dh;
                return;
            }
            if (ncost + 3 >= best_total) return;
            next_cands.push_back({static_cast<double>(ncost) + h_rem(child_val),
                                  LStep{cur_val, child_val, d, r, sgn, aux_h, pnode, ncost}});
        };

        for (size_t fi = 0; fi < frontier.size(); ++fi) {
            int pnode = frontier[fi];
            u64 cur = arena[static_cast<size_t>(pnode)].child;
            int base_ops = arena[static_cast<size_t>(pnode)].ops_so_far;
            if (base_ops + 1 >= best_total) continue;

            // Move L1 + L2 + L3: Sweep ALL V_other values (free = cost 0!)
            for (u64 v : vo_vals) {
                if (v == cur) continue;
                // Exact division cur / v (+1 op)
                if (v >= 2 && v < cur && cur % v == 0) {
                    consider(pnode, cur, cur / v, v, 0, 0, 0, 1);
                }
                // Diff jump |cur - v| (+1 op) when close!
                if (v >= cur / 8 && v <= cur * 2) {
                    u64 diff = (cur > v) ? (cur - v) : (v - cur);
                    if (diff > 0 && diff < cur / 3) {
                        if (cur > v) consider(pnode, cur, diff, 1, v, +1, 0, 1);
                        else consider(pnode, cur, diff, 1, v, -2, 0, 1);
                    }
                }
                // Modulo lookup cur = q * v +- r where r in V_other (+2 ops) or ValidOff1 (+3 ops)!
                if (v >= 8 && v < cur * 2) {
                    u64 q = cur / v;
                    u64 rem = cur - q * v;
                    if (q >= 1 && rem > 0) {
                        if (v_other_set.contains(rem)) {
                            consider(pnode, cur, q, v, rem, +1, 0, 2);
                        } else if (find_valid_off1(rem) != nullptr) {
                            consider(pnode, cur, q, v, rem, +1, 0, 3);
                        }
                    }
                    if (rem > 0) {
                        u64 rem2 = v - rem;
                        u128 hi = static_cast<u128>(q + 1) * v;
                        if (hi <= limit) {
                            if (v_other_set.contains(rem2)) {
                                consider(pnode, cur, q + 1, v, rem2, -1, 0, 2);
                            } else if (find_valid_off1(rem2) != nullptr) {
                                consider(pnode, cur, q + 1, v, rem2, -1, 0, 3);
                            }
                        }
                    }
                    // Factored Hidden-Hub: cur = q * (v +- d_off) with exact e==0!
                    if (v >= 128 && q >= 2 && rem > 0) {
                        u64 q_round = (rem * 2 > v) ? (q + 1) : q;
                        if (q_round >= 2 && cur % q_round == 0) {
                            u64 H = cur / q_round;
                            u64 ad = (H > v) ? (H - v) : (v - H);
                            if (ad > 0 && ad < v / 4) {
                                int dc = v_other_set.contains(ad) ? 0 : (find_valid_off1(ad) != nullptr ? 1 : 99);
                                if (dc <= 1) {
                                    // H = v +- ad (1 + dc ops), cur = q_round * H (+1 op)!
                                    consider(pnode, cur, q_round, H, ad, (H > v) ? +1 : -1, v, 2 + dc);
                                }
                            }
                        }
                    }
                }
            }

            // Move L4: Near-square cur = s^2 +- r (with r in {0} U V_other U ValidOff1)
            if (cur >= 64) {
                u64 s = isqrt_u64(cur);
                if (s >= 4) {
                    u64 r1 = cur - s * s;
                    if (r1 == 0) consider(pnode, cur, s, 0, 0, 0, 0, 1);
                    else if (v_other_set.contains(r1)) consider(pnode, cur, s, 0, r1, +1, 0, 2);
                    else if (find_valid_off1(r1) != nullptr) consider(pnode, cur, s, 0, r1, +1, 0, 3);
                    u128 sq2 = static_cast<u128>(s + 1) * (s + 1);
                    if (sq2 <= limit) {
                        u64 r2 = static_cast<u64>(sq2) - cur;
                        if (r2 > 0) {
                            if (v_other_set.contains(r2)) consider(pnode, cur, s + 1, 0, r2, -1, 0, 2);
                            else if (find_valid_off1(r2) != nullptr) consider(pnode, cur, s + 1, 0, r2, -1, 0, 3);
                        }
                    }
                }
            }

            // Move L5: Meet-in-the-Middle Off1(V_other) divisor sweep (top 6 frontier nodes!)
            if (cur >= 512 && fi < 6 && base_ops + 3 < best_total) {
                for (u64 m : off1_divs_valid) {
                    if (m >= cur * 2) continue;
                    u64 q = cur / m;
                    u64 rem = cur - q * m;
                    if (rem == 0) {
                        if (q >= 1) consider(pnode, cur, q, m, 0, 0, 0, 2);
                        continue;
                    }
                    if (q >= 1) {
                        if (v_other_set.contains(rem)) {
                            consider(pnode, cur, q, m, rem, +1, 0, 3);
                        } else if (m >= 4096 && find_valid_off1(rem) != nullptr) {
                            consider(pnode, cur, q, m, rem, +1, 0, 4);
                        }
                    }
                    u64 rem2 = m - rem;
                    u128 hi = static_cast<u128>(q + 1) * m;
                    if (hi <= limit) {
                        if (v_other_set.contains(rem2)) {
                            consider(pnode, cur, q + 1, m, rem2, -1, 0, 3);
                        } else if (m >= 4096 && find_valid_off1(rem2) != nullptr) {
                            consider(pnode, cur, q + 1, m, rem2, -1, 0, 4);
                        }
                    }
                }
            }
        }

        if (next_cands.empty()) break;
        std::sort(next_cands.begin(), next_cands.end(), [](const CN& a, const CN& b) {
            if (std::fabs(a.prio - b.prio) > 1e-9) return a.prio < b.prio;
            return a.st.child < b.st.child;
        });

        frontier.clear();
        frontier.reserve(static_cast<size_t>(beam_width));
        for (auto& cn : next_cands) {
            if (static_cast<int>(frontier.size()) >= beam_width) break;
            u64 ch = cn.st.child;
            auto it = best_seen.find(ch);
            if (it != best_seen.end() && it->second <= cn.st.ops_so_far) continue;
            if (cn.st.ops_so_far + 2 >= best_total) continue;
            best_seen[ch] = cn.st.ops_so_far;
            int nid = static_cast<int>(arena.size());
            arena.push_back(std::move(cn.st));
            frontier.push_back(nid);
        }
    }

    if (best_term_node < 0 || best_total > max_new_ops) return -1;

    // Collect every newly created intermediate value along the winning chain!
    std::unordered_set<u64> added;
    auto push_val = [&](u64 v) {
        if (v >= 1 && v <= limit && !v_other_set.contains(v) && added.insert(v).second) {
            new_vals_out.push_back(v);
        }
    };

    // Terminal base value + optional 2-op mid
    u64 base_val = arena[static_cast<size_t>(best_term_node)].child;
    if (best_term_dir.cost == 1) {
        push_val(base_val);
    } else if (best_term_dir.cost == 2) {
        push_val(best_term_dir.mid);
        push_val(base_val);
    }

    std::vector<LStep> chain;
    for (int idx = best_term_node; idx > 0; idx = arena[static_cast<size_t>(idx)].parent) {
        chain.push_back(arena[static_cast<size_t>(idx)]);
    }
    for (const auto& st : chain) {
        if (st.aux_h > 0) {
            // Factored hub: H = aux_h +- r, cur = child * H
            if (st.r > 0) push_val(st.r);
            push_val(st.d);  // st.d == H!
            push_val(st.cur);
            continue;
        }
        if (st.r > 0) push_val(st.r);
        if (st.d == 0) {
            u64 sq = st.child * st.child;
            push_val(sq);
            push_val(st.cur);
        } else {
            if (st.d > 1) {
                push_val(st.d);
                push_val(st.child * st.d);
            }
            push_val(st.cur);
        }
    }
    push_val(X);
    return static_cast<int>(new_vals_out.size());
}

// Run Iterative Exclusive-Chain LNS Compression on an already-valid CompiledProgram!
// Strictly monotonic in ops, strictly <= 48 registers at every accepted move!
inline void compress_program_lns(const santa2026::Puzzle& puzzle,
                                 CompiledProgram& best,
                                 double budget_ms = 220.0,
                                 u64 seed = 1001,
                                 bool verbose = false) {
    if (!best.valid || best.ops <= static_cast<int>(puzzle.targets.size()) + 1) return;

    auto t0 = std::chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);
    u64 limit = static_cast<u64>(puzzle.value_limit);

    std::vector<u64> targets;
    targets.reserve(puzzle.targets.size());
    for (int64_t v : puzzle.targets) targets.push_back(static_cast<u64>(v));
    std::sort(targets.begin(), targets.end());
    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());

    PoolOff1Table off1;
    std::vector<u64> off1_divs_all;

    for (int pass = 0; pass < 3 && elapsed_ms() < budget_ms; ++pass) {
        bool improved_any = false;
        ExecutedDag dag = trace_program_dag(puzzle, best.program);
        const int N = static_cast<int>(dag.vals.size());
        if (N > 620) break;  // keep Off1 build < 2ms

        // Build FullOff1(dag.vals) ONCE per DAG state!
        auto rebuild_off1 = [&]() {
            const int M = static_cast<int>(dag.vals.size());
            // Deduplicate node indices by value (keep highest use_cnt representative per unique value)
            std::unordered_map<u64, int> best_rep;
            best_rep.reserve(static_cast<size_t>(M * 2));
            for (int i = 0; i < M; ++i) {
                auto it = best_rep.find(dag.vals[static_cast<size_t>(i)]);
                if (it == best_rep.end() || dag.use_cnt[static_cast<size_t>(i)] > dag.use_cnt[static_cast<size_t>(it->second)]) {
                    best_rep[dag.vals[static_cast<size_t>(i)]] = i;
                }
            }
            std::vector<int> reps;
            reps.reserve(best_rep.size());
            for (auto& [val, id] : best_rep) { (void)val; reps.push_back(id); }
            std::sort(reps.begin(), reps.end(), [&](int a, int b) {
                return dag.vals[static_cast<size_t>(a)] < dag.vals[static_cast<size_t>(b)];
            });

            // Cap pairwise table inputs to 260 highest-leverage values (all <= 1e7 + highest use_cnt)
            if (reps.size() > 260) {
                std::sort(reps.begin(), reps.end(), [&](int a, int b) {
                    bool sa = dag.vals[static_cast<size_t>(a)] <= 10000000ULL;
                    bool sb = dag.vals[static_cast<size_t>(b)] <= 10000000ULL;
                    if (sa != sb) return sa > sb;
                    if (dag.use_cnt[static_cast<size_t>(a)] != dag.use_cnt[static_cast<size_t>(b)]) {
                        return dag.use_cnt[static_cast<size_t>(a)] > dag.use_cnt[static_cast<size_t>(b)];
                    }
                    return dag.vals[static_cast<size_t>(a)] < dag.vals[static_cast<size_t>(b)];
                });
                reps.resize(260);
                std::sort(reps.begin(), reps.end(), [&](int a, int b) {
                    return dag.vals[static_cast<size_t>(a)] < dag.vals[static_cast<size_t>(b)];
                });
            }

            const size_t nr = reps.size();
            off1.init(nr * nr * 2 + 128);
            off1_divs_all.clear();
            off1_divs_all.reserve(2048);

            for (size_t i = 0; i < nr; ++i) {
                int ia = reps[i];
                u64 a = dag.vals[static_cast<size_t>(ia)];
                uint16_t ua = static_cast<uint16_t>(std::min(65535, dag.use_cnt[static_cast<size_t>(ia)] + (dag.is_start[static_cast<size_t>(ia)] ? 50 : 0)));
                for (size_t j = i; j < nr; ++j) {
                    int ib = reps[j];
                    u64 b = dag.vals[static_cast<size_t>(ib)];
                    uint16_t ub = static_cast<uint16_t>(std::min(65535, dag.use_cnt[static_cast<size_t>(ib)] + (dag.is_start[static_cast<size_t>(ib)] ? 50 : 0)));
                    uint16_t pr = std::min(ua, ub);
                    u64 r = 0;
                    if (safe_add(a, b, limit, r)) {
                        if (off1.insert(r, static_cast<uint16_t>(ia), static_cast<uint16_t>(ib), '+', pr) &&
                            r >= 256 && r <= 100000000ULL && off1_divs_all.size() < 4000) {
                            off1_divs_all.push_back(r);
                        }
                    }
                    if (b > a && safe_sub(b, a, limit, r)) {
                        if (off1.insert(r, static_cast<uint16_t>(ib), static_cast<uint16_t>(ia), '-', pr) &&
                            r >= 256 && r <= 100000000ULL && off1_divs_all.size() < 4000) {
                            off1_divs_all.push_back(r);
                        }
                    }
                    if (safe_mul(a, b, limit, r)) {
                        if (off1.insert(r, static_cast<uint16_t>(ia), static_cast<uint16_t>(ib), '*', pr) &&
                            r >= 256 && r <= 100000000ULL && off1_divs_all.size() < 4000) {
                            off1_divs_all.push_back(r);
                        }
                    }
                    if (a > 0 && b % a == 0 && safe_div(b, a, limit, r)) {
                        off1.insert(r, static_cast<uint16_t>(ib), static_cast<uint16_t>(ia), '/', pr);
                    }
                }
            }
            // Subsample off1_divs_all to 180 well-spread high-leverage divisors for L5 MitM!
            std::sort(off1_divs_all.rbegin(), off1_divs_all.rend());
            if (off1_divs_all.size() > 180) {
                std::vector<u64> samp;
                samp.reserve(180);
                for (size_t i = 0; i < 60; ++i) samp.push_back(off1_divs_all[i]);
                size_t rem = off1_divs_all.size() - 60;
                for (size_t i = 0; i < 120; ++i) samp.push_back(off1_divs_all[60 + (i * rem) / 120]);
                off1_divs_all = std::move(samp);
            }
        };

        rebuild_off1();

        // Compute exclusive chain size for every target and sort descending (crush worst targets FIRST!)
        struct TargetWork {
            u64 t;
            int excl_cnt;
        };
        std::vector<TargetWork> twork;
        twork.reserve(targets.size());

        auto compute_keep_mask = [&](u64 skip_t, std::vector<uint8_t>& keep_node) -> int {
            const int M = static_cast<int>(dag.vals.size());
            keep_node.assign(static_cast<size_t>(M), 0);
            std::vector<int> stack;
            stack.reserve(static_cast<size_t>(M));
            for (int i = 0; i < M; ++i) {
                if (dag.is_start[static_cast<size_t>(i)]) keep_node[static_cast<size_t>(i)] = 1;
            }
            for (u64 ot : targets) {
                if (ot == skip_t) continue;
                auto it = dag.val_to_first_node.find(ot);
                if (it != dag.val_to_first_node.end() && !keep_node[static_cast<size_t>(it->second)]) {
                    keep_node[static_cast<size_t>(it->second)] = 1;
                    stack.push_back(it->second);
                }
            }
            while (!stack.empty()) {
                int u = stack.back();
                stack.pop_back();
                int a = dag.pa[static_cast<size_t>(u)];
                int b = dag.pb[static_cast<size_t>(u)];
                if (a >= 0 && !keep_node[static_cast<size_t>(a)]) {
                    keep_node[static_cast<size_t>(a)] = 1;
                    stack.push_back(a);
                }
                if (b >= 0 && !keep_node[static_cast<size_t>(b)]) {
                    keep_node[static_cast<size_t>(b)] = 1;
                    stack.push_back(b);
                }
            }
            int excl = 0;
            for (int i = 0; i < M; ++i) {
                if (!keep_node[static_cast<size_t>(i)]) ++excl;
            }
            return excl;
        };

        std::vector<uint8_t> keep_tmp;
        for (u64 t : targets) {
            int ec = compute_keep_mask(t, keep_tmp);
            if (ec >= 2) twork.push_back({t, ec});
        }
        std::sort(twork.begin(), twork.end(), [](const TargetWork& a, const TargetWork& b) {
            return a.excl_cnt > b.excl_cnt;
        });

        for (const auto& tw : twork) {
            if (elapsed_ms() >= budget_ms) break;
            std::vector<uint8_t> keep_node;
            int cur_excl = compute_keep_mask(tw.t, keep_node);
            if (cur_excl < 2) continue;

            const int M = static_cast<int>(dag.vals.size());
            std::vector<uint8_t> is_excl(static_cast<size_t>(M), 0);
            std::vector<int> v_other_ids;
            v_other_ids.reserve(static_cast<size_t>(M));
            FlatU64Set v_other_set;
            v_other_set.init(static_cast<size_t>(M) + 16);

            for (int i = 0; i < M; ++i) {
                if (keep_node[static_cast<size_t>(i)]) {
                    if (v_other_set.insert(dag.vals[static_cast<size_t>(i)])) {
                        v_other_ids.push_back(i);
                    }
                } else {
                    is_excl[static_cast<size_t>(i)] = 1;
                }
            }

            // Filter off1_divs_all to entries valid in V_other
            std::vector<u64> valid_divs;
            valid_divs.reserve(off1_divs_all.size());
            for (u64 d : off1_divs_all) {
                const auto* e = off1.find(d);
                if (e != nullptr && !is_excl[e->a] && !is_excl[e->b]) valid_divs.push_back(d);
            }

            std::vector<u64> new_vals;
            int got = lns_resynth_target(tw.t, limit, cur_excl - 1, dag.vals, is_excl,
                                         v_other_ids, v_other_set, off1, valid_divs, new_vals);
            if (got < 0 || got >= cur_excl) continue;

            // Assemble candidate value set = V_other U new_vals and verify <= 48 regs!
            std::vector<u64> cand_vals;
            cand_vals.reserve(v_other_ids.size() + new_vals.size());
            for (int id : v_other_ids) cand_vals.push_back(dag.vals[static_cast<size_t>(id)]);
            for (u64 nv : new_vals) cand_vals.push_back(nv);

            auto pruned = prune_value_set(spec, cand_vals);
            // Quick Fast schedule check via reg_sched::try_schedule_48 (~0.5ms!)
            auto sr = reg_sched::try_schedule_48(spec, pruned, 0, seed + static_cast<u64>(pass * 1000) + tw.t);
            if (!sr.feasible && cur_excl - got >= 3 && elapsed_ms() < budget_ms * 0.90) {
                // Allow brief Thorough check on high-gain (>= 3 ops) rewrites!
                reg_sched::ScheduleOptions topts;
                topts.mode = reg_sched::Mode::Thorough;
                topts.target_registers = spec.num_registers;
                topts.early_stop_at_target = true;
                topts.allow_cross_recipes = (pruned.size() <= 700);
                topts.prune_dead_nodes = true;
                topts.minimize_peak_strictly = true;
                topts.max_recomputations = 0;
                topts.time_budget_ms = 25.0;
                topts.seed = seed + tw.t;
                topts.verify = true;
                topts.check_competition_limits = true;
                sr = reg_sched::schedule_value_set(spec, pruned, topts);
            }

            if (sr.feasible && sr.verified && sr.num_instructions < best.ops) {
                auto prog = convert_program(sr.program);
                auto vr = santa2026::verify_program(puzzle, prog, true);
                if (vr.valid && vr.length < best.ops) {
                    if (verbose) {
                        std::cerr << "   [LNS p" << pass << "] T=" << tw.t
                                  << " " << best.ops << " -> " << vr.length
                                  << " (-" << (best.ops - vr.length) << ", pk=" << vr.peak_live_regs << ")\n";
                    }
                    best.ops = vr.length;
                    best.peak_regs = vr.peak_live_regs;
                    best.program = std::move(prog);
                    best.value_set = std::move(pruned);
                    if (best.strategy.find("+lns") == std::string::npos) best.strategy += "+lns";
                    improved_any = true;

                    // Refresh traced DAG and Off1 table immediately for chained gains!
                    dag = trace_program_dag(puzzle, best.program);
                    if (static_cast<int>(dag.vals.size()) <= 460) {
                        rebuild_off1();
                    } else {
                        break;
                    }
                }
            }
        }
        if (!improved_any) break;
    }
}

}  // namespace struct_solver
