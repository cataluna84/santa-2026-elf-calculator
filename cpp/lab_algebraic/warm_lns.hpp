#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <queue>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common.hpp"

namespace lab_alg {

struct WarmLnsResult {
    std::string id;
    int head_ops = -1;
    int final_ops = -1;
    int delta = 0;
    int peak_regs = 0;
    int div_ops = 0;
    int subsets_tested_1t = 0;
    int subsets_tested_2t = 0;
    int subsets_tested_hub = 0;
    int max_freed_1t = 0;
    int max_freed_2t = 0;
    int wins_accepted = 0;
    int wins_using_div = 0;
    int wins_using_b3 = 0;
    double elapsed_sec = 0.0;
    std::string final_prog_json;
};

struct DagNode {
    uint64_t val = 0;
    bool is_sv = false;
    bool is_target = false;
    int p1 = -1;
    int p2 = -1;
};

// Build exact dependency DAG from a verified program JSON.
inline bool build_dag_from_program(const PuzzleData& pz,
                                   const std::string& prog_json,
                                   std::vector<DagNode>& nodes,
                                   U64Map<int>& val_to_idx) {
    nodes.clear();
    val_to_idx.clear();
    std::vector<santa2026::Instruction> prog;
    std::string err;
    if (!santa2026::parse_program_json(prog_json, prog, err)) return false;

    U64Set tg_set(pz.targets.begin(), pz.targets.end());
    std::vector<uint64_t> regs(static_cast<size_t>(pz.registers), 0);
    std::vector<int> reg_node(static_cast<size_t>(pz.registers), -1);

    for (size_t i = 0; i < pz.sv.size(); ++i) {
        uint64_t v = pz.sv[i];
        int idx = static_cast<int>(nodes.size());
        nodes.push_back({v, true, tg_set.count(v) > 0, -1, -1});
        val_to_idx[v] = idx;
        regs[i] = v;
        reg_node[i] = idx;
    }

    for (const auto& ins : prog) {
        uint64_t a = regs[static_cast<size_t>(ins.i)];
        uint64_t b = regs[static_cast<size_t>(ins.j)];
        int pa = reg_node[static_cast<size_t>(ins.i)];
        int pb = reg_node[static_cast<size_t>(ins.j)];
        uint64_t res = 0;
        bool ok = false;
        if (ins.op == '+') ok = safe_add(a, b, pz.vl, res);
        else if (ins.op == '-') ok = safe_sub(a, b, pz.vl, res);
        else if (ins.op == '*') ok = safe_mul(a, b, pz.vl, res);
        else if (ins.op == '/') ok = safe_div(a, b, pz.vl, res);
        if (!ok) return false;
        int idx = -1;
        auto it = val_to_idx.find(res);
        if (it != val_to_idx.end()) {
            idx = it->second;
        } else {
            idx = static_cast<int>(nodes.size());
            nodes.push_back({res, false, tg_set.count(res) > 0, pa, pb});
            val_to_idx[res] = idx;
        }
        regs[static_cast<size_t>(ins.d)] = res;
        reg_node[static_cast<size_t>(ins.d)] = idx;
    }
    return true;
}

// Compute exact Base(S) = all sv + all nodes needed to compute targets NOT in drop_targets.
// Freed ops = (total non-sv nodes) - (non-sv nodes in Base(S)).
inline void compute_base_and_freed(const std::vector<DagNode>& nodes,
                                   const U64Set& drop_targets,
                                   std::vector<uint64_t>& base_vals,
                                   int& freed_ops) {
    const int N = static_cast<int>(nodes.size());
    std::vector<bool> keep(static_cast<size_t>(N), false);
    std::queue<int> q;
    for (int i = 0; i < N; ++i) {
        if (nodes[static_cast<size_t>(i)].is_sv) {
            keep[static_cast<size_t>(i)] = true;
        } else if (nodes[static_cast<size_t>(i)].is_target && !drop_targets.count(nodes[static_cast<size_t>(i)].val)) {
            keep[static_cast<size_t>(i)] = true;
            q.push(i);
        }
    }
    while (!q.empty()) {
        int u = q.front();
        q.pop();
        int p1 = nodes[static_cast<size_t>(u)].p1;
        int p2 = nodes[static_cast<size_t>(u)].p2;
        if (p1 >= 0 && !keep[static_cast<size_t>(p1)]) { keep[static_cast<size_t>(p1)] = true; q.push(p1); }
        if (p2 >= 0 && !keep[static_cast<size_t>(p2)]) { keep[static_cast<size_t>(p2)] = true; q.push(p2); }
    }
    base_vals.clear();
    int total_non_sv = 0;
    int kept_non_sv = 0;
    for (int i = 0; i < N; ++i) {
        if (!nodes[static_cast<size_t>(i)].is_sv) ++total_non_sv;
        if (keep[static_cast<size_t>(i)]) {
            base_vals.push_back(nodes[static_cast<size_t>(i)].val);
            if (!nodes[static_cast<size_t>(i)].is_sv) ++kept_non_sv;
        }
    }
    std::sort(base_vals.begin(), base_vals.end());
    freed_ops = total_non_sv - kept_non_sv;
}

struct ReconstHit {
    int ops = 99;
    std::vector<uint64_t> added;
    bool uses_div = false;
    bool uses_b3 = false;
};

// Exhaustive exact 1-target algebraic search from `base` with budget <= max_ops (<= 4):
// Covers:
// - 1-op (x op y)
// - 2-op ((x op y) op z) including exact division
// - 3-op: m1 op m1, (m1 * d) ± e, ((m1 * d) ± e) / g, d*T = f1*f2 (div), T = f1*f2 ± r (2f)
// - 4-op: B/3 Nested Horner ((a*b ± c)*d) ± e, B/2 (A*B) ± e, exact-div d*T ± r = f1*f2 (d <= 12),
//         3-factor split T = f1*f2*f3 ± r
inline ReconstHit search_single_target_exact(uint64_t T,
                                             uint64_t vl,
                                             const std::vector<uint64_t>& base,
                                             const U64Set& bset,
                                             const U64Set& m1,
                                             const std::vector<uint64_t>& small_b,
                                             FactorEngine& fe,
                                             int max_ops) {
    ReconstHit best;
    if (bset.count(T)) { best.ops = 0; return best; }
    if (max_ops <= 0) return best;

    auto consider = [&](const std::vector<uint64_t>& chain, bool udiv, bool ub3) {
        std::vector<uint64_t> uniq;
        for (uint64_t v : chain) {
            if (!bset.count(v) && std::find(uniq.begin(), uniq.end(), v) == uniq.end()) {
                uniq.push_back(v);
            }
        }
        int c = static_cast<int>(uniq.size());
        if (c <= max_ops && c < best.ops) {
            best.ops = c;
            best.added = std::move(uniq);
            best.uses_div = udiv;
            best.uses_b3 = ub3;
        }
    };

    // 1-op
    if (m1.count(T)) {
        consider({T}, false, false);
        return best;
    }
    if (max_ops < 2) return best;

    // 2-op: T = x op y with x in m1, y in base
    for (uint64_t y : base) {
        for_each_inverse_op(T, y, vl, [&](uint64_t x, char op) {
            if (m1.count(x)) {
                consider({x, T}, (op == '/'), false);
            }
        });
        if (best.ops <= 2) return best;
    }
    if (max_ops < 3) return best;

    // 3-op (a): m1 op m1 == T (includes A*B == T, exact division m1/m1 == T!)
    for (uint64_t x : m1) {
        for_each_inverse_op(T, x, vl, [&](uint64_t y, char op) {
            if (m1.count(y)) {
                consider({x, y, T}, (op == '/'), false);
            }
        });
        if (best.ops <= 3) break;
    }

    // 3-op (b): T = (m1 * d) ± e  OR  T = (m1 op y) op z (via inverse from base!)
    if (best.ops > 3) {
        for (uint64_t e : base) {
            for_each_inverse_op(T, e, vl, [&](uint64_t q, char op1) {
                for (uint64_t d : base) {
                    for_each_inverse_op(q, d, vl, [&](uint64_t x, char op2) {
                        if (m1.count(x)) {
                            consider({x, q, T}, (op1 == '/' || op2 == '/'), (op2 == '*'));
                        }
                    });
                }
            });
            if (best.ops <= 3) break;
        }
    }
    if (best.ops <= 3 || max_ops < 4) return best;

    // 4-op (a): Exact-division & near-factorization d*T ± r = f1 * f2 (or f1*f2*f3)
    // With d in {1} union (small_b <= 16), r in {0} union base!
    std::vector<uint64_t> ds;
    ds.push_back(1);
    for (uint64_t d : small_b) {
        if (d >= 2 && d <= 16) ds.push_back(d);
    }
    // Check r=0 and r in base (outer division & d=1 2f/3f)
    std::vector<std::pair<uint64_t, uint64_t>> f2;
    for (uint64_t d : ds) {
        uint64_t dT = 0;
        if (!safe_mul(d, T, vl, dT)) continue;
        // r = 0: d*T = f1 * f2 where f1, f2 in base U m1
        uint64_t fcap = (dT <= (1ULL << 22)) ? 65536ULL : 1000000ULL;
        fe.enumerate_2factors(dT, fcap, f2);
        for (const auto& [a, b] : f2) {
            bool a_in = bset.count(a) > 0, b_in = bset.count(b) > 0;
            bool a_m1 = a_in || (m1.count(a) > 0), b_m1 = b_in || (m1.count(b) > 0);
            if (a_m1 && b_m1) {
                std::vector<uint64_t> ch;
                if (!a_in) ch.push_back(a);
                if (!b_in) ch.push_back(b);
                if (d > 1) ch.push_back(dT);
                ch.push_back(T);
                consider(ch, (d > 1), false);
            }
        }
        if (best.ops <= 4) break;

        // r in base: d*T ± r = f1 * f2 (4 ops if d==1 and <=2 factors in m1, OR d>1 and both factors in base!)
        for (uint64_t r : base) {
            uint64_t ns[2];
            int nn = 0;
            if (safe_sub(dT, r, vl, ns[nn])) ++nn;
            if (safe_add(dT, r, vl, ns[nn])) ++nn;
            for (int ni = 0; ni < nn; ++ni) {
                uint64_t N = ns[ni];
                // Quick check: does any b in base divide N with N/b in base U m1?
                for (uint64_t a : base) {
                    if (a <= 1 || N % a != 0) continue;
                    uint64_t b = N / a;
                    if (bset.count(b)) {
                        std::vector<uint64_t> ch;
                        ch.push_back(N);
                        if (d > 1) ch.push_back(dT);
                        ch.push_back(T);
                        consider(ch, (d > 1), false);
                    } else if (d == 1 && m1.count(b)) {
                        consider({b, N, T}, false, false);
                    }
                }
                if (d == 1 && best.ops > 4) {
                    // Also check m1 * m1 == N (4 ops: A, B, N=A*B, T=N±r)
                    for (uint64_t a : small_b) {
                        // check small_b-assisted B/3: (m1 * a) == N? already covered if N/a in m1!
                        if (a > 1 && N % a == 0 && m1.count(N / a)) {
                            consider({N / a, N, T}, false, true);
                        }
                    }
                }
            }
            if (best.ops <= 4) break;
        }
        if (best.ops <= 4) break;
    }

    // 4-op (b): B/3 Nested Horner ((a*b ± c) * d) ± e  where a,b,c,d in small_b, e in base
    if (best.ops > 4) {
        U64Map<uint64_t> m2_p; // m -> p=a*b (so chain is p, m, q, T = 4 ops!)
        m2_p.reserve(small_b.size() * small_b.size() * 2);
        for (size_t i = 0; i < small_b.size() && i < 36; ++i) {
            for (size_t j = i; j < small_b.size() && j < 36; ++j) {
                uint64_t p = 0;
                if (!safe_mul(small_b[i], small_b[j], vl, p)) continue;
                for (size_t k = 0; k < small_b.size() && k < 36; ++k) {
                    uint64_t m = 0;
                    if (safe_add(p, small_b[k], vl, m) && !m2_p.count(m)) m2_p[m] = p;
                    if (safe_sub(p, small_b[k], vl, m) && !m2_p.count(m)) m2_p[m] = p;
                    if (safe_sub(small_b[k], p, vl, m) && !m2_p.count(m)) m2_p[m] = p;
                }
            }
        }
        for (uint64_t e : base) {
            uint64_t qs[2];
            int nq = 0;
            if (safe_sub(T, e, vl, qs[nq])) ++nq;
            if (safe_add(T, e, vl, qs[nq])) ++nq;
            for (int qi = 0; qi < nq; ++qi) {
                uint64_t q = qs[qi];
                for (uint64_t d : small_b) {
                    if (d <= 1 || q % d != 0) continue;
                    uint64_t m = q / d;
                    auto it2 = m2_p.find(m);
                    if (it2 != m2_p.end()) {
                        consider({it2->second, m, q, T}, false, true);
                    }
                }
            }
            if (best.ops <= 4) break;
        }
    }

    return best;
}

inline void build_m1_from_base(const std::vector<uint64_t>& base,
                               const U64Set& bset,
                               uint64_t vl,
                               U64Set& m1) {
    m1.clear();
    m1.reserve(base.size() * base.size() * 2 + 64);
    for (size_t i = 0; i < base.size(); ++i) {
        uint64_t a = base[i];
        for (size_t j = i; j < base.size(); ++j) {
            uint64_t b = base[j];
            uint64_t r = 0;
            if (safe_add(a, b, vl, r) && !bset.count(r)) m1.insert(r);
            if (safe_sub(b, a, vl, r) && !bset.count(r)) m1.insert(r);
            if (safe_mul(a, b, vl, r) && !bset.count(r)) m1.insert(r);
            if (safe_div(b, a, vl, r) && !bset.count(r)) m1.insert(r);
        }
    }
}

inline WarmLnsResult run_warm_lns_cert(const PuzzleData& pz,
                                       const std::string& head_prog_json,
                                       FactorEngine& fe) {
    auto t0 = Clock::now();
    WarmLnsResult out;
    out.id = pz.id;

    std::string cur_prog = head_prog_json;
    std::vector<DagNode> nodes;
    U64Map<int> v2i;
    if (!build_dag_from_program(pz, cur_prog, nodes, v2i)) return out;

    int cur_ops = 0;
    for (const auto& nd : nodes) if (!nd.is_sv) ++cur_ops;
    out.head_ops = cur_ops;
    out.final_ops = cur_ops;
    out.final_prog_json = cur_prog;

    const int K = static_cast<int>(pz.targets.size());
    bool improved = true;

    while (improved) {
        improved = false;
        build_dag_from_program(pz, cur_prog, nodes, v2i);

        auto try_accept = [&](const std::vector<uint64_t>& base_vals,
                              const std::vector<uint64_t>& added,
                              bool udiv,
                              bool ub3) -> bool {
            U64Set merged(base_vals.begin(), base_vals.end());
            for (uint64_t v : added) merged.insert(v);
            std::vector<uint64_t> all_v(merged.begin(), merged.end());
            std::sort(all_v.begin(), all_v.end());
            std::string pjson;
            int plen = 0, pk = 0;
            if (schedule_and_verify(pz, all_v, pjson, plen, pk) && plen < cur_ops) {
                cur_ops = plen;
                cur_prog = pjson;
                out.final_ops = plen;
                out.peak_regs = pk;
                out.final_prog_json = pjson;
                out.wins_accepted++;
                if (udiv) out.wins_using_div++;
                if (ub3) out.wins_using_b3++;
                return true;
            }
            return false;
        };

        // Pass 1: Exhaustive 1-target exact replacement for all K targets!
        for (int i = 0; i < K && !improved; ++i) {
            uint64_t Ti = pz.targets[static_cast<size_t>(i)];
            U64Set drop = {Ti};
            std::vector<uint64_t> base;
            int freed = 0;
            compute_base_and_freed(nodes, drop, base, freed);
            out.subsets_tested_1t++;
            out.max_freed_1t = std::max(out.max_freed_1t, freed);
            if (freed <= 1) continue;

            U64Set bset(base.begin(), base.end());
            U64Set m1;
            build_m1_from_base(base, bset, pz.vl, m1);
            std::vector<uint64_t> small_b;
            for (uint64_t v : base) if (v >= 2 && v <= 4096) small_b.push_back(v);

            int budget = std::min(freed - 1, 4);
            auto hit = search_single_target_exact(Ti, pz.vl, base, bset, m1, small_b, fe, budget);
            if (hit.ops < freed && hit.ops <= budget) {
                if (try_accept(base, hit.added, hit.uses_div, hit.uses_b3)) {
                    improved = true;
                }
            }
        }
        if (improved) continue;

        // Pass 2: Exhaustive 2-target exact replacement (chained T_i -> T_j AND differential exact-div!)
        for (int i = 0; i < K && !improved; ++i) {
            for (int j = i + 1; j < K && !improved; ++j) {
                uint64_t Ti = pz.targets[static_cast<size_t>(i)];
                uint64_t Tj = pz.targets[static_cast<size_t>(j)];
                U64Set drop = {Ti, Tj};
                std::vector<uint64_t> base;
                int freed = 0;
                compute_base_and_freed(nodes, drop, base, freed);
                out.subsets_tested_2t++;
                out.max_freed_2t = std::max(out.max_freed_2t, freed);
                if (freed <= 2) continue;

                U64Set bset(base.begin(), base.end());
                U64Set m1;
                build_m1_from_base(base, bset, pz.vl, m1);
                std::vector<uint64_t> small_b;
                for (uint64_t v : base) if (v >= 2 && v <= 4096) small_b.push_back(v);

                // Try both orderings (Ti then Tj, Tj then Ti) + differential exact-div bridge!
                for (int ord = 0; ord < 2 && !improved; ++ord) {
                    uint64_t A = (ord == 0) ? Ti : Tj;
                    uint64_t B = (ord == 0) ? Tj : Ti;
                    int b1 = std::min(freed - 2, 3);
                    auto h1 = search_single_target_exact(A, pz.vl, base, bset, m1, small_b, fe, b1);
                    if (h1.ops > b1) continue;

                    std::vector<uint64_t> base2 = base;
                    U64Set bset2 = bset;
                    for (uint64_t v : h1.added) {
                        if (bset2.insert(v).second) base2.push_back(v);
                    }
                    std::sort(base2.begin(), base2.end());
                    U64Set m1_2;
                    build_m1_from_base(base2, bset2, pz.vl, m1_2);
                    int b2 = std::min(freed - 1 - h1.ops, 3);
                    auto h2 = search_single_target_exact(B, pz.vl, base2, bset2, m1_2, small_b, fe, b2);
                    if (h1.ops + h2.ops < freed) {
                        std::vector<uint64_t> comb = h1.added;
                        comb.insert(comb.end(), h2.added.begin(), h2.added.end());
                        if (try_accept(base, comb, h1.uses_div || h2.uses_div, h1.uses_b3 || h2.uses_b3)) {
                            improved = true;
                        }
                    }
                }
            }
        }
        if (improved) continue;

        // Pass 3: Shared-hub replacement (for every non-sv, non-target hub u whose dependent targets <= 3)
        // Check if dropping all targets depending on u lets a DIFFERENT single 1-op hub h replace u cleanly!
        for (size_t ui = 0; ui < nodes.size() && !improved; ++ui) {
            if (nodes[ui].is_sv || nodes[ui].is_target) continue;
            // Find which targets have ui as ancestor
            const int N = static_cast<int>(nodes.size());
            std::vector<bool> reaches(static_cast<size_t>(N), false);
            reaches[ui] = true;
            for (int k = static_cast<int>(ui) + 1; k < N; ++k) {
                int p1 = nodes[static_cast<size_t>(k)].p1;
                int p2 = nodes[static_cast<size_t>(k)].p2;
                if ((p1 >= 0 && reaches[static_cast<size_t>(p1)]) ||
                    (p2 >= 0 && reaches[static_cast<size_t>(p2)])) {
                    reaches[static_cast<size_t>(k)] = true;
                }
            }
            U64Set dep_t;
            std::vector<uint64_t> dep_vec;
            for (int k = 0; k < N; ++k) {
                if (nodes[static_cast<size_t>(k)].is_target && reaches[static_cast<size_t>(k)]) {
                    dep_t.insert(nodes[static_cast<size_t>(k)].val);
                    dep_vec.push_back(nodes[static_cast<size_t>(k)].val);
                }
            }
            if (dep_vec.size() < 2 || dep_vec.size() > 3) continue;
            std::vector<uint64_t> base;
            int freed = 0;
            compute_base_and_freed(nodes, dep_t, base, freed);
            out.subsets_tested_hub++;
            if (freed <= static_cast<int>(dep_vec.size()) + 1) continue;

            // Test candidate shared 1-op hubs h from m1(base) that reach ALL targets in dep_vec in 1 op!
            U64Set bset(base.begin(), base.end());
            U64Set m1;
            build_m1_from_base(base, bset, pz.vl, m1);
            for (uint64_t h : m1) {
                int need = 1; // hub h itself
                bool all_1op = true;
                bool any_div = false;
                for (uint64_t T : dep_vec) {
                    if (T == h) continue;
                    bool ok1 = false;
                    for_each_inverse_op(T, h, pz.vl, [&](uint64_t other, char op) {
                        if (other == h || bset.count(other)) {
                            ok1 = true;
                            if (op == '/') any_div = true;
                        }
                    });
                    if (!ok1) { all_1op = false; break; }
                    need++;
                }
                if (all_1op && need < freed) {
                    std::vector<uint64_t> comb = dep_vec;
                    comb.push_back(h);
                    if (try_accept(base, comb, any_div, false)) {
                        improved = true;
                        break;
                    }
                }
            }
        }
    }

    // Final op counts & peak regs
    std::vector<santa2026::Instruction> vp;
    std::string err;
    if (santa2026::parse_program_json(cur_prog, vp, err)) {
        auto vr = santa2026::verify_program(pz.to_verifier_puzzle(), vp, true);
        out.peak_regs = vr.peak_live_regs;
        out.div_ops = vr.op_counts[3];
    }
    out.delta = out.final_ops - out.head_ops;
    out.elapsed_sec = std::chrono::duration<double>(Clock::now() - t0).count();
    return out;
}

} // namespace lab_alg
