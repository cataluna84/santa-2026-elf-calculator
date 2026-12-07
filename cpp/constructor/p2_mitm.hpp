#pragma once

#include "num_theory.hpp"
#include "pool_beam.hpp"
#include "structure.hpp"
#include "types.hpp"
#include "verifier.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace elf {

// Represents any value in R (cost 0), P1(R) (cost 1), or P2(R) (cost 2) computable
// into a SINGLE scratch register without modifying any kit register 0..kit_size-1.
struct P2Entry {
    uint64_t val = 0;
    uint32_t parent_idx = 0; // for cost 2: index of P1 entry in `entries`
    uint8_t cost = 0;        // 0, 1, or 2
    uint8_t op = 0;          // for cost 1: op(ri, rj); for cost 2: op(parent, rc) or op(rc, parent)
    uint8_t ri = 0;          // kit register index
    uint8_t rj = 0;          // for cost 1: kit reg; for cost 2: bit0 = parent_is_lhs (1=yes, 0=no)
};

struct P2Table {
    uint64_t limit = 0;
    uint64_t max_entry_val = 0;
    int kit_size = 0;
    std::array<uint64_t, MAX_REGS> kit_vals{};

    std::vector<P2Entry> entries; // 0..kit_size-1 are R, then P1, then P2
    std::vector<uint64_t> p1_inv; // precomputed exact multiply-shift reciprocals for 0..p1_end-1
    uint32_t p1_begin = 0;
    uint32_t p1_end = 0;

    FlatHashMap<uint32_t> val_map;
    BloomFilter bloom;

    void build(const MachineState& st, int k_size, uint64_t max_val_cap, size_t max_p2_entries = 1500000) {
        limit = st.limit;
        kit_size = k_size;
        max_entry_val = 0;
        entries.clear();

        // Estimate size accurately to avoid rehashing
        size_t est_p1 = static_cast<size_t>(k_size) * static_cast<size_t>(k_size) * 2 + 64;
        size_t est_tot = std::min(max_p2_entries, est_p1 * static_cast<size_t>(k_size) * 2 + 1024);
        entries.reserve(est_tot + 4096);
        val_map.reserve(est_tot + 8192);
        bloom.init(23); // 8M bits = 1 MB (~0.2% FP rate -> minimizes val_map DRAM misses!)

        uint64_t eff_cap = std::min(limit, max_val_cap);

        auto add_entry = [&](const P2Entry& e) -> bool {
            if (e.val == 0 || e.val > eff_cap) return false;
            uint32_t id = static_cast<uint32_t>(entries.size());
            if (val_map.insert_if_absent(e.val, id)) {
                entries.push_back(e);
                bloom.add(e.val);
                if (e.val > max_entry_val) max_entry_val = e.val;
                return true;
            }
            return false;
        };

        // 0. Kit registers (cost 0)
        for (int r = 0; r < kit_size; ++r) {
            kit_vals[r] = st.regs[r];
            P2Entry e;
            e.val = st.regs[r];
            e.cost = 0;
            e.ri = static_cast<uint8_t>(r);
            add_entry(e);
        }

        // 1. P1 entries (cost 1)
        p1_begin = static_cast<uint32_t>(entries.size());
        for (int a = 0; a < kit_size; ++a) {
            uint64_t va = kit_vals[a];
            for (int b = a; b < kit_size; ++b) {
                uint64_t vb = kit_vals[b];
                uint64_t out = 0;
                if (apply_op(OP_ADD, va, vb, eff_cap, out)) {
                    add_entry(P2Entry{out, 0, 1, OP_ADD, static_cast<uint8_t>(a), static_cast<uint8_t>(b)});
                }
                if (apply_op(OP_MUL, va, vb, eff_cap, out)) {
                    add_entry(P2Entry{out, 0, 1, OP_MUL, static_cast<uint8_t>(a), static_cast<uint8_t>(b)});
                }
                if (va > vb) {
                    add_entry(P2Entry{va - vb, 0, 1, OP_SUB, static_cast<uint8_t>(a), static_cast<uint8_t>(b)});
                } else if (vb > va) {
                    add_entry(P2Entry{vb - va, 0, 1, OP_SUB, static_cast<uint8_t>(b), static_cast<uint8_t>(a)});
                }
                if (vb > 0 && (va % vb) == 0) {
                    add_entry(P2Entry{va / vb, 0, 1, OP_DIV, static_cast<uint8_t>(a), static_cast<uint8_t>(b)});
                }
                if (va > 0 && (vb % va) == 0) {
                    add_entry(P2Entry{vb / va, 0, 1, OP_DIV, static_cast<uint8_t>(b), static_cast<uint8_t>(a)});
                }
            }
        }
        p1_end = static_cast<uint32_t>(entries.size());
        p1_inv.resize(p1_end, 0);
        for (uint32_t i = 0; i < p1_end; ++i) {
            uint64_t d = entries[i].val;
            if (d >= 2) {
                __uint128_t num = (static_cast<__uint128_t>(1) << 64) - 1;
                p1_inv[i] = static_cast<uint64_t>(num / d + 1);
            }
        }

        // 2. P2 entries (cost 2): u op2 c  (u in P1, c in kit)
        // Generate +, -, * first (very fast, no divisions), then exact / if under cap.
        for (uint32_t ui = p1_begin; ui < p1_end && entries.size() < max_p2_entries; ++ui) {
            uint64_t vu = entries[ui].val;
            for (int c = 0; c < kit_size; ++c) {
                uint64_t vc = kit_vals[c];
                uint64_t out = 0;
                if (apply_op(OP_ADD, vu, vc, eff_cap, out)) {
                    add_entry(P2Entry{out, ui, 2, OP_ADD, static_cast<uint8_t>(c), 1});
                }
                if (vu > vc) {
                    add_entry(P2Entry{vu - vc, ui, 2, OP_SUB, static_cast<uint8_t>(c), 1});
                } else if (vc > vu) {
                    add_entry(P2Entry{vc - vu, ui, 2, OP_SUB, static_cast<uint8_t>(c), 0});
                }
                if (vc > 1 && apply_op(OP_MUL, vu, vc, eff_cap, out)) {
                    add_entry(P2Entry{out, ui, 2, OP_MUL, static_cast<uint8_t>(c), 1});
                }
                if (entries.size() >= max_p2_entries) break;
            }
        }
        // Exact divisions (only for small/medium kit divisors that yield useful quotients)
        for (uint32_t ui = p1_begin; ui < p1_end && entries.size() < max_p2_entries; ++ui) {
            uint64_t vu = entries[ui].val;
            for (int c = 0; c < kit_size; ++c) {
                uint64_t vc = kit_vals[c];
                if (vc > 1 && vc <= vu && (vu % vc) == 0) {
                    add_entry(P2Entry{vu / vc, ui, 2, OP_DIV, static_cast<uint8_t>(c), 1});
                } else if (vu > 1 && vu < vc && (vc % vu) == 0) {
                    add_entry(P2Entry{vc / vu, ui, 2, OP_DIV, static_cast<uint8_t>(c), 0});
                }
            }
        }
    }

    inline const P2Entry* find_fast(uint64_t v, uint32_t& out_idx) const noexcept {
        if (!bloom.may_contain(v)) return nullptr;
        if (const uint32_t* p = val_map.find(v)) {
            out_idx = *p;
            return &entries[*p];
        }
        return nullptr;
    }

    // Emit instructions to compute entries[idx] into `scratch_reg`, returning the register holding it.
    // Never modifies kit registers 0..kit_size-1.
    int emit_entry(MachineState& st, uint32_t idx, uint8_t scratch_reg) const {
        const P2Entry& e = entries[idx];
        if (e.cost == 0) {
            return e.ri;
        }
        if (e.cost == 1) {
            return st.emit(e.op, e.ri, e.rj, scratch_reg, 0);
        }
        // cost == 2
        const P2Entry& pe = entries[e.parent_idx];
        if (st.emit(pe.op, pe.ri, pe.rj, scratch_reg, 0) < 0) return -1;
        if (e.rj == 1) {
            return st.emit(e.op, scratch_reg, e.ri, scratch_reg, 0);
        } else {
            return st.emit(e.op, e.ri, scratch_reg, scratch_reg, 0);
        }
    }
};

// =========================================================================
// Atom: any value computable from kit 0..K-1 in cost 0..4 without touching kit.
//   cost 0..2: P2Table entry `u`                        (uses <= 1 scratch reg)
//   cost 3:    entries[u] op kit[v] (or kit[v] op ...)  (uses 1 scratch reg!)
//   cost 4:    entries[u] op entries[v] (u in P2, v in P1) (uses 2 scratch regs)
// =========================================================================
struct Atom {
    uint64_t val = 0;
    uint32_t u = 0;
    uint32_t v = 0;
    uint8_t cost = 255;
    uint8_t op = 0;
    bool u_is_lhs = true;
    bool is_binop = false; // false -> DIRECT entries[u]; true -> entries[u] op entries[v]
};

inline bool find_p2_binop(const P2Table& tbl, uint64_t val, int max_rem_cost,
                          uint32_t& out_a, uint32_t& out_b, uint8_t& out_op, int& out_cost, bool check_p1) {
    const uint64_t lim = tbl.limit;
    out_cost = max_rem_cost + 1;
    bool found = false;

    auto try_b_range = [&](uint32_t b_start, uint32_t b_end, bool do_div_mul) {
        for (uint32_t bi = b_start; bi < b_end; ++bi) {
            const P2Entry& eb = tbl.entries[bi];
            int cb = eb.cost;
            if (cb + 1 >= out_cost) continue;
            uint64_t vb = eb.val;

            auto check_a = [&](uint64_t aval, uint8_t op, bool a_is_lhs) {
                if (aval == 0 || aval > lim) return;
                uint32_t ai = 0;
                const P2Entry* ea = tbl.find_fast(aval, ai);
                if (!ea) return;
                int c = ea->cost + cb + 1;
                if (c < out_cost) {
                    out_cost = c;
                    out_op = op;
                    if (a_is_lhs) { out_a = ai; out_b = bi; }
                    else { out_a = bi; out_b = ai; }
                    found = true;
                }
            };

            if (val > vb) check_a(val - vb, OP_ADD, true);
            if (static_cast<__uint128_t>(val) + vb <= lim) check_a(val + vb, OP_SUB, true);
            if (vb > val) check_a(vb - val, OP_SUB, false);
            if (do_div_mul) {
                if (vb > 1 && val >= vb && (val % vb) == 0) check_a(val / vb, OP_MUL, true);
                if (vb > 1 && static_cast<__uint128_t>(val) * vb <= lim) check_a(val * vb, OP_DIV, true);
                if (val > 0 && vb >= val && (vb % val) == 0) check_a(vb / val, OP_DIV, false);
            }
        }
    };

    try_b_range(0, static_cast<uint32_t>(tbl.kit_size), true);
    if (check_p1 && out_cost > 3 && max_rem_cost >= 4) {
        // Additive P2 +/- P1 only (zero 64-bit divisions -> ~100x faster; P2*P1 is already handled by beam rem==0!)
        try_b_range(tbl.p1_begin, tbl.p1_end, false);
    }
    return found;
}

inline Atom find_atom(const P2Table& tbl, uint64_t val, int max_cost, bool allow_p1_binop = false) {
    Atom res;
    res.val = val;
    if (val == 0 || val > tbl.limit) return res;

    uint32_t idx = 0;
    if (const P2Entry* e = tbl.find_fast(val, idx)) {
        if (e->cost <= max_cost) {
            res.u = idx;
            res.cost = e->cost;
            res.is_binop = false;
            return res;
        }
    }
    if (max_cost < 3) return res;

    uint32_t a = 0, b = 0;
    uint8_t op = 0;
    int c = 0;
    if (find_p2_binop(tbl, val, max_cost, a, b, op, c, allow_p1_binop && max_cost >= 4)) {
        res.u = a;
        res.v = b;
        res.op = op;
        res.cost = static_cast<uint8_t>(c);
        res.is_binop = true;
        res.u_is_lhs = true;
        // Put the higher-cost operand in `u` if commutative or track `u_is_lhs` so cost-3 uses ONLY 1 scratch reg!
        if (tbl.entries[a].cost < tbl.entries[b].cost) {
            res.u = b;
            res.v = a;
            res.u_is_lhs = false;
        }
    }
    return res;
}

// Emit an Atom into `dst_reg` (using `tmp_reg` ONLY if both `u` and `v` have cost >= 1).
// Returns the register holding the atom's value (either a kit reg for cost 0, or `dst_reg`).
inline int emit_atom(MachineState& st, const P2Table& tbl, const Atom& atom,
                     uint8_t dst_reg, uint8_t tmp_reg) {
    if (atom.cost == 255) return -1;
    if (!atom.is_binop) {
        return tbl.emit_entry(st, atom.u, dst_reg);
    }
    // atom.u has cost >= atom.v!
    const P2Entry& ev = tbl.entries[atom.v];
    int ru = tbl.emit_entry(st, atom.u, dst_reg);
    if (ru < 0) return -1;
    int rv = -1;
    if (ev.cost == 0) {
        rv = ev.ri; // zero extra scratch regs!
    } else {
        rv = tbl.emit_entry(st, atom.v, tmp_reg);
    }
    if (rv < 0) return -1;
    if (atom.u_is_lhs) {
        return st.emit(atom.op, static_cast<uint8_t>(ru), static_cast<uint8_t>(rv), dst_reg, 0);
    } else {
        return st.emit(atom.op, static_cast<uint8_t>(rv), static_cast<uint8_t>(ru), dst_reg, 0);
    }
}

// =========================================================================
// FactorPlan: clean 1-level or 2-level factored expression for a value T!
//   Inner (optional): Q = prod(in_atoms) [in_rem_op in_rem]
//   Outer:            M = (has_inner ? Q : 1) * prod(out_atoms)
//   Final:            V = M [out_rem_op out_rem]  (or out_rem - M if !out_m_is_lhs)
//   Optional div:     T = V / kit[div_reg]
// =========================================================================
struct FactorPlan {
    int total_cost = 1000000;

    bool has_inner = false;
    std::vector<Atom> in_atoms;
    bool in_has_rem = false;
    uint8_t in_rem_op = OP_ADD;
    bool in_m_is_lhs = true;
    Atom in_rem;

    std::vector<Atom> out_atoms;
    bool out_has_rem = false;
    uint8_t out_rem_op = OP_ADD;
    bool out_m_is_lhs = true;
    Atom out_rem;

    bool has_div = false;
    uint8_t div_reg = 0; // kit register index (cost 0 -> +1 op)
};

// Emit `plan` so its final value lands in `final_reg` (if `final_reg != 255` and plan emits >= 1 op,
// writes final value directly to `final_reg` with zero copy overhead; returns register holding value).
// Scratch regs `s0, s1, s2` MUST be distinct from kit `0..K-1` and from `final_reg` (or `final_reg == s0`).
inline int emit_factor_plan(MachineState& st, const P2Table& tbl, const FactorPlan& plan,
                            uint8_t s0, uint8_t s1, uint8_t s2) {
    if (plan.total_cost >= 1000000) return -1;

    auto emit_product = [&](int acc_reg, const std::vector<Atom>& atoms) -> int {
        // Put highest-cost atom first so cost-4 atom uses (s0, s1) or (s1, s2) cleanly!
        std::vector<size_t> order(atoms.size());
        for (size_t i = 0; i < atoms.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return atoms[a].cost > atoms[b].cost;
        });

        for (size_t idx : order) {
            const Atom& at = atoms[idx];
            if (acc_reg < 0) {
                acc_reg = emit_atom(st, tbl, at, s0, s1);
                if (acc_reg < 0) return -1;
            } else {
                // If acc_reg is s0, emit `at` into s1 (using s2 as tmp if needed)
                int r_at = emit_atom(st, tbl, at, s1, s2);
                if (r_at < 0) return -1;
                acc_reg = st.emit(OP_MUL, static_cast<uint8_t>(acc_reg), static_cast<uint8_t>(r_at), s0, 0);
                if (acc_reg < 0) return -1;
            }
        }
        return acc_reg;
    };

    int cur_reg = -1;
    if (plan.has_inner) {
        cur_reg = emit_product(-1, plan.in_atoms);
        if (cur_reg < 0) return -1;
        if (plan.in_has_rem) {
            int r_rem = emit_atom(st, tbl, plan.in_rem, s1, s2);
            if (r_rem < 0) return -1;
            if (plan.in_m_is_lhs) {
                cur_reg = st.emit(plan.in_rem_op, static_cast<uint8_t>(cur_reg), static_cast<uint8_t>(r_rem), s0, 0);
            } else {
                cur_reg = st.emit(plan.in_rem_op, static_cast<uint8_t>(r_rem), static_cast<uint8_t>(cur_reg), s0, 0);
            }
            if (cur_reg < 0) return -1;
        }
    }

    if (!plan.out_atoms.empty()) {
        cur_reg = emit_product(cur_reg, plan.out_atoms);
        if (cur_reg < 0) return -1;
    }

    if (plan.out_has_rem) {
        int r_rem = emit_atom(st, tbl, plan.out_rem, s1, s2);
        if (r_rem < 0) return -1;
        if (plan.out_m_is_lhs) {
            cur_reg = st.emit(plan.out_rem_op, static_cast<uint8_t>(cur_reg), static_cast<uint8_t>(r_rem), s0, 0);
        } else {
            cur_reg = st.emit(plan.out_rem_op, static_cast<uint8_t>(r_rem), static_cast<uint8_t>(cur_reg), s0, 0);
        }
        if (cur_reg < 0) return -1;
    }

    if (plan.has_div) {
        cur_reg = st.emit(OP_DIV, static_cast<uint8_t>(cur_reg), plan.div_reg, s0, 0);
        if (cur_reg < 0) return -1;
    }

    return cur_reg;
}

// =========================================================================
// Exact Divisor-Product DP for a single factored number `M`!
// Finds minimum-cost product of Atoms equaling `M`, AND extracts best partial
// split `M = D1 * Q` (where D1 is cheap and Q is smaller) for 2-level recursion.
// =========================================================================
struct PartialSplit {
    uint64_t Q = 0;          // leftover quotient M / D1
    int d1_cost = 1000000;   // cost to compute D1
    std::vector<Atom> d1_atoms;
};

struct DivisorDPScratch {
    std::vector<PrimePow> pf;
    std::vector<uint64_t> divs;
    std::vector<Atom> base_atom;
    std::vector<int> dp;
    std::vector<int> split_l; // -1 if base atom, else index in `divs`
    std::vector<int> split_r;
};

inline bool solve_product_dp(const P2Table& tbl, uint64_t M, int max_cost,
                             int max_rho_batches, bool allow_cost3_atoms, bool allow_cost4_cofactor,
                             DivisorDPScratch& sc,
                             std::vector<Atom>& out_atoms, int& out_cost,
                             PartialSplit* out_best_split = nullptr) {
    out_cost = max_cost + 1;
    out_atoms.clear();

    // Quick direct atom check on M itself
    {
        Atom direct = find_atom(tbl, M, std::min(max_cost, allow_cost3_atoms ? 3 : 2), false);
        if (direct.cost <= max_cost) {
            out_atoms.push_back(direct);
            out_cost = direct.cost;
            if (out_cost <= 2) return true;
        }
    }

    if (M <= 1) return out_cost <= max_cost;

    factorize_u64(M, sc.pf, max_rho_batches);
    if (sc.pf.size() == 1 && sc.pf[0].e == 1) {
        // M is prime (or unfactored cofactor): only direct atom possible (already checked up to 3)
        if (allow_cost4_cofactor && max_cost >= 4 && out_cost > 4) {
            Atom a4 = find_atom(tbl, M, 4, true);
            if (a4.cost < out_cost) {
                out_atoms.assign(1, a4);
                out_cost = a4.cost;
            }
        }
        return out_cost <= max_cost;
    }

    enumerate_divisors(sc.pf, sc.divs, 256);
    const size_t D = sc.divs.size();
    if (D < 2) return out_cost <= max_cost;

    sc.base_atom.resize(D);
    sc.dp.assign(D, 1000000);
    sc.split_l.assign(D, -1);
    sc.split_r.assign(D, -1);

    // 1. Lookup all divisors in P2Table (O(1) each -> super fast!)
    for (size_t i = 1; i < D; ++i) {
        uint64_t dv = sc.divs[i];
        Atom at = find_atom(tbl, dv, 2, false);
        sc.base_atom[i] = at;
        if (at.cost <= 2) {
            sc.dp[i] = at.cost;
        }
    }

    // 2. Selective cost-3 (`P2 op R`) lookup on useful divisors (prime factors + medium divisors + cofactors of cheap divisors!)
    if (allow_cost3_atoms && max_cost >= 3) {
        int c3_checks = 0;
        const int max_c3_checks = 48;
        // First priority: cofactors `M / d` where `d` already has cost <= 2! (gives 6-7 op 2-factor splits!)
        for (size_t i = 1; i + 1 < D && c3_checks < max_c3_checks; ++i) {
            if (sc.dp[i] <= 2) {
                uint64_t co = M / sc.divs[i];
                // Binary search `co` in sorted `sc.divs`
                auto it = std::lower_bound(sc.divs.begin(), sc.divs.end(), co);
                if (it != sc.divs.end() && *it == co) {
                    size_t ci = static_cast<size_t>(it - sc.divs.begin());
                    if (sc.dp[ci] > 3 && co <= tbl.max_entry_val * 2000ULL + 1000000ULL) {
                        ++c3_checks;
                        Atom a3 = find_atom(tbl, co, 3, false);
                        if (a3.cost <= 3) {
                            sc.base_atom[ci] = a3;
                            sc.dp[ci] = a3.cost;
                        }
                    }
                }
            }
        }
        // Second priority: prime factors and divisors in the sweet spot [2^14 .. 2^34]
        for (size_t i = 1; i + 1 < D && c3_checks < max_c3_checks; ++i) {
            if (sc.dp[i] <= 3) continue;
            uint64_t dv = sc.divs[i];
            if (dv < (1ULL << 13) || dv > (1ULL << 35)) continue;
            // Prioritize prime factors or divisors with no smaller split
            bool is_prime_fac = false;
            for (const auto& pe : sc.pf) {
                if (pe.p == dv) { is_prime_fac = true; break; }
            }
            if (!is_prime_fac && c3_checks >= 28) continue;
            ++c3_checks;
            Atom a3 = find_atom(tbl, dv, 3, false);
            if (a3.cost <= 3) {
                sc.base_atom[i] = a3;
                sc.dp[i] = a3.cost;
            }
        }
    }

    // 3. Exact Divisor-Lattice DP: dp[i] = min_{d_j * d_k == d_i} (dp[j] + dp[k] + 1)
    for (size_t i = 1; i < D; ++i) {
        uint64_t di = sc.divs[i];
        int cur_best = std::min(sc.dp[i], max_cost + 1);
        for (size_t j = 1; j < i; ++j) {
            uint64_t dj = sc.divs[j];
            if (dj > di / dj) break; // dj * dj > di
            int cj = sc.dp[j];
            if (cj + 1 >= cur_best) continue;
            if ((di % dj) != 0) continue;
            uint64_t dk = di / dj;
            auto it = std::lower_bound(sc.divs.begin() + static_cast<std::ptrdiff_t>(j),
                                       sc.divs.begin() + static_cast<std::ptrdiff_t>(i), dk);
            if (it == sc.divs.begin() + static_cast<std::ptrdiff_t>(i) || *it != dk) continue;
            size_t k = static_cast<size_t>(it - sc.divs.begin());
            int ck = sc.dp[k];
            if (ck >= 1000000) continue;
            int cand = cj + ck + 1;
            if (cand < cur_best) {
                cur_best = cand;
                sc.dp[i] = cand;
                sc.split_l[i] = static_cast<int>(j);
                sc.split_r[i] = static_cast<int>(k);
            }
        }
    }

    // 4. Optional cost-4 (`P2 op P1`) check on best cofactor `M / D1` if M still > max_cost or > 5
    const size_t last = D - 1;
    if (allow_cost4_cofactor && sc.dp[last] > 5) {
        int best_c4_checks = 0;
        for (int i = static_cast<int>(D) - 2; i >= 1 && best_c4_checks < 4; --i) {
            if (sc.dp[i] > 2) continue;
            if (sc.dp[i] + 5 >= std::min(sc.dp[last], max_cost + 1)) continue;
            uint64_t Q = M / sc.divs[i];
            if (Q < (1ULL << 16) || Q > (1ULL << 38)) continue;
            ++best_c4_checks;
            Atom a4 = find_atom(tbl, Q, 4, true);
            if (a4.cost <= 4) {
                int cand = sc.dp[i] + a4.cost + 1;
                if (cand < sc.dp[last] && cand <= max_cost) {
                    // Reconstruct D1 atoms + a4
                    auto reconstruct = [&](auto&& self, size_t idx, std::vector<Atom>& dst) -> void {
                        if (sc.split_l[idx] < 0) {
                            dst.push_back(sc.base_atom[idx]);
                        } else {
                            self(self, static_cast<size_t>(sc.split_l[idx]), dst);
                            self(self, static_cast<size_t>(sc.split_r[idx]), dst);
                        }
                    };
                    out_atoms.clear();
                    reconstruct(reconstruct, static_cast<size_t>(i), out_atoms);
                    out_atoms.push_back(a4);
                    out_cost = cand;
                    sc.dp[last] = cand;
                }
            }
        }
    }

    // Extract best partial split `M = D1 * Q` (where D1 is cheap and Q is much smaller than M)
    if (out_best_split && sc.dp[last] > 4) {
        double best_split_score = 1e18;
        int best_d1_idx = -1;
        for (size_t i = 1; i + 1 < D; ++i) {
            int cd = sc.dp[i];
            if (cd > 3) continue;
            uint64_t d1 = sc.divs[i];
            if (d1 < (1ULL << 12)) continue;
            uint64_t Q = M / d1;
            if (Q <= 1) continue;
            // Want low cost(D1) + low bit_len(Q)
            double sc_val = static_cast<double>(cd) + static_cast<double>(bit_len(Q)) / 7.5;
            if (sc_val < best_split_score) {
                best_split_score = sc_val;
                best_d1_idx = static_cast<int>(i);
            }
        }
        if (best_d1_idx >= 0) {
            out_best_split->Q = M / sc.divs[best_d1_idx];
            out_best_split->d1_cost = sc.dp[best_d1_idx];
            out_best_split->d1_atoms.clear();
            auto rec = [&](auto&& self, size_t idx, std::vector<Atom>& dst) -> void {
                if (sc.split_l[idx] < 0) dst.push_back(sc.base_atom[idx]);
                else {
                    self(self, static_cast<size_t>(sc.split_l[idx]), dst);
                    self(self, static_cast<size_t>(sc.split_r[idx]), dst);
                }
            };
            rec(rec, static_cast<size_t>(best_d1_idx), out_best_split->d1_atoms);
        }
    }

    if (sc.dp[last] < out_cost && sc.dp[last] <= max_cost) {
        out_atoms.clear();
        auto reconstruct = [&](auto&& self, size_t idx) -> void {
            if (sc.split_l[idx] < 0) {
                out_atoms.push_back(sc.base_atom[idx]);
            } else {
                self(self, static_cast<size_t>(sc.split_l[idx]));
                self(self, static_cast<size_t>(sc.split_r[idx]));
            }
        };
        reconstruct(reconstruct, last);
        out_cost = sc.dp[last];
    }

    return out_cost <= max_cost;
}

// =========================================================================
// Main Factor-MITM + Modular-MITM Query for a single value `T`!
// =========================================================================
inline FactorPlan query_factor_mitm(const P2Table& tbl, uint64_t T, int cost_cap = 11,
                                    int p1_offset_budget = 260) {
    FactorPlan best;
    best.total_cost = cost_cap + 1;
    const uint64_t lim = tbl.limit;

    // Stage 0: Direct Atom (cost 0..3)
    {
        Atom a = find_atom(tbl, T, std::min(3, cost_cap), false);
        if (a.cost < best.total_cost) {
            best.total_cost = a.cost;
            best.out_atoms.assign(1, a);
            best.has_inner = false;
            best.out_has_rem = false;
            best.has_div = false;
            if (best.total_cost <= 3) return best;
        }
    }

    // Also check cost 4 direct (`P2 op P1`) immediately if T <= 2^40 (takes ~20us!)
    if (best.total_cost > 4 && T <= (1ULL << 42)) {
        Atom a4 = find_atom(tbl, T, 4, true);
        if (a4.cost < best.total_cost) {
            best.total_cost = a4.cost;
            best.out_atoms.assign(1, a4);
            best.has_inner = false;
            best.out_has_rem = false;
            best.has_div = false;
            if (best.total_cost <= 4) return best;
        }
    }

    DivisorDPScratch sc;
    std::vector<Atom> tmp_atoms;

    struct SavedSplit {
        double score = 1e18;
        uint64_t Q = 0;
        int d1_cost = 0;
        std::vector<Atom> d1_atoms;
        bool has_rem = false;
        uint8_t rem_op = OP_ADD;
        Atom rem_atom;
    };
    std::vector<SavedSplit> saved_splits;
    saved_splits.reserve(32);

    auto try_M = [&](uint64_t M, bool has_rem, uint8_t rem_op, const Atom& rem_at,
                     int rho_batches, bool allow_c3, bool allow_c4, bool save_split) {
        if (M <= 1 || M > lim) return;
        int rem_extra = has_rem ? (static_cast<int>(rem_at.cost) + 1) : 0;
        int m_cap = best.total_cost - rem_extra - 1;
        if (m_cap < 0) return;

        int m_cost = 0;
        PartialSplit ps;
        PartialSplit* ps_ptr = save_split ? &ps : nullptr;
        if (solve_product_dp(tbl, M, m_cap, rho_batches, allow_c3, allow_c4, sc, tmp_atoms, m_cost, ps_ptr)) {
            int tot = m_cost + rem_extra;
            if (tot < best.total_cost) {
                best.total_cost = tot;
                best.has_inner = false;
                best.in_atoms.clear();
                best.in_has_rem = false;
                best.out_atoms = tmp_atoms;
                best.out_has_rem = has_rem;
                best.out_rem_op = rem_op;
                best.out_m_is_lhs = true;
                best.out_rem = rem_at;
                best.has_div = false;
            }
        }
        if (save_split && ps.Q > 1 && ps.d1_cost <= 3 && !ps.d1_atoms.empty()) {
            double scv = static_cast<double>(ps.d1_cost + rem_extra) + static_cast<double>(bit_len(ps.Q)) / 7.5;
            saved_splits.push_back(SavedSplit{scv, ps.Q, ps.d1_cost, std::move(ps.d1_atoms),
                                              has_rem, rem_op, rem_at});
        }
    };

    // Stage 1: Factor `M = T` and `M = T +/- r` for ALL `r in R` (cost of r = 0 -> rem_extra = 1!)
    {
        Atom empty_rem;
        try_M(T, false, OP_ADD, empty_rem, 128, true, true, true);
        if (best.total_cost <= 5) return best;

        for (int r = 0; r < tbl.kit_size; ++r) {
            uint64_t rv = tbl.kit_vals[r];
            Atom rat;
            rat.val = rv;
            rat.u = static_cast<uint32_t>(r);
            rat.cost = 0;
            rat.is_binop = false;

            if (T > rv) {
                try_M(T - rv, true, OP_ADD, rat, 96, true, (best.total_cost > 6), true);
            }
            if (static_cast<__uint128_t>(T) + rv <= lim) {
                try_M(T + rv, true, OP_SUB, rat, 96, true, (best.total_cost > 6), true);
            }
            if (best.total_cost <= 5) return best;
        }
    }

    // Stage 2: Fast Modular Scan `T = q * b +/- rem` across ALL `b in R union P1` (~0.05 ms!)
    // Finds direct 5-7 op hits AND feeds small `q` into 2-level factor!
    if (best.total_cost > 6) {
        const uint32_t nb = tbl.p1_end;
        for (uint32_t bi = 0; bi < nb; ++bi) {
            const P2Entry& eb = tbl.entries[bi];
            uint64_t vb = eb.val;
            if (vb < 16 || vb >= T) continue;
            int cb = eb.cost; // 0 or 1
            if (cb + 3 >= best.total_cost) continue;

            uint64_t q = T / vb;
            uint64_t rem = T % vb;

            auto check_qr = [&](uint64_t qv, uint64_t rv, uint8_t op_r) {
                if (qv == 0) return;
                uint32_t ri = 0;
                int cr = 0;
                bool has_r = (rv != 0);
                Atom rat;
                if (has_r) {
                    const P2Entry* er = tbl.find_fast(rv, ri);
                    if (!er) return;
                    cr = er->cost;
                    rat.val = rv; rat.u = ri; rat.cost = er->cost; rat.is_binop = false;
                }
                int base_extra = cb + 1 + (has_r ? (cr + 1) : 0);
                int q_cap = best.total_cost - base_extra - 1;
                if (q_cap < 0) return;

                // Quick atom check on `qv` (cost 0..3)
                Atom qa = find_atom(tbl, qv, std::min(q_cap, 3), false);
                if (qa.cost <= q_cap) {
                    int tot = qa.cost + base_extra;
                    if (tot < best.total_cost) {
                        Atom bat;
                        bat.val = vb; bat.u = bi; bat.cost = eb.cost; bat.is_binop = false;
                        best.total_cost = tot;
                        best.has_inner = false;
                        best.out_atoms.clear();
                        best.out_atoms.push_back(qa);
                        best.out_atoms.push_back(bat);
                        best.out_has_rem = has_r;
                        best.out_rem_op = op_r;
                        best.out_m_is_lhs = true;
                        best.out_rem = rat;
                        best.has_div = false;
                    }
                } else if (q_cap >= 4 && bit_len(qv) <= 36 && saved_splits.size() < 48) {
                    Atom bat;
                    bat.val = vb; bat.u = bi; bat.cost = eb.cost; bat.is_binop = false;
                    double scv = static_cast<double>(base_extra) + static_cast<double>(bit_len(qv)) / 7.5;
                    saved_splits.push_back(SavedSplit{scv, qv, cb, std::vector<Atom>{bat},
                                                      has_r, op_r, rat});
                }
            };

            check_qr(q, rem, OP_ADD);
            if (rem != 0 && static_cast<__uint128_t>(q + 1) * vb <= lim) {
                check_qr(q + 1, vb - rem, OP_SUB);
            }
        }
    }

    // Stage 3: 2-Level Nested Factor on the Top-6 saved splits `(Q, D1, rem1)`!
    // Solves `T = (M_in +/- r2) * D1 +/- r1` where `Q` is typically 24-40 bits (~0.3 ms per split!)
    if (best.total_cost > 6 && !saved_splits.empty()) {
        std::sort(saved_splits.begin(), saved_splits.end(),
                  [](const SavedSplit& a, const SavedSplit& b) { return a.score < b.score; });

        int tried = 0;
        for (const auto& sp : saved_splits) {
            if (tried >= 6) break;
            int outer_extra = sp.d1_cost + 1 + (sp.has_rem ? (static_cast<int>(sp.rem_atom.cost) + 1) : 0);
            int q_cap = best.total_cost - outer_extra - 1;
            if (q_cap < 2) continue;
            ++tried;

            // 3a. Check Q as cost-4 Atom (`P2 op P1`)
            if (q_cap >= 4) {
                Atom qa4 = find_atom(tbl, sp.Q, 4, true);
                if (qa4.cost <= q_cap) {
                    int tot = qa4.cost + outer_extra;
                    if (tot < best.total_cost) {
                        best.total_cost = tot;
                        best.has_inner = false;
                        best.out_atoms = sp.d1_atoms;
                        best.out_atoms.push_back(qa4);
                        best.out_has_rem = sp.has_rem;
                        best.out_rem_op = sp.rem_op;
                        best.out_m_is_lhs = true;
                        best.out_rem = sp.rem_atom;
                        best.has_div = false;
                        q_cap = best.total_cost - outer_extra - 1;
                    }
                }
            }
            if (q_cap < 3) continue;

            // 3b. Factor `Q +/- r2` for `r2 in R` (fast because Q <= 42 bits!)
            for (int r2 = 0; r2 < tbl.kit_size; ++r2) {
                uint64_t r2v = tbl.kit_vals[r2];
                Atom r2a;
                r2a.val = r2v; r2a.u = static_cast<uint32_t>(r2); r2a.cost = 0; r2a.is_binop = false;

                auto try_Q_inner = [&](uint64_t MQ, uint8_t in_op) {
                    if (MQ <= 1 || MQ > lim) return;
                    int inner_cap = best.total_cost - outer_extra - 2; // -1 for +/-r2, -1 to strictly improve
                    if (inner_cap < 1) return;
                    int mc = 0;
                    if (solve_product_dp(tbl, MQ, inner_cap, 48, true, false, sc, tmp_atoms, mc, nullptr)) {
                        int tot = mc + 1 + outer_extra;
                        if (tot < best.total_cost) {
                            best.total_cost = tot;
                            best.has_inner = true;
                            best.in_atoms = tmp_atoms;
                            best.in_has_rem = true;
                            best.in_rem_op = in_op;
                            best.in_m_is_lhs = true;
                            best.in_rem = r2a;
                            best.out_atoms = sp.d1_atoms;
                            best.out_has_rem = sp.has_rem;
                            best.out_rem_op = sp.rem_op;
                            best.out_m_is_lhs = true;
                            best.out_rem = sp.rem_atom;
                            best.has_div = false;
                        }
                    }
                };

                if (sp.Q > r2v) try_Q_inner(sp.Q - r2v, OP_ADD);
                if (static_cast<__uint128_t>(sp.Q) + r2v <= lim) try_Q_inner(sp.Q + r2v, OP_SUB);
                if (best.total_cost <= 6) break;
            }
        }
    }

    // Stage 4: Factor `M = T +/- r` for `r in P1` (cost of r = 1 -> rem_extra = 2!)
    // Only triggered when `best.total_cost > 7`, using fast smooth filter (`max_batches = 24`)!
    if (best.total_cost > 7 && p1_offset_budget > 0) {
        uint32_t n_p1 = tbl.p1_end - tbl.p1_begin;
        uint32_t step = (n_p1 > static_cast<uint32_t>(p1_offset_budget))
                            ? (n_p1 / static_cast<uint32_t>(p1_offset_budget))
                            : 1;
        int checked = 0;
        for (uint32_t idx = tbl.p1_begin; idx < tbl.p1_end && checked < p1_offset_budget; idx += step) {
            ++checked;
            uint64_t rv = tbl.entries[idx].val;
            Atom rat;
            rat.val = rv; rat.u = idx; rat.cost = 1; rat.is_binop = false;

            if (T > rv) try_M(T - rv, true, OP_ADD, rat, 24, true, false, false);
            if (static_cast<__uint128_t>(T) + rv <= lim) try_M(T + rv, true, OP_SUB, rat, 24, true, false, false);
            if (best.total_cost <= 7) break;
        }
    }

    // Stage 5: Division-wrapped `T = (M +/- r) / c` for small `c in R` (`2 <= c <= 12`) if still > 7!
    if (best.total_cost > 7) {
        int c_tried = 0;
        for (int ci = 0; ci < tbl.kit_size && c_tried < 4; ++ci) {
            uint64_t cv = tbl.kit_vals[ci];
            if (cv < 2 || cv > 16) continue;
            if (static_cast<__uint128_t>(T) * cv > lim) continue;
            ++c_tried;
            uint64_t Tc = T * cv;
            for (int r = 0; r < tbl.kit_size; ++r) {
                uint64_t rv = tbl.kit_vals[r];
                Atom rat;
                rat.val = rv; rat.u = static_cast<uint32_t>(r); rat.cost = 0; rat.is_binop = false;

                auto try_div_M = [&](uint64_t M, uint8_t op_r) {
                    if (M <= 1 || M > lim) return;
                    int m_cap = best.total_cost - 3; // -1 for +/-r, -1 for /c, -1 to improve
                    if (m_cap < 1) return;
                    int mc = 0;
                    if (solve_product_dp(tbl, M, m_cap, 32, true, false, sc, tmp_atoms, mc, nullptr)) {
                        int tot = mc + 2;
                        if (tot < best.total_cost) {
                            best.total_cost = tot;
                            best.has_inner = false;
                            best.out_atoms = tmp_atoms;
                            best.out_has_rem = true;
                            best.out_rem_op = op_r;
                            best.out_m_is_lhs = true;
                            best.out_rem = rat;
                            best.has_div = true;
                            best.div_reg = static_cast<uint8_t>(ci);
                        }
                    }
                };
                if (Tc > rv) try_div_M(Tc - rv, OP_ADD);
                if (static_cast<__uint128_t>(Tc) + rv <= lim) try_div_M(Tc + rv, OP_SUB);
                if (best.total_cost <= 7) break;
            }
            if (best.total_cost <= 7) break;
        }
    }

    return best;
}

// =========================================================================
// Persistent Kit Builders tuned for Factor-MITM & Modular-MITM
// =========================================================================
enum class MitmKitShape {
    DenseFactor,    // Dense small primes + 6..15 bit anchors for Factor-MITM
    WideFactor,     // Small primes + anchors up to max_target^(0.36)
    CompactFactor,  // K = 28..34 (minimal kit overhead for smaller / medium puzzles)
    LogSpread,      // Log-uniform anchors up to max_target^(0.46)
    BeamMedium,     // High-diversity odd anchors up to 2^18.5 -> max |P2| (~185k) for P2-Beam!
    BeamWide,       // High-diversity odd anchors up to 2^23 -> large P2 divisors for P2-DivScan!
    BeamCompact     // High-diversity K = 30..36 -> minimal kit overhead for medium independent puzzles!
};

inline int build_mitm_kit(MachineState& st, const PuzzleStructure& ps, MitmKitShape shape, uint64_t seed) {
    const uint64_t lim = st.limit;
    const uint64_t M = std::max<uint64_t>(ps.max_target, 64);
    const int n_targets = static_cast<int>(ps.sorted_targets.size());
    const int max_safe_K = st.num_regs - 4; // reserve 1 delta reg + 3 scratch regs (s0, s1, s2)!

    int target_K = 42;
    if (shape == MitmKitShape::CompactFactor || shape == MitmKitShape::BeamCompact) {
        target_K = std::min((n_targets <= 14 ? 26 : 34), max_safe_K);
    } else if (n_targets <= 12) {
        target_K = std::min(28, max_safe_K);
    } else if (ps.max_bits <= 26) {
        target_K = std::min(28, max_safe_K);
    } else if (ps.max_bits <= 42) {
        target_K = std::min(38, max_safe_K);
    } else {
        target_K = std::min(44, max_safe_K);
    }
    target_K = std::max(target_K, static_cast<int>(st.puzzle->starting_values.size()) + 2);
    target_K = std::min(target_K, max_safe_K);

    int k_cur = static_cast<int>(st.puzzle->starting_values.size());
    auto add_kit_op = [&](uint8_t op, uint8_t ra, uint8_t rb) -> bool {
        if (k_cur >= target_K) return false;
        uint64_t out = 0;
        if (!apply_op(op, st.regs[ra], st.regs[rb], lim, out)) return false;
        if (st.find_reg(out) >= 0) return false;
        if (st.emit(op, ra, rb, static_cast<uint8_t>(k_cur), 10) < 0) return false;
        ++k_cur;
        return true;
    };

    // Always seed 1, 2, 3, 5, 7 (super cheap, unlocks exact small prime factors at cost 0!)
    if (st.find_reg(1) < 0 && k_cur < target_K) add_kit_op(OP_DIV, 0, 0);
    auto seed_small = [&](uint64_t want) {
        if (want > lim || st.find_reg(want) >= 0 || k_cur >= target_K) return;
        for (int a = 0; a < k_cur; ++a) {
            for (int b = a; b < k_cur; ++b) {
                uint64_t va = st.regs[a], vb = st.regs[b], out = 0;
                if (apply_op(OP_ADD, va, vb, lim, out) && out == want) { add_kit_op(OP_ADD, static_cast<uint8_t>(a), static_cast<uint8_t>(b)); return; }
                if (apply_op(OP_MUL, va, vb, lim, out) && out == want) { add_kit_op(OP_MUL, static_cast<uint8_t>(a), static_cast<uint8_t>(b)); return; }
                if (va > vb && va - vb == want) { add_kit_op(OP_SUB, static_cast<uint8_t>(a), static_cast<uint8_t>(b)); return; }
                if (vb > va && vb - va == want) { add_kit_op(OP_SUB, static_cast<uint8_t>(b), static_cast<uint8_t>(a)); return; }
            }
        }
    };
    bool is_beam_kit = (shape == MitmKitShape::BeamMedium ||
                        shape == MitmKitShape::BeamWide ||
                        shape == MitmKitShape::BeamCompact);
    if (!is_beam_kit) {
        seed_small(2);
        seed_small(3);
        seed_small(5);
        seed_small(7);
        if (shape == MitmKitShape::DenseFactor || shape == MitmKitShape::CompactFactor) {
            seed_small(4);
            seed_small(11);
            seed_small(13);
            seed_small(17);
            seed_small(19);
            seed_small(23);
        }
    }

    double logM = std::log2(static_cast<double>(M));
    double logLim = std::log2(static_cast<double>(lim));
    double max_anchor_log = 15.0;
    if (shape == MitmKitShape::BeamMedium) {
        max_anchor_log = std::min(std::max(11.0, logM * 0.31), std::min(19.0, logLim * 0.46));
    } else if (shape == MitmKitShape::BeamWide) {
        max_anchor_log = std::min(std::max(12.0, logM * 0.39), std::min(24.0, logLim * 0.49));
    } else if (shape == MitmKitShape::BeamCompact) {
        max_anchor_log = std::min(std::max(10.0, logM * 0.30), std::min(17.5, logLim * 0.45));
    } else if (shape == MitmKitShape::DenseFactor) {
        max_anchor_log = std::min(std::max(11.0, logM * 0.27), logLim * 0.45);
    } else if (shape == MitmKitShape::CompactFactor) {
        max_anchor_log = std::min(std::max(10.0, logM * 0.28), logLim * 0.45);
    } else if (shape == MitmKitShape::WideFactor) {
        max_anchor_log = std::min(logM * 0.36, logLim * 0.48);
    } else {
        max_anchor_log = std::min(logM * 0.46, logLim * 0.52);
    }

    SplitMix64 rng(seed);
    std::vector<double> desired_logs;
    int slots_left = target_K - k_cur;
    for (int i = 0; i < slots_left; ++i) {
        double frac = static_cast<double>(i + 1) / static_cast<double>(slots_left + 1);
        double want = 2.8 + frac * std::max(1.0, max_anchor_log - 2.8);
        if (shape == MitmKitShape::DenseFactor) {
            // Slight concentration around 7..13 bits for maximum P2 density in 14..22 bits!
            want = 3.0 + std::pow(frac, 0.85) * std::max(1.0, max_anchor_log - 3.0);
        }
        want += ((static_cast<double>(rng.next() & 0xFFFF) / 65536.0) - 0.5) * 0.5;
        want = std::clamp(want, 2.5, std::max(2.5, max_anchor_log));
        desired_logs.push_back(want);
    }
    std::sort(desired_logs.begin(), desired_logs.end());

    for (double want_log : desired_logs) {
        if (k_cur >= target_K) break;
        double best_score = 1e18;
        uint8_t best_op = 0, best_a = 0, best_b = 0;
        bool found = false;

        for (int a = 0; a < k_cur; ++a) {
            uint64_t va = st.regs[a];
            for (int b = a; b < k_cur; ++b) {
                uint64_t vb = st.regs[b];
                auto eval_cand = [&](uint8_t op, uint8_t ra, uint8_t rb, uint64_t val) {
                    if (val <= 1 || val > lim) return;
                    if (st.find_reg(val) >= 0) return;
                    double lv = std::log2(static_cast<double>(val));
                    double err = std::abs(lv - want_log);
                    // Favor odd / coprime-to-6 values (maximize distinct products & residues!)
                    double bonus = 0.0;
                    if ((val & 1ULL) != 0) bonus -= 0.08;
                    if ((val % 3) != 0) bonus -= 0.04;
                    if ((val % 5) != 0) bonus -= 0.02;
                    double jit = (static_cast<double>(hash_u64(val ^ seed) & 0xFFFF) / 65536.0) * 0.07;
                    double sc = err + bonus + jit;
                    if (sc < best_score) {
                        best_score = sc;
                        best_op = op; best_a = ra; best_b = rb;
                        found = true;
                    }
                };
                uint64_t out = 0;
                if (apply_op(OP_ADD, va, vb, lim, out)) eval_cand(OP_ADD, static_cast<uint8_t>(a), static_cast<uint8_t>(b), out);
                if (apply_op(OP_MUL, va, vb, lim, out)) eval_cand(OP_MUL, static_cast<uint8_t>(a), static_cast<uint8_t>(b), out);
                if (va > vb) eval_cand(OP_SUB, static_cast<uint8_t>(a), static_cast<uint8_t>(b), va - vb);
                else if (vb > va) eval_cand(OP_SUB, static_cast<uint8_t>(b), static_cast<uint8_t>(a), vb - va);
                if (vb > 0 && (va % vb) == 0) eval_cand(OP_DIV, static_cast<uint8_t>(a), static_cast<uint8_t>(b), va / vb);
                if (va > 0 && (vb % va) == 0) eval_cand(OP_DIV, static_cast<uint8_t>(b), static_cast<uint8_t>(a), vb / va);
            }
        }
        if (found) add_kit_op(best_op, best_a, best_b);
        else break;
    }

    return k_cur;
}

// =========================================================================
// Solve a list of targets using a built P2Table with Factor-MITM + Delta-Chaining!
// =========================================================================
inline void solve_targets_with_factor_mitm(MachineState& st, const P2Table& tbl,
                                           const std::vector<uint64_t>& targets,
                                           FlatHashMap<uint8_t>& covered,
                                           uint8_t reg_prev, uint8_t s0, uint8_t s1, uint8_t s2,
                                           int p1_offset_budget = 260) {
    BeamConfig fallback_cfg;
    fallback_cfg.beam_width = 32;
    fallback_cfg.max_depth = 8;
    fallback_cfg.max_expansions = 128;

    bool has_prev = false;
    uint64_t prev_val = 0;

    for (uint64_t T : targets) {
        if (covered.contains(T)) continue;

        FactorPlan direct_plan = query_factor_mitm(tbl, T, 11, p1_offset_budget);

        // Delta-chaining: compare direct `T` vs `prev_T + delta` (costs `1 + cost(delta)`)!
        FactorPlan delta_plan;
        bool use_delta = false;
        if (has_prev && T > prev_val) {
            uint64_t delta = T - prev_val;
            if (delta < T / 2) { // only worth querying when delta is meaningfully smaller
                int delta_cap = std::min(10, direct_plan.total_cost - 2);
                if (delta_cap >= 0) {
                    delta_plan = query_factor_mitm(tbl, delta, delta_cap, p1_offset_budget / 2);
                    if (delta_plan.total_cost + 1 < direct_plan.total_cost) {
                        use_delta = true;
                    }
                }
            }
        }

        bool ok = false;
        size_t snap_len = st.prog.size();
        auto snap_regs = st.regs;
        auto snap_mask = st.defined_mask;
        auto snap_pin = st.pin;

        if (use_delta) {
            int r_del = emit_factor_plan(st, tbl, delta_plan, s0, s1, s2);
            if (r_del >= 0) {
                // `reg_prev = reg_prev + r_del` (reads both before writing!)
                int r_fin = st.emit(OP_ADD, reg_prev, static_cast<uint8_t>(r_del), reg_prev, 8);
                if (r_fin >= 0 && st.regs[reg_prev] == T) {
                    ok = true;
                    covered.insert_if_absent(T, 1);
                    has_prev = true;
                    prev_val = T;
                }
            }
        } else if (direct_plan.total_cost < 1000000) {
            size_t before_emit = st.prog.size();
            int r_fin = emit_factor_plan(st, tbl, direct_plan, s0, s1, s2);
            if (r_fin >= 0 && st.regs[r_fin] == T) {
                // Redirect the final emitted instruction directly into `reg_prev` (zero extra ops!)
                if (st.prog.size() > before_emit && r_fin == static_cast<int>(s0)) {
                    st.prog.back().d = reg_prev;
                    st.regs[reg_prev] = T;
                    st.defined_mask |= (1ULL << reg_prev);
                    st.pin[reg_prev] = 8;
                    st.live_dirty = true;
                    st.p1_dirty = true;
                    has_prev = true;
                    prev_val = T;
                }
                ok = true;
                covered.insert_if_absent(T, 1);
            }
        }

        if (!ok) {
            st.prog.resize(snap_len);
            st.regs = snap_regs;
            st.defined_mask = snap_mask;
            st.pin = snap_pin;
            st.live_dirty = true;
            st.p1_dirty = true;

            int r_out = solve_one_target(st, T, fallback_cfg, 1);
            if (r_out >= 0 && st.regs[r_out] == T) {
                covered.insert_if_absent(T, 1);
            }
        }
    }
}

// =========================================================================
// Full Factor-MITM Strategy (for independent & general large puzzles!)
// =========================================================================
inline Program run_p2_mitm_strategy(const Puzzle& p, const PuzzleStructure& ps,
                                    MitmKitShape shape, uint64_t seed, size_t max_p2 = 1500000) {
    MachineState st;
    st.init(p);

    int k_size = build_mitm_kit(st, ps, shape, seed);
    if (k_size + 4 > p.registers) return Program{};
    uint8_t reg_prev = static_cast<uint8_t>(k_size);
    uint8_t s0 = static_cast<uint8_t>(k_size + 1);
    uint8_t s1 = static_cast<uint8_t>(k_size + 2);
    uint8_t s2 = static_cast<uint8_t>(k_size + 3);

    uint64_t cap = p.value_limit;
    if (ps.max_target < p.value_limit / 4) {
        cap = std::min(p.value_limit, ps.max_target * 4);
    }

    P2Table tbl;
    tbl.build(st, k_size, cap, max_p2);

    FlatHashMap<uint8_t> covered(ps.sorted_targets.size() * 2 + 8);
    for (int r = 0; r < k_size; ++r) covered.insert_if_absent(st.regs[r], 1);

    solve_targets_with_factor_mitm(st, tbl, ps.sorted_targets, covered, reg_prev, s0, s1, s2, 64);
    return st.prog;
}

// =========================================================================
// P2-Guided Backward Beam + Filtered P2 Divisor Scan (`BeamChainPlan`)!
// Finds multi-step Horner/mixed-radix chains `V_{i+1} = V_i * b_i +/- r_i`
// with `b_i, r_i in P2Table` (cost 0..2) and `V_0` an Atom (cost 0..4).
// Uses at most 2 scratch regs during chain emission (`s0`, `s1`) + `s2` for cost-4 base!
// =========================================================================
struct BeamChainStep {
    uint32_t b_idx = 0; // index in tbl.entries (or kit reg if is_div)
    uint32_t r_idx = 0; // index in tbl.entries (when has_rem)
    uint8_t rem_op = OP_ADD;
    bool has_rem = false;
    bool is_div = false;
};

struct BeamChainPlan {
    int total_cost = 1000000;
    Atom base;
    std::vector<BeamChainStep> steps; // forward execution order (from base -> T)
};

inline int emit_beam_chain(MachineState& st, const P2Table& tbl, const BeamChainPlan& plan,
                           uint8_t s0, uint8_t s1, uint8_t s2) {
    if (plan.total_cost >= 1000000 || plan.base.cost == 255) return -1;
    int cur = emit_atom(st, tbl, plan.base, s0, s1);
    if (cur < 0) return -1;
    (void)s2;

    for (const auto& step : plan.steps) {
        if (step.is_div) {
            cur = st.emit(OP_DIV, static_cast<uint8_t>(cur), static_cast<uint8_t>(step.b_idx), s0, 0);
            if (cur < 0) return -1;
        } else {
            int rb = tbl.emit_entry(st, step.b_idx, s1);
            if (rb < 0) return -1;
            cur = st.emit(OP_MUL, static_cast<uint8_t>(cur), static_cast<uint8_t>(rb), s0, 0);
            if (cur < 0) return -1;
            if (step.has_rem) {
                int rr = tbl.emit_entry(st, step.r_idx, s1);
                if (rr < 0) return -1;
                cur = st.emit(step.rem_op, static_cast<uint8_t>(cur), static_cast<uint8_t>(rr), s0, 0);
                if (cur < 0) return -1;
            }
        }
    }
    return cur;
}

inline BeamChainPlan query_p2_beam(const P2Table& tbl, uint64_t T, int cost_cap = 11,
                                   int beam_w = 36, int max_depth = 3, bool do_p2_divscan = true) {
    BeamChainPlan best;
    best.total_cost = cost_cap + 1;
    const uint64_t lim = tbl.limit;

    // 0. Direct Atom up to cost 3 (fast!)
    {
        Atom a = find_atom(tbl, T, std::min(3, cost_cap), false);
        if (a.cost < best.total_cost) {
            best.total_cost = a.cost;
            best.base = a;
            best.steps.clear();
            if (best.total_cost <= 3) return best;
        }
    }
    if (best.total_cost > 4 && T <= (1ULL << 42)) {
        Atom a4 = find_atom(tbl, T, 4, true);
        if (a4.cost < best.total_cost) {
            best.total_cost = a4.cost;
            best.base = a4;
            best.steps.clear();
            if (best.total_cost <= 4) return best;
        }
    }

    struct BNode {
        uint64_t v = 0;
        int g = 0;
        int parent = -1;
        BeamChainStep step{};
    };
    std::vector<BNode> arena;
    arena.reserve(static_cast<size_t>(beam_w) * static_cast<size_t>(max_depth + 2) + 64);
    arena.push_back(BNode{T, 0, -1, BeamChainStep{}});

    auto record_solution = [&](int node_idx, const Atom& base_at, int extra_g, const BeamChainStep* final_step) {
        int tot = arena[node_idx].g + extra_g + static_cast<int>(base_at.cost);
        if (tot >= best.total_cost) return;
        best.total_cost = tot;
        best.base = base_at;
        best.steps.clear();
        if (final_step) best.steps.push_back(*final_step);
        for (int cur = node_idx; cur > 0; cur = arena[cur].parent) {
            best.steps.push_back(arena[cur].step);
        }
    };

    FlatHashMap<int> best_g(static_cast<size_t>(beam_w) * 16 + 128);
    best_g.insert_or_assign(T, 0);

    std::vector<int> cur_layer = {0};

    struct NextItem {
        double f = 0.0;
        BNode nd;
    };
    std::vector<NextItem> next_cands;
    next_cands.reserve(static_cast<size_t>(beam_w) * 64);

    // 1. P1-Divisor Multi-Step Backward Beam (very fast: loops over R union P1!)
    const uint32_t nb = tbl.p1_end;
    for (int depth = 0; depth < max_depth && !cur_layer.empty(); ++depth) {
        next_cands.clear();

        for (int nid : cur_layer) {
            const BNode cur = arena[nid];
            if (cur.g + 2 >= best.total_cost) continue;
            const uint64_t V = cur.v;
            const int g = cur.g;

            // (a) Try exact small multiplication `V * c` -> `T = (V*c) / c` only at depth 0 for near-limit
            if (depth == 0 && static_cast<double>(V) > 0.72 * static_cast<double>(lim)) {
                for (int ci = 0; ci < tbl.kit_size; ++ci) {
                    uint64_t vc = tbl.kit_vals[ci];
                    if (vc < 2 || vc > 8) continue;
                    if (static_cast<__uint128_t>(V) * vc > lim) continue;
                    uint64_t Vc = V * vc;
                    int ng = g + 1;
                    if (ng + 2 >= best.total_cost) continue;
                    BeamChainStep stp;
                    stp.b_idx = static_cast<uint32_t>(ci);
                    stp.is_div = true;
                    next_cands.push_back(NextItem{
                        static_cast<double>(ng) + std::log2(static_cast<double>(Vc)) / 7.2,
                        BNode{Vc, ng, nid, stp}
                    });
                }
            }

            // (b) Division steps `V = q * b +/- rem` for `b in R union P1`, `rem in P2Table`
            for (uint32_t bi = 0; bi < nb; ++bi) {
                const P2Entry& eb = tbl.entries[bi];
                uint64_t vb = eb.val;
                if (vb < 2 || vb >= V) continue;
                int cb = eb.cost;
                if (g + cb + 1 >= best.total_cost) continue;

                uint64_t q = static_cast<uint64_t>((static_cast<__uint128_t>(V) * tbl.p1_inv[bi]) >> 64);
                uint64_t prod = q * vb;
                if (prod > V) { --q; prod -= vb; }
                uint64_t rem = V - prod;

                auto handle_q = [&](uint64_t qv, int step_cost, const BeamChainStep& stp) {
                    int ng = g + step_cost;
                    if (ng >= best.total_cost) return;
                    // O(1) direct P2Table hit on qv!
                    uint32_t qi = 0;
                    if (const P2Entry* eq = tbl.find_fast(qv, qi)) {
                        if (ng + static_cast<int>(eq->cost) < best.total_cost) {
                            Atom qa;
                            qa.val = qv; qa.u = qi; qa.cost = eq->cost; qa.is_binop = false;
                            record_solution(nid, qa, step_cost, &stp);
                        }
                        return;
                    }
                    if (ng + 2 >= best.total_cost) return;
                    if (const int* og = best_g.find(qv); og && *og <= ng) return;
                    double f = static_cast<double>(ng) + std::log2(static_cast<double>(qv)) / 7.4;
                    next_cands.push_back(NextItem{f, BNode{qv, ng, nid, stp}});
                };

                if (rem == 0) {
                    BeamChainStep stp{bi, 0, OP_ADD, false, false};
                    handle_q(q, cb + 1, stp);
                    continue;
                }

                // Check `rem` in P2Table (cost 0..2)
                if (tbl.bloom.may_contain(rem)) {
                    uint32_t ri = 0;
                    if (const P2Entry* er = tbl.find_fast(rem, ri)) {
                        BeamChainStep stp{bi, ri, OP_ADD, true, false};
                        handle_q(q, cb + 1 + static_cast<int>(er->cost) + 1, stp);
                    }
                }
                // Check `vb - rem` in P2Table (for `q + 1`)
                uint64_t rem2 = vb - rem;
                if (tbl.bloom.may_contain(rem2) && static_cast<__uint128_t>(q + 1) * vb <= lim) {
                    uint32_t ri2 = 0;
                    if (const P2Entry* er2 = tbl.find_fast(rem2, ri2)) {
                        BeamChainStep stp{bi, ri2, OP_SUB, true, false};
                        handle_q(q + 1, cb + 1 + static_cast<int>(er2->cost) + 1, stp);
                    }
                }
            }
        }

        std::sort(next_cands.begin(), next_cands.end(), [](const NextItem& a, const NextItem& b) {
            return a.f < b.f;
        });

        cur_layer.clear();
        int c3_checks = 0;
        int c4_checks = 0;
        for (const auto& it : next_cands) {
            if (static_cast<int>(cur_layer.size()) >= beam_w) break;
            if (it.nd.g + 2 >= best.total_cost) continue;
            if (const int* og = best_g.find(it.nd.v); og && *og <= it.nd.g) continue;
            best_g.insert_or_assign(it.nd.v, it.nd.g);

            int nid = static_cast<int>(arena.size());
            arena.push_back(it.nd);

            // Fast cost-3 (`P2 op R`) closure check on top beam nodes!
            if (c3_checks < 28 && it.nd.g + 3 < best.total_cost) {
                ++c3_checks;
                Atom a3 = find_atom(tbl, it.nd.v, 3, false);
                if (a3.cost <= 3 && it.nd.g + static_cast<int>(a3.cost) < best.total_cost) {
                    record_solution(nid, a3, 0, nullptr);
                }
            }
            // Selective cost-4 (`P2 op P1`) check on promising small-`v` nodes!
            if (c4_checks < 6 && it.nd.g + 4 < best.total_cost && it.nd.v <= (1ULL << 38)) {
                ++c4_checks;
                Atom a4 = find_atom(tbl, it.nd.v, 4, true);
                if (a4.cost <= 4 && it.nd.g + static_cast<int>(a4.cost) < best.total_cost) {
                    record_solution(nid, a4, 0, nullptr);
                }
            }

            if (it.nd.g + 2 < best.total_cost) {
                cur_layer.push_back(nid);
            }
        }
    }

    // 2. Targeted Reverse P2 Divisor Scan `T = q * b +/- rem` (`b in P2`, `rem in P2`, `q in P2/P3/P4`)!
    // Iterates BACKWARDS from the largest P2 entries down so `q = T / b` is small (~16..32 bits -> high hit rate)!
    if (do_p2_divscan && best.total_cost > 7 && T > (1ULL << 34)) {
        const uint64_t b_lo = std::max<uint64_t>(1ULL << 15, T >> 34);
        const uint64_t b_hi = T >> 8;
        const size_t NE = tbl.entries.size();
        size_t scanned = 0;
        const size_t max_scan = 55000;
        for (size_t bi = NE; bi-- > tbl.p1_end && scanned < max_scan;) {
            const P2Entry& eb = tbl.entries[bi];
            uint64_t vb = eb.val;
            if (vb < b_lo || vb > b_hi) continue;
            ++scanned;
            int cb = eb.cost; // 2
            if (cb + 3 >= best.total_cost) break;

            uint64_t q = T / vb;
            uint64_t rem = T % vb;
            if (rem == 0) {
                int step_c = cb + 1;
                int q_cap = std::min(4, best.total_cost - step_c - 1);
                if (q_cap >= 0) {
                    Atom qa = find_atom(tbl, q, q_cap, (q_cap >= 4 && q <= (1ULL << 38)));
                    if (qa.cost <= q_cap) {
                        BeamChainStep stp{static_cast<uint32_t>(bi), 0, OP_ADD, false, false};
                        record_solution(0, qa, step_c, &stp);
                    }
                }
                continue;
            }
            if (tbl.bloom.may_contain(rem)) {
                uint32_t ri = 0;
                if (const P2Entry* er = tbl.find_fast(rem, ri)) {
                    int step_c = cb + 1 + static_cast<int>(er->cost) + 1;
                    int q_cap = std::min(4, best.total_cost - step_c - 1);
                    if (q_cap >= 0) {
                        Atom qa = find_atom(tbl, q, q_cap, (q_cap >= 4 && er->cost <= 1 && q <= (1ULL << 36)));
                        if (qa.cost <= q_cap) {
                            BeamChainStep stp{static_cast<uint32_t>(bi), ri, OP_ADD, true, false};
                            record_solution(0, qa, step_c, &stp);
                        }
                    }
                }
            }
            uint64_t rem2 = vb - rem;
            if (tbl.bloom.may_contain(rem2) && static_cast<__uint128_t>(q + 1) * vb <= lim) {
                uint32_t ri2 = 0;
                if (const P2Entry* er2 = tbl.find_fast(rem2, ri2)) {
                    int step_c = cb + 1 + static_cast<int>(er2->cost) + 1;
                    int q_cap = std::min(4, best.total_cost - step_c - 1);
                    if (q_cap >= 0) {
                        Atom qa = find_atom(tbl, q + 1, q_cap, (q_cap >= 4 && er2->cost <= 1 && q + 1 <= (1ULL << 36)));
                        if (qa.cost <= q_cap) {
                            BeamChainStep stp{static_cast<uint32_t>(bi), ri2, OP_SUB, true, false};
                            record_solution(0, qa, step_c, &stp);
                        }
                    }
                }
            }
        }
    }

    return best;
}

inline void solve_targets_with_p2_beam(MachineState& st, const P2Table& tbl,
                                       const std::vector<uint64_t>& targets,
                                       FlatHashMap<uint8_t>& covered,
                                       uint8_t reg_prev, uint8_t s0, uint8_t s1, uint8_t s2,
                                       int beam_w = 36, int max_depth = 3) {
    BeamConfig fallback_cfg;
    fallback_cfg.beam_width = 32;
    fallback_cfg.max_depth = 8;
    fallback_cfg.max_expansions = 128;

    bool has_prev = false;
    uint64_t prev_val = 0;

    for (uint64_t T : targets) {
        if (covered.contains(T)) continue;

        BeamChainPlan direct_plan = query_p2_beam(tbl, T, 12, beam_w, max_depth, true);

        // Dual delta-chaining: compare direct `T` vs `prev + (T-prev)` AND `(T+prev) - prev`!
        BeamChainPlan delta_plan;
        int delta_mode = 0; // 0 = direct, 1 = prev + delta, 2 = sum - prev
        int best_cost_so_far = direct_plan.total_cost;
        if (has_prev && T > prev_val) {
            uint64_t delta = T - prev_val;
            int delta_cap = std::min(11, best_cost_so_far - 2);
            if (delta_cap >= 0) {
                BeamChainPlan cand = query_p2_beam(tbl, delta, delta_cap, beam_w, max_depth, (delta_cap >= 7));
                if (cand.total_cost + 1 < best_cost_so_far) {
                    best_cost_so_far = cand.total_cost + 1;
                    delta_plan = std::move(cand);
                    delta_mode = 1;
                }
            }
            if (static_cast<__uint128_t>(T) + prev_val <= tbl.limit) {
                uint64_t sum_v = T + prev_val;
                int sum_cap = std::min(11, best_cost_so_far - 2);
                if (sum_cap >= 0) {
                    BeamChainPlan cand = query_p2_beam(tbl, sum_v, sum_cap, beam_w, max_depth, (sum_cap >= 7));
                    if (cand.total_cost + 1 < best_cost_so_far) {
                        best_cost_so_far = cand.total_cost + 1;
                        delta_plan = std::move(cand);
                        delta_mode = 2;
                    }
                }
            }
        }

        bool ok = false;
        size_t snap_len = st.prog.size();
        auto snap_regs = st.regs;
        auto snap_mask = st.defined_mask;
        auto snap_pin = st.pin;

        if (delta_mode != 0) {
            int r_del = emit_beam_chain(st, tbl, delta_plan, s0, s1, s2);
            if (r_del >= 0) {
                int r_fin = (delta_mode == 1)
                    ? st.emit(OP_ADD, reg_prev, static_cast<uint8_t>(r_del), reg_prev, 8)
                    : st.emit(OP_SUB, static_cast<uint8_t>(r_del), reg_prev, reg_prev, 8);
                if (r_fin >= 0 && st.regs[reg_prev] == T) {
                    ok = true;
                    covered.insert_if_absent(T, 1);
                    has_prev = true;
                    prev_val = T;
                }
            }
        } else if (direct_plan.total_cost < 1000000) {
            size_t before_emit = st.prog.size();
            int r_fin = emit_beam_chain(st, tbl, direct_plan, s0, s1, s2);
            if (r_fin >= 0 && st.regs[r_fin] == T) {
                if (st.prog.size() > before_emit && r_fin == static_cast<int>(s0)) {
                    st.prog.back().d = reg_prev;
                    st.regs[reg_prev] = T;
                    st.defined_mask |= (1ULL << reg_prev);
                    st.pin[reg_prev] = 8;
                    st.live_dirty = true;
                    st.p1_dirty = true;
                    has_prev = true;
                    prev_val = T;
                }
                ok = true;
                covered.insert_if_absent(T, 1);
            }
        }

        if (!ok) {
            st.prog.resize(snap_len);
            st.regs = snap_regs;
            st.defined_mask = snap_mask;
            st.pin = snap_pin;
            st.live_dirty = true;
            st.p1_dirty = true;

            int r_out = solve_one_target(st, T, fallback_cfg, 1);
            if (r_out >= 0 && st.regs[r_out] == T) {
                covered.insert_if_absent(T, 1);
            }
        }
    }
}

inline Program run_p2_beam_strategy(const Puzzle& p, const PuzzleStructure& ps,
                                    MitmKitShape shape, uint64_t seed,
                                    int beam_w = 36, int max_depth = 3, size_t max_p2 = 1500000) {
    MachineState st;
    st.init(p);

    int k_size = build_mitm_kit(st, ps, shape, seed);
    if (k_size + 4 > p.registers) return Program{};
    uint8_t reg_prev = static_cast<uint8_t>(k_size);
    uint8_t s0 = static_cast<uint8_t>(k_size + 1);
    uint8_t s1 = static_cast<uint8_t>(k_size + 2);
    uint8_t s2 = static_cast<uint8_t>(k_size + 3);

    uint64_t cap = p.value_limit;
    if (ps.max_target < p.value_limit / 4) {
        cap = std::min(p.value_limit, ps.max_target * 4);
    }

    P2Table tbl;
    tbl.build(st, k_size, cap, max_p2);

    FlatHashMap<uint8_t> covered(ps.sorted_targets.size() * 2 + 8);
    for (int r = 0; r < k_size; ++r) covered.insert_if_absent(st.regs[r], 1);

    solve_targets_with_p2_beam(st, tbl, ps.sorted_targets, covered, reg_prev, s0, s1, s2, beam_w, max_depth);
    return st.prog;
}
// =========================================================================
// Hybrid Mixed Strategy: Pool-Beam for structured prefix + P2-Beam for large tail!
// =========================================================================
inline Program run_hybrid_mixed_mitm(const Puzzle& p, const PuzzleStructure& ps, uint64_t seed,
                                     MitmKitShape tail_shape = MitmKitShape::DenseFactor) {
    if (ps.bit_spread < 7 || ps.sorted_targets.size() < 8) return Program{};

    // Find natural gap in sorted target bit-lengths (handles mixed puzzles cleanly!)
    int split_bits = ps.max_bits - 5;
    int best_gap = 0;
    for (size_t i = 1; i < ps.sorted_targets.size(); ++i) {
        int b_lo = bit_len(ps.sorted_targets[i - 1]);
        int b_hi = bit_len(ps.sorted_targets[i]);
        if (b_hi >= ps.max_bits - 4 && b_hi - b_lo > best_gap) {
            best_gap = b_hi - b_lo;
            split_bits = b_lo;
        }
    }

    std::vector<uint64_t> prefix_t, tail_t;
    for (uint64_t t : ps.sorted_targets) {
        if (bit_len(t) <= split_bits) prefix_t.push_back(t);
        else tail_t.push_back(t);
    }
    if (prefix_t.empty() || tail_t.size() < 4) return Program{};

    MachineState st;
    st.init(p);

    // Phase 1: Solve structured prefix dynamically with PoolBeam (Minimal kit!)
    build_kit(st, ps, KitPreset::Minimal);
    BeamConfig cfg;
    cfg.beam_width = 48;
    cfg.max_depth = 8;
    cfg.max_expansions = 160;

    FlatHashMap<uint8_t> covered(ps.sorted_targets.size() * 2 + 8);
    for (uint64_t v : p.starting_values) covered.insert_if_absent(v, 1);

    std::vector<uint8_t> pref_done(prefix_t.size(), 0);
    int pref_rem = 0;
    for (size_t i = 0; i < prefix_t.size(); ++i) {
        if (st.find_reg(prefix_t[i]) >= 0) { pref_done[i] = 1; covered.insert_if_absent(prefix_t[i], 1); }
        else ++pref_rem;
    }
    while (pref_rem > 0) {
        int pick = -1;
        Plan best_pl;
        int best_c = 1000000;
        for (size_t i = 0; i < prefix_t.size(); ++i) {
            if (pref_done[i]) continue;
            Plan pl = close_target_upto2(st, prefix_t[i]);
            if (pl.valid && pl.cost() < best_c) {
                best_c = pl.cost();
                pick = static_cast<int>(i);
                best_pl = std::move(pl);
                if (best_c <= 1) break;
            }
        }
        if (pick >= 0) {
            int ro = execute_plan(st, best_pl, 4, 1);
            if (ro < 0 || st.regs[ro] != prefix_t[pick]) ro = build_target_safe_fallback(st, prefix_t[pick], 4);
            pref_done[pick] = 1; --pref_rem;
            covered.insert_if_absent(prefix_t[pick], 1);
        } else {
            for (size_t i = 0; i < prefix_t.size(); ++i) {
                if (!pref_done[i]) { pick = static_cast<int>(i); break; }
            }
            if (pick < 0) break;
            solve_one_target(st, prefix_t[pick], cfg, 4);
            pref_done[pick] = 1; --pref_rem;
            covered.insert_if_absent(prefix_t[pick], 1);
        }
        for (size_t i = 0; i < prefix_t.size(); ++i) {
            if (!pref_done[i] && st.find_reg(prefix_t[i]) >= 0) {
                pref_done[i] = 1; --pref_rem; covered.insert_if_absent(prefix_t[i], 1);
            }
        }
        for (uint64_t t : tail_t) {
            if (st.find_reg(t) >= 0) covered.insert_if_absent(t, 1);
        }
    }

    // Phase 2: Repurpose dead huge prefix registers into a crisp DenseFactor kit for the tail!
    // Keep all already-defined registers in 0..target_K-1 whose values are <= 2^20 (reusing small Phase-1 values for free!),
    // and overwrite huge/undefined slots with Factor-MITM anchors!
    const int target_K = std::min((tail_t.size() <= 8 ? 30 : (tail_t.size() <= 14 ? 38 : 44)), p.registers - 4);
    const uint64_t lim = st.limit;
    const double logM = std::log2(static_cast<double>(ps.max_target));
    const double max_anchor_log = (tail_shape == MitmKitShape::WideFactor || tail_shape == MitmKitShape::BeamWide)
                                      ? std::min(logM * 0.39, std::min(24.0, std::log2(static_cast<double>(lim)) * 0.49))
                                      : std::min(std::max(11.0, logM * 0.31), std::min(19.0, std::log2(static_cast<double>(lim)) * 0.46));

    std::vector<int> slots_to_fill;
    std::array<bool, MAX_REGS> in_kit{};
    for (int r = 0; r < target_K; ++r) {
        if (((st.defined_mask >> r) & 1ULL) && st.regs[r] <= (1ULL << 20)) {
            in_kit[r] = true;
            st.pin[r] = 10;
        } else {
            slots_to_fill.push_back(r);
        }
    }

    // Make sure at least one small seed exists (if somehow all starting values were huge, compute 1)
    if (st.find_reg(1) < 0 && !slots_to_fill.empty()) {
        int dst = slots_to_fill.front();
        slots_to_fill.erase(slots_to_fill.begin());
        st.emit(OP_DIV, 0, 0, static_cast<uint8_t>(dst), 10);
        in_kit[dst] = true;
    }

    SplitMix64 rng(seed);
    const int total_to_fill = static_cast<int>(slots_to_fill.size());
    for (int fi = 0; fi < total_to_fill; ++fi) {
        int dst = slots_to_fill[fi];
        double frac = static_cast<double>(fi + 1) / static_cast<double>(total_to_fill + 1);
        double want_log = 2.0 + std::pow(frac, 0.85) * std::max(1.0, max_anchor_log - 2.0);

        double best_sc = 1e18;
        uint8_t bop = 0, ba = 0, bb = 0;
        bool found = false;
        for (int a = 0; a < target_K; ++a) {
            if (!in_kit[a]) continue;
            uint64_t va = st.regs[a];
            for (int b = a; b < target_K; ++b) {
                if (!in_kit[b]) continue;
                uint64_t vb = st.regs[b];
                auto eval = [&](uint8_t op, uint8_t ra, uint8_t rb, uint64_t val) {
                    if (val <= 1 || val > lim) return;
                    // Avoid duplicates inside `in_kit`
                    for (int k = 0; k < target_K; ++k) {
                        if (in_kit[k] && st.regs[k] == val) return;
                    }
                    double sc = std::abs(std::log2(static_cast<double>(val)) - want_log)
                              + ((val & 1ULL) ? -0.08 : 0.04)
                              + ((val % 3) ? -0.04 : 0.02)
                              + (static_cast<double>(hash_u64(val ^ seed) & 0xFFFF) / 65536.0) * 0.06;
                    if (sc < best_sc) { best_sc = sc; bop = op; ba = ra; bb = rb; found = true; }
                };
                uint64_t out = 0;
                if (apply_op(OP_ADD, va, vb, lim, out)) eval(OP_ADD, static_cast<uint8_t>(a), static_cast<uint8_t>(b), out);
                if (apply_op(OP_MUL, va, vb, lim, out)) eval(OP_MUL, static_cast<uint8_t>(a), static_cast<uint8_t>(b), out);
                if (va > vb) eval(OP_SUB, static_cast<uint8_t>(a), static_cast<uint8_t>(b), va - vb);
                else if (vb > va) eval(OP_SUB, static_cast<uint8_t>(b), static_cast<uint8_t>(a), vb - va);
                if (vb > 0 && (va % vb) == 0) eval(OP_DIV, static_cast<uint8_t>(a), static_cast<uint8_t>(b), va / vb);
                if (va > 0 && (vb % va) == 0) eval(OP_DIV, static_cast<uint8_t>(b), static_cast<uint8_t>(a), vb / va);
            }
        }
        if (found) {
            st.emit(bop, ba, bb, static_cast<uint8_t>(dst), 10);
            in_kit[dst] = true;
        }
    }

    int k_actual = 0;
    while (k_actual < target_K && ((st.defined_mask >> k_actual) & 1ULL)) ++k_actual;
    if (k_actual + 4 > p.registers) return Program{};

    uint8_t reg_prev = static_cast<uint8_t>(k_actual);
    uint8_t s0 = static_cast<uint8_t>(k_actual + 1);
    uint8_t s1 = static_cast<uint8_t>(k_actual + 2);
    uint8_t s2 = static_cast<uint8_t>(k_actual + 3);

    P2Table tbl;
    tbl.build(st, k_actual, p.value_limit, 1400000);

    // Filter out any already-covered tail targets, also check quick 1-2 op closes from live regs
    std::vector<uint64_t> rem_tail;
    for (uint64_t T : tail_t) {
        if (covered.contains(T)) continue;
        Plan quick = close_target_upto2(st, T);
        if (quick.valid && quick.cost() <= 2) {
            int ro = execute_plan(st, quick, 1, 0);
            if (ro >= 0 && st.regs[ro] == T) { covered.insert_if_absent(T, 1); continue; }
        }
        rem_tail.push_back(T);
    }

    solve_targets_with_p2_beam(st, tbl, rem_tail, covered, reg_prev, s0, s1, s2, 36, 3);
    return st.prog;
}

} // namespace elf
