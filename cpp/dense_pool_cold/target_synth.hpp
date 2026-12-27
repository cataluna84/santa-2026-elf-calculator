#pragma once

// Scratch-register-aware exact target synthesizer over an ExactC3Table.
// Supports:
//   - Direct C0..C3 lookup (0..3 ops, <= 2 scratch)
//   - Binary split (a +/-/*// b with a in C0..C2, b in C0..C3, <= 3 scratch)
//   - 1-stage QR-MITM (T = u*q +/- r, <= 3 scratch) with u/q/r dedup
//   - Factor-Down (T = (T/m) * m for m | T, works even when L/T ~ 1.001x!)
//   - Overshoot-QR (T = (T*d) / d for T*d <= L, huge lift on ind50!)
//   - Near-Anchor Shift (T = p_hi +/- Delta, unlocking Overshoot-QR on Delta even on ind60!)
//   - 2-stage Cascaded QR-MITM (T = u1*q1 +/- (u2*q2 +/- r2), <= 4 scratch)
//   - Guaranteed multi-step base-reduction fallback (<= 3 scratch)

#include "exact_c3_table.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace dense_pool {

enum class RecipeKind : uint8_t {
    None = 0,
    Direct = 1,      // val = table(m0)
    Binary = 2,      // val = table(m0) op table(m1)
    QR = 3,          // val = table(m0) * table(m1) +/- table(m2)  (or +/- table(m2) - prod)
    WrapMul = 4,     // val = sub * table(m0)   (Factor-Down)
    WrapDiv = 5,     // val = sub / table(m0)   (Overshoot-Div)
    WrapAddSub = 6,  // val = table(m0) + sub, table(m0) - sub, or sub - table(m0)
    Cascade = 7,     // val = (table(m0) * table(m1)) +/- sub (2-stage cascaded QR-MITM)
    Fallback = 8,    // val = table(m0) * sub + table(m1) (recursive chain)
};

struct Recipe {
    RecipeKind kind = RecipeKind::None;
    int cost = 1000000;
    int64_t value = 0;
    char op = '+';        // for Binary, QR ('+' => u*q+r, '-' => u*q-r, 'r' => r-u*q), WrapAddSub
    uint32_t m0 = kMetaInvalid;
    uint32_t m1 = kMetaInvalid;
    uint32_t m2 = kMetaInvalid;
    int64_t v0 = 0;
    int64_t v1 = 0;
    int64_t v2 = 0;
    int extra_reg = -1;   // if >= 0 in WrapAddSub, read this live physical register directly (0 ops!)
    std::shared_ptr<Recipe> sub;

    bool valid() const noexcept { return kind != RecipeKind::None && cost < 999999; }
};

struct LiveAnchor {
    int64_t val = 0;
    int reg = -1;
};

struct CascCand {
    uint32_t mu = kMetaInvalid;
    uint32_t mq = kMetaInvalid;
    int64_t u = 0;
    int64_t q = 0;
    int64_t prod = 0;
    int64_t r = 0;
    int base_cost = 0;
    char op = '+';
};

struct SynthTelemetry {
    int direct_hits = 0;
    int binary_hits = 0;
    int qr_hits = 0;
    int factor_down_hits = 0;
    int overshoot_hits = 0;
    int shift_hits = 0;
    int shift_overshoot_hits = 0;
    int cascaded_hits = 0;
    int fallback_hits = 0;
};

// Emit `table(ma) op table(mb)` into `dst` using scratch[s_off ..] (Sethi-Ullman order).
// Requires max(wA, wB) <= remaining scratch and min(wA, wB) + 1 <= remaining scratch.
inline int emit_binary_metas(const ExactC3Table& tbl,
                             char op,
                             uint32_t ma, int64_t va,
                             uint32_t mb, int64_t vb,
                             const std::vector<int>& scratch,
                             int s_off,
                             int final_dst,
                             std::vector<Instruction>& out) {
    const int dst = (final_dst >= 0) ? final_dst : scratch[static_cast<std::size_t>(s_off)];
    if (va == vb && tbl.cost_of_meta(ma) > 0) {
        const int r = tbl.emit_meta(ma, scratch, s_off, -1, out);
        out.push_back(Instruction{op, r, r, dst});
        return dst;
    }
    const int wa = tbl.scratch_width_of_meta(ma);
    const int wb = tbl.scratch_width_of_meta(mb);
    int ra = -1;
    int rb = -1;
    if (wa == 0 && wb == 0) {
        ra = tbl.emit_meta(ma, scratch, s_off, -1, out);
        rb = tbl.emit_meta(mb, scratch, s_off, -1, out);
    } else if (wa == 0) {
        ra = tbl.emit_meta(ma, scratch, s_off, -1, out);
        rb = tbl.emit_meta(mb, scratch, s_off, -1, out);
    } else if (wb == 0) {
        ra = tbl.emit_meta(ma, scratch, s_off, -1, out);
        rb = tbl.emit_meta(mb, scratch, s_off, -1, out);
    } else if (wa >= wb) {
        ra = tbl.emit_meta(ma, scratch, s_off, -1, out);
        rb = tbl.emit_meta(mb, scratch, s_off + 1, -1, out);
    } else {
        rb = tbl.emit_meta(mb, scratch, s_off, -1, out);
        ra = tbl.emit_meta(ma, scratch, s_off + 1, -1, out);
    }
    out.push_back(Instruction{op, ra, rb, dst});
    return dst;
}

// Compute exact scratch registers required by a Recipe.
inline int recipe_scratch_needed(const ExactC3Table& tbl, const Recipe& r) noexcept {
    switch (r.kind) {
        case RecipeKind::Direct:
            return tbl.scratch_width_of_meta(r.m0);
        case RecipeKind::Binary: {
            if (r.v0 == r.v1 && tbl.cost_of_meta(r.m0) > 0) {
                return std::max(1, tbl.scratch_width_of_meta(r.m0));
            }
            const int wa = tbl.scratch_width_of_meta(r.m0);
            const int wb = tbl.scratch_width_of_meta(r.m1);
            if (wa == 0 && wb == 0) return 1;
            if (wa == 0) return wb;
            if (wb == 0) return wa;
            return std::max(std::max(wa, wb), std::min(wa, wb) + 1);
        }
        case RecipeKind::QR: {
            const int wu = tbl.scratch_width_of_meta(r.m0);
            const int wq = tbl.scratch_width_of_meta(r.m1);
            const int wr = tbl.scratch_width_of_meta(r.m2);
            // Prod uses max(wu, wq, min+1) if both >0, result in 1 reg; then r needs 1 + wr (or 2 if dedup).
            int p_need = 1;
            if (r.v0 == r.v1 && wu > 0) {
                p_need = std::max(1, wu);
            } else if (wu > 0 && wq > 0) {
                p_need = std::max(std::max(wu, wq), std::min(wu, wq) + 1);
            } else {
                p_need = std::max({1, wu, wq});
            }
            int r_need = 1 + wr;
            if (r.v2 == r.v0 && wu > 0) {
                r_need = std::max(wu, 1 + std::max(1, wq));
            } else if (r.v2 == r.v1 && wq > 0) {
                r_need = std::max(wq, 1 + std::max(1, wu));
            }
            return std::max(p_need, r_need);
        }
        case RecipeKind::Cascade: {
            const int wu = tbl.scratch_width_of_meta(r.m0);
            const int wq = tbl.scratch_width_of_meta(r.m1);
            int p_need = 1;
            if (r.v0 == r.v1 && wu > 0) {
                p_need = std::max(1, wu);
            } else if (wu > 0 && wq > 0) {
                p_need = std::max(std::max(wu, wq), std::min(wu, wq) + 1);
            } else {
                p_need = std::max({1, wu, wq});
            }
            const int ws = recipe_scratch_needed(tbl, *r.sub);
            const int order1 = std::max(p_need, 1 + ws);
            const int order2 = std::max(ws, 1 + p_need);
            return std::min(order1, order2);
        }
        case RecipeKind::WrapMul:
        case RecipeKind::WrapDiv:
        case RecipeKind::WrapAddSub: {
            const int ws = recipe_scratch_needed(tbl, *r.sub);
            const int wm = (r.extra_reg >= 0) ? 0 : tbl.scratch_width_of_meta(r.m0);
            // Emit sub into scratch[0] (peak ws), then emit m0 into scratch[1..] (peak 1 + wm)
            // OR if wm > ws and wm >= 2, emit m0 first then sub.
            const int order1 = std::max(ws, wm == 0 ? 1 : (1 + wm));
            const int order2 = (wm == 0) ? ws : std::max(wm, 1 + ws);
            return std::min(order1, order2);
        }
        case RecipeKind::Fallback: {
            const int ws = recipe_scratch_needed(tbl, *r.sub);
            const int wm0 = tbl.scratch_width_of_meta(r.m0);
            const int wm1 = tbl.scratch_width_of_meta(r.m1);
            return std::max({ws, 1 + wm0, 1 + wm1});
        }
        default:
            return 99;
    }
}

// Compile any Recipe into concrete register instructions using scratch[s_off ..].
// Returns the physical register holding the result (equals final_dst if final_dst >= 0 and cost > 0).
inline int compile_recipe(const ExactC3Table& tbl,
                          const Recipe& r,
                          const std::vector<int>& scratch,
                          int s_off,
                          int final_dst,
                          std::vector<Instruction>& out) {
    const int dst = (final_dst >= 0) ? final_dst : scratch[static_cast<std::size_t>(s_off)];
    switch (r.kind) {
        case RecipeKind::Direct:
            return tbl.emit_meta(r.m0, scratch, s_off, final_dst, out);

        case RecipeKind::Binary:
            return emit_binary_metas(tbl, r.op, r.m0, r.v0, r.m1, r.v1,
                                     scratch, s_off, final_dst, out);

        case RecipeKind::QR: {
            const char add_op = (r.op == '+') ? '+' : '-';
            // Special dedup: if r == u (and cost(u) > 0), keep u in s0 while computing q and prod.
            if (r.v2 == r.v0 && tbl.cost_of_meta(r.m0) > 0 &&
                static_cast<int>(scratch.size()) >= s_off + 1 + std::max(1, tbl.scratch_width_of_meta(r.m1))) {
                const int ru = tbl.emit_meta(r.m0, scratch, s_off, -1, out);
                int rq = ru;
                if (r.v1 != r.v0) {
                    rq = tbl.emit_meta(r.m1, scratch, s_off + 1, -1, out);
                }
                const int rp = scratch[static_cast<std::size_t>(s_off + 1)];
                out.push_back(Instruction{'*', ru, rq, rp});
                if (r.op == 'r') {
                    out.push_back(Instruction{'-', ru, rp, dst});
                } else {
                    out.push_back(Instruction{add_op, rp, ru, dst});
                }
                return dst;
            }
            // Special dedup: if r == q (and cost(q) > 0)
            if (r.v2 == r.v1 && tbl.cost_of_meta(r.m1) > 0 &&
                static_cast<int>(scratch.size()) >= s_off + 1 + std::max(1, tbl.scratch_width_of_meta(r.m0))) {
                const int rq = tbl.emit_meta(r.m1, scratch, s_off, -1, out);
                const int ru = tbl.emit_meta(r.m0, scratch, s_off + 1, -1, out);
                const int rp = scratch[static_cast<std::size_t>(s_off + 1)];
                out.push_back(Instruction{'*', ru, rq, rp});
                if (r.op == 'r') {
                    out.push_back(Instruction{'-', rq, rp, dst});
                } else {
                    out.push_back(Instruction{add_op, rp, rq, dst});
                }
                return dst;
            }
            // Standard: prod = u * q into scratch[s_off], then r into scratch[s_off+1..]
            const int rp = emit_binary_metas(tbl, '*', r.m0, r.v0, r.m1, r.v1,
                                             scratch, s_off, scratch[static_cast<std::size_t>(s_off)], out);
            const int rr = tbl.emit_meta(r.m2, scratch, s_off + 1, -1, out);
            if (r.op == 'r') {
                out.push_back(Instruction{'-', rr, rp, dst});
            } else {
                out.push_back(Instruction{add_op, rp, rr, dst});
            }
            return dst;
        }

        case RecipeKind::WrapMul:
        case RecipeKind::WrapDiv:
        case RecipeKind::WrapAddSub: {
            const int ws = recipe_scratch_needed(tbl, *r.sub);
            const int wm = (r.extra_reg >= 0) ? 0 : tbl.scratch_width_of_meta(r.m0);
            const bool sub_first = (wm == 0) || (std::max(ws, 1 + wm) <= std::max(wm, 1 + ws));
            int rs = -1;
            int rm = -1;
            if (sub_first) {
                rs = compile_recipe(tbl, *r.sub, scratch, s_off, -1, out);
                if (r.extra_reg >= 0) {
                    rm = r.extra_reg;
                } else if (wm == 0) {
                    rm = tbl.emit_meta(r.m0, scratch, s_off, -1, out);
                } else {
                    const int next_off = (rs == scratch[static_cast<std::size_t>(s_off)]) ? (s_off + 1) : s_off;
                    rm = tbl.emit_meta(r.m0, scratch, next_off, -1, out);
                }
            } else {
                rm = tbl.emit_meta(r.m0, scratch, s_off, -1, out);
                rs = compile_recipe(tbl, *r.sub, scratch, s_off + 1, -1, out);
            }
            if (r.kind == RecipeKind::WrapMul) {
                out.push_back(Instruction{'*', rs, rm, dst});
            } else if (r.kind == RecipeKind::WrapDiv) {
                out.push_back(Instruction{'/', rs, rm, dst});
            } else {
                // WrapAddSub: op == '+' => rm + rs, op == '-' => rm - rs, op == 'r' => rs - rm
                if (r.op == '+') out.push_back(Instruction{'+', rm, rs, dst});
                else if (r.op == '-') out.push_back(Instruction{'-', rm, rs, dst});
                else out.push_back(Instruction{'-', rs, rm, dst});
            }
            return dst;
        }

        case RecipeKind::Cascade: {
            const int wu = tbl.scratch_width_of_meta(r.m0);
            const int wq = tbl.scratch_width_of_meta(r.m1);
            int p_need = 1;
            if (r.v0 == r.v1 && wu > 0) {
                p_need = std::max(1, wu);
            } else if (wu > 0 && wq > 0) {
                p_need = std::max(std::max(wu, wq), std::min(wu, wq) + 1);
            } else {
                p_need = std::max({1, wu, wq});
            }
            const int ws = recipe_scratch_needed(tbl, *r.sub);
            int rp = -1;
            int rs = -1;
            if (std::max(p_need, 1 + ws) <= std::max(ws, 1 + p_need)) {
                rp = emit_binary_metas(tbl, '*', r.m0, r.v0, r.m1, r.v1,
                                       scratch, s_off, scratch[static_cast<std::size_t>(s_off)], out);
                rs = compile_recipe(tbl, *r.sub, scratch, s_off + 1, -1, out);
            } else {
                rs = compile_recipe(tbl, *r.sub, scratch, s_off, -1, out);
                const int next_off = (rs == scratch[static_cast<std::size_t>(s_off)]) ? (s_off + 1) : s_off;
                rp = emit_binary_metas(tbl, '*', r.m0, r.v0, r.m1, r.v1,
                                       scratch, next_off, scratch[static_cast<std::size_t>(next_off)], out);
            }
            if (r.op == '+') out.push_back(Instruction{'+', rp, rs, dst});
            else if (r.op == '-') out.push_back(Instruction{'-', rp, rs, dst});
            else out.push_back(Instruction{'-', rs, rp, dst});
            return dst;
        }

        case RecipeKind::Fallback: {
            const int rs = compile_recipe(tbl, *r.sub, scratch, s_off,
                                          scratch[static_cast<std::size_t>(s_off)], out);
            const int ru = tbl.emit_meta(r.m0, scratch, s_off + 1, -1, out);
            const int rp = scratch[static_cast<std::size_t>(s_off)];
            out.push_back(Instruction{'*', rs, ru, rp});
            if (r.m1 != kMetaInvalid) {
                const int rr = tbl.emit_meta(r.m1, scratch, s_off + 1, -1, out);
                out.push_back(Instruction{'+', rp, rr, dst});
            } else if (dst != rp) {
                // Re-target previous multiply directly to dst
                out.back().d = dst;
            }
            return dst;
        }

        default:
            return dst;
    }
}

inline void collect_recipe_usage(const ExactC3Table& tbl,
                                 const Recipe& r,
                                 std::vector<int>& pool_hits,
                                 std::vector<uint32_t>& c1_indices,
                                 std::vector<int64_t>& hub_vals) {
    auto add_meta = [&](uint32_t m, int64_t v) {
        if (m == kMetaInvalid) return;
        tbl.collect_usage(m, pool_hits, c1_indices);
        if (tbl.cost_of_meta(m) >= 1) hub_vals.push_back(v);
    };
    switch (r.kind) {
        case RecipeKind::Direct:
            add_meta(r.m0, r.v0);
            break;
        case RecipeKind::Binary:
            add_meta(r.m0, r.v0);
            if (r.v1 != r.v0) add_meta(r.m1, r.v1);
            break;
        case RecipeKind::QR:
            add_meta(r.m0, r.v0);
            if (r.v1 != r.v0) add_meta(r.m1, r.v1);
            if (r.v2 != r.v0 && r.v2 != r.v1) add_meta(r.m2, r.v2);
            break;
        case RecipeKind::WrapMul:
        case RecipeKind::WrapDiv:
        case RecipeKind::WrapAddSub:
            add_meta(r.m0, r.v0);
            if (r.sub) collect_recipe_usage(tbl, *r.sub, pool_hits, c1_indices, hub_vals);
            break;
        case RecipeKind::Cascade:
        case RecipeKind::Fallback:
            add_meta(r.m0, r.v0);
            if (r.m1 != kMetaInvalid && r.v1 != r.v0) add_meta(r.m1, r.v1);
            if (r.sub) collect_recipe_usage(tbl, *r.sub, pool_hits, c1_indices, hub_vals);
            break;
        default:
            break;
    }
}

class TargetSynthesizer {
public:
    const ExactC3Table& tbl;
    int max_scratch = 6;
    int64_t limit = 0;

    TargetSynthesizer(const ExactC3Table& table, int scratch_count)
        : tbl(table), max_scratch(scratch_count), limit(table.value_limit) {}

    // Exact cost of QR (with u/q/r dedup accounted for).
    int qr_cost(uint32_t mu, int64_t vu,
                uint32_t mq, int64_t vq,
                uint32_t mr, int64_t vr) const noexcept {
        const int cu = tbl.cost_of_meta(mu);
        const int cq = tbl.cost_of_meta(mq);
        const int cr = tbl.cost_of_meta(mr);
        int c = cu + cq + cr + 2;
        if (vu == vq && cu > 0) c -= cu;
        if (vr == vu && cu > 0) c -= cu;
        else if (vr == vq && cq > 0) c -= cq;
        return c;
    }

    // Core fast solver for any value T within budget `best.cost - 1`:
    //   - Direct C0..C3
    //   - Binary (a in C0..C1 or C0..C2, b in C0..C3)
    //   - 1-stage QR-MITM (u in C0..C1 or C0..C2, q & r in C0..C3)
    void search_core(int64_t T,
                     bool use_c2_binary,
                     bool use_c2_qr,
                     int c0_q_window,
                     int c1_q_window,
                     Recipe& best,
                     int budget_cap,
                     std::vector<CascCand>* casc_out = nullptr) const {
        if (T < 1 || T > limit) return;
        const int cap = std::min(best.cost, budget_cap);
        if (cap <= 0) return;

        // 1) Direct C0..C3
        {
            const LookupResult lr = tbl.find(T);
            if (lr.found && static_cast<int>(lr.cost) < best.cost &&
                static_cast<int>(lr.cost) < cap &&
                tbl.scratch_width_of_meta(lr.meta) <= max_scratch) {
                best.kind = RecipeKind::Direct;
                best.cost = lr.cost;
                best.value = T;
                best.m0 = lr.meta;
                best.v0 = T;
                if (best.cost <= 1) return;
            }
        }

        // 2) Direct Binary (T = a + b, a - b, b - a, a * b, a / b)
        const uint32_t bin_end = use_c2_binary ? tbl.c2_end : tbl.c1_end;
        auto try_bin = [&](char op, uint32_t ma, int64_t va, int ca,
                           int64_t vb) {
            if (vb < 1 || vb > limit) return;
            if (ca + 1 >= best.cost || ca + 1 >= cap) return;
            const LookupResult lb = tbl.find(vb);
            if (!lb.found) return;
            int cost = ca + static_cast<int>(lb.cost) + 1;
            if (va == vb && ca > 0) cost -= ca;
            if (cost >= best.cost || cost >= cap) return;
            Recipe cand;
            cand.kind = RecipeKind::Binary;
            cand.cost = cost;
            cand.value = T;
            cand.op = op;
            cand.m0 = ma;
            cand.m1 = lb.meta;
            cand.v0 = va;
            cand.v1 = vb;
            if (recipe_scratch_needed(tbl, cand) <= max_scratch) {
                best = std::move(cand);
            }
        };

        for (uint32_t i = 0; i < bin_end; ++i) {
            const SmallNode& n = tbl.small_nodes[i];
            const int ca = static_cast<int>(n.cost);
            if (ca + 1 >= best.cost || ca + 1 >= cap) continue;
            const uint32_t ma = kMetaTagSmall | i;
            const int64_t a = n.val;

            if (a < T) {
                try_bin('+', ma, a, ca, T - a);
            } else if (a > T) {
                try_bin('-', ma, a, ca, a - T);
            }
            int64_t sum = 0;
            if (safe_add(T, a, limit, sum)) {
                // T = sum - a  => m0 = sum, m1 = a
                const LookupResult ls = tbl.find(sum);
                if (ls.found) {
                    const int cost = ca + static_cast<int>(ls.cost) + 1;
                    if (cost < best.cost && cost < cap) {
                        Recipe cand;
                        cand.kind = RecipeKind::Binary;
                        cand.cost = cost;
                        cand.value = T;
                        cand.op = '-';
                        cand.m0 = ls.meta;
                        cand.m1 = ma;
                        cand.v0 = sum;
                        cand.v1 = a;
                        if (recipe_scratch_needed(tbl, cand) <= max_scratch) {
                            best = std::move(cand);
                        }
                    }
                }
            }
            if (a > 1 && (T % a) == 0) {
                try_bin('*', ma, a, ca, T / a);
            }
            int64_t prod = 0;
            if (a > 1 && safe_mul(T, a, limit, prod)) {
                const LookupResult lp = tbl.find(prod);
                if (lp.found) {
                    const int cost = ca + static_cast<int>(lp.cost) + 1;
                    if (cost < best.cost && cost < cap) {
                        Recipe cand;
                        cand.kind = RecipeKind::Binary;
                        cand.cost = cost;
                        cand.value = T;
                        cand.op = '/';
                        cand.m0 = lp.meta;
                        cand.m1 = ma;
                        cand.v0 = prod;
                        cand.v1 = a;
                        if (recipe_scratch_needed(tbl, cand) <= max_scratch) {
                            best = std::move(cand);
                        }
                    }
                }
            }
        }

        if (best.cost <= 2 || cap <= 2) return;

        // 3) 1-Stage QR-MITM: T = u * q +/- r
        const uint32_t qr_end = use_c2_qr ? tbl.c2_end : tbl.c1_end;
        auto try_qr_pair = [&](uint32_t mu, int64_t u, int cu, int64_t q) {
            if (q < 1) return;
            int64_t prod = 0;
            if (!safe_mul(u, q, limit, prod)) return;
            if (prod == T) return;  // already handled by Binary '*'
            const int64_t r = (prod < T) ? (T - prod) : (prod - T);
            const char qop = (prod < T) ? '+' : '-';

            // Check the larger (sparser) of q and r first (or q first when collecting cascade cands).
            LookupResult lq, lr;
            if (q >= r || casc_out != nullptr) {
                lq = tbl.find(q);
                if (!lq.found) return;
                if (casc_out != nullptr && casc_out->size() < 4096) {
                    int bc = cu + static_cast<int>(lq.cost) + 2;
                    if (u == q && cu > 0) bc -= cu;
                    if (bc + 2 < best.cost && bc + 2 < cap) {
                        casc_out->push_back(CascCand{mu, lq.meta, u, q, prod, r, bc, qop});
                    }
                }
                if (cu + static_cast<int>(lq.cost) + 2 >= best.cost) {
                    if (q != u && r != u && r != q) return;
                }
                lr = tbl.find(r);
                if (!lr.found) return;
            } else {
                lr = tbl.find(r);
                if (!lr.found) return;
                if (cu + static_cast<int>(lr.cost) + 2 >= best.cost) {
                    if (q != u && r != u && r != q) return;
                }
                lq = tbl.find(q);
                if (!lq.found) return;
            }

            const int cost = qr_cost(mu, u, lq.meta, q, lr.meta, r);
            if (cost >= best.cost || cost >= cap) return;
            Recipe cand;
            cand.kind = RecipeKind::QR;
            cand.cost = cost;
            cand.value = T;
            cand.op = qop;
            cand.m0 = mu;
            cand.m1 = lq.meta;
            cand.m2 = lr.meta;
            cand.v0 = u;
            cand.v1 = q;
            cand.v2 = r;
            if (recipe_scratch_needed(tbl, cand) <= max_scratch) {
                best = std::move(cand);
            }
        };

        for (uint32_t i = 0; i < qr_end; ++i) {
            const SmallNode& n = tbl.small_nodes[i];
            const int cu = static_cast<int>(n.cost);
            if (cu + 2 >= best.cost || cu + 2 >= cap) continue;
            const int64_t u = n.val;
            if (u < 2 || u > T) continue;
            const uint32_t mu = kMetaTagSmall | i;
            const int64_t q0 = T / u;
            if (cu == 0) {
                const int64_t q_lo = std::max<int64_t>(1, q0 - c0_q_window);
                const int64_t q_hi = q0 + c0_q_window;
                for (int64_t q = q_lo; q <= q_hi; ++q) {
                    try_qr_pair(mu, u, cu, q);
                }
            } else if (cu == 1) {
                const int64_t q_lo = std::max<int64_t>(1, q0 - c1_q_window);
                const int64_t q_hi = q0 + c1_q_window;
                for (int64_t q = q_lo; q <= q_hi; ++q) {
                    try_qr_pair(mu, u, cu, q);
                }
            } else {
                try_qr_pair(mu, u, cu, q0);
                try_qr_pair(mu, u, cu, q0 + 1);
            }
        }

        // 4) Reverse-Div/Mul 6-7 op probe: T = c3 * p +/- a  (p in P_0 where T/p <= c3_max_val, a in C0..C2)
        if (use_c2_qr && best.cost > 5 && cap > 5) {
            std::vector<int> p_list;
            p_list.reserve(static_cast<std::size_t>(tbl.pool_size));
            for (int pi = 0; pi < tbl.pool_size; ++pi) {
                const int64_t p = tbl.pool_vals[static_cast<std::size_t>(pi)];
                if (p >= 2 && p < T && p <= 2000000LL && (T / p) <= tbl.c3_max_val) {
                    p_list.push_back(pi);
                }
            }
            std::sort(p_list.begin(), p_list.end(), [&](int x, int y) {
                return tbl.pool_vals[static_cast<std::size_t>(x)] <
                       tbl.pool_vals[static_cast<std::size_t>(y)];
            });
            const int n_p = std::min<int>(static_cast<int>(p_list.size()), 16);
            const uint32_t a_end = tbl.c2_end;
            for (int pk = 0; pk < n_p; ++pk) {
                const int pi = p_list[static_cast<std::size_t>(pk)];
                const int64_t p = tbl.pool_vals[static_cast<std::size_t>(pi)];
                const uint64_t up = static_cast<uint64_t>(p);
                const uint32_t mp = kMetaTagSmall | static_cast<uint32_t>(pi);
                for (uint32_t ai = 0; ai < a_end; ++ai) {
                    const SmallNode& n = tbl.small_nodes[ai];
                    const int ca = static_cast<int>(n.cost);
                    if (ca + 2 >= best.cost || ca + 2 >= cap) continue;
                    const int64_t a = n.val;
                    const uint32_t ma = kMetaTagSmall | ai;
                    if (a < T) {
                        const uint64_t diff = static_cast<uint64_t>(T - a);
                        if ((diff % up) == 0ULL) {
                            const int64_t q = static_cast<int64_t>(diff / up);
                            if (q >= 1) {
                                const LookupResult lq = tbl.find(q);
                                if (lq.found) {
                                    const int cost = qr_cost(mp, p, lq.meta, q, ma, a);
                                    if (cost < best.cost && cost < cap) {
                                        Recipe cand;
                                        cand.kind = RecipeKind::QR;
                                        cand.cost = cost;
                                        cand.value = T;
                                        cand.op = '+';
                                        cand.m0 = mp;
                                        cand.m1 = lq.meta;
                                        cand.m2 = ma;
                                        cand.v0 = p;
                                        cand.v1 = q;
                                        cand.v2 = a;
                                        if (recipe_scratch_needed(tbl, cand) <= max_scratch) {
                                            best = std::move(cand);
                                        }
                                    }
                                }
                            }
                        }
                    } else if (a > T) {
                        const uint64_t diff = static_cast<uint64_t>(a - T);
                        if ((diff % up) == 0ULL) {
                            const int64_t q = static_cast<int64_t>(diff / up);
                            if (q >= 1) {
                                const LookupResult lq = tbl.find(q);
                                if (lq.found) {
                                    const int cost = qr_cost(mp, p, lq.meta, q, ma, a);
                                    if (cost < best.cost && cost < cap) {
                                        Recipe cand;
                                        cand.kind = RecipeKind::QR;
                                        cand.cost = cost;
                                        cand.value = T;
                                        cand.op = 'r';
                                        cand.m0 = mp;
                                        cand.m1 = lq.meta;
                                        cand.m2 = ma;
                                        cand.v0 = p;
                                        cand.v1 = q;
                                        cand.v2 = a;
                                        if (recipe_scratch_needed(tbl, cand) <= max_scratch) {
                                            best = std::move(cand);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    int64_t sum_ta = 0;
                    if (safe_add(T, a, limit, sum_ta)) {
                        const uint64_t usum = static_cast<uint64_t>(sum_ta);
                        if ((usum % up) == 0ULL) {
                            const int64_t q = static_cast<int64_t>(usum / up);
                            if (q >= 1) {
                                const LookupResult lq = tbl.find(q);
                                if (lq.found) {
                                    const int cost = qr_cost(mp, p, lq.meta, q, ma, a);
                                    if (cost < best.cost && cost < cap) {
                                        Recipe cand;
                                        cand.kind = RecipeKind::QR;
                                        cand.cost = cost;
                                        cand.value = T;
                                        cand.op = '-';
                                        cand.m0 = mp;
                                        cand.m1 = lq.meta;
                                        cand.m2 = ma;
                                        cand.v0 = p;
                                        cand.v1 = q;
                                        cand.v2 = a;
                                        if (recipe_scratch_needed(tbl, cand) <= max_scratch) {
                                            best = std::move(cand);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Try improving `best` using ONE newly added live external anchor (0 table rebuilds!).
    bool try_single_live_anchor(int64_t T,
                                const LiveAnchor& ea,
                                bool deep_mode,
                                Recipe& best,
                                int& win_kind) const {
        if (ea.val <= 0 || ea.val == T || ea.reg < 0) return false;
        const int64_t delta = (T > ea.val) ? (T - ea.val) : (ea.val - T);
        if (delta >= T / 2) return false;
        const char aop = (T > ea.val) ? '+' : '-';
        bool improved = false;

        const int sub_cap = best.cost - 1;
        if (sub_cap > 0) {
            Recipe sub;
            sub.value = delta;
            search_core(delta, deep_mode, deep_mode, deep_mode ? 48 : 20, deep_mode ? 4 : 2, sub, sub_cap);
            if (sub.valid() && sub.cost + 1 < best.cost) {
                Recipe wrap;
                wrap.kind = RecipeKind::WrapAddSub;
                wrap.cost = sub.cost + 1;
                wrap.value = T;
                wrap.op = aop;
                wrap.m0 = kMetaInvalid;
                wrap.extra_reg = ea.reg;
                wrap.v0 = ea.val;
                wrap.sub = std::make_shared<Recipe>(std::move(sub));
                if (recipe_scratch_needed(tbl, wrap) <= max_scratch) {
                    best = std::move(wrap);
                    win_kind = 6;
                    improved = true;
                }
            }
        }

        // Also Overshoot-QR on Delta (works on ind60 because Delta << T <= L!)
        if (best.cost > 3 && limit / delta >= 2) {
            const int64_t max_d = std::min<int64_t>(limit / delta, 64);
            int tried_d = 0;
            for (int pi = 0; pi < tbl.pool_size && tried_d < (deep_mode ? 10 : 5); ++pi) {
                const int64_t dm = tbl.pool_vals[static_cast<std::size_t>(pi)];
                if (dm < 2 || dm > max_d) continue;
                int64_t delta_lift = 0;
                if (!safe_mul(delta, dm, limit, delta_lift)) continue;
                ++tried_d;
                const int lift_cap = best.cost - 2;
                if (lift_cap <= 0) break;
                Recipe lsub;
                lsub.value = delta_lift;
                search_core(delta_lift, false, (tried_d <= 2 && deep_mode), deep_mode ? 24 : 12, deep_mode ? 3 : 2, lsub, lift_cap);
                if (lsub.valid() && lsub.cost + 2 < best.cost) {
                    Recipe dwrap;
                    dwrap.kind = RecipeKind::WrapDiv;
                    dwrap.cost = lsub.cost + 1;
                    dwrap.value = delta;
                    dwrap.m0 = kMetaTagSmall | static_cast<uint32_t>(pi);
                    dwrap.v0 = dm;
                    dwrap.sub = std::make_shared<Recipe>(std::move(lsub));

                    Recipe swrap;
                    swrap.kind = RecipeKind::WrapAddSub;
                    swrap.cost = dwrap.cost + 1;
                    swrap.value = T;
                    swrap.op = aop;
                    swrap.m0 = kMetaInvalid;
                    swrap.extra_reg = ea.reg;
                    swrap.v0 = ea.val;
                    swrap.sub = std::make_shared<Recipe>(std::move(dwrap));
                    if (recipe_scratch_needed(tbl, swrap) <= max_scratch) {
                        best = std::move(swrap);
                        win_kind = 7;
                        improved = true;
                    }
                }
            }
        }
        return improved;
    }

    // Full exact target synthesis (all patterns + optional live external anchors + guaranteed fallback).
    Recipe synthesize(int64_t T,
                      bool deep_mode,
                      SynthTelemetry* telem = nullptr,
                      const std::vector<LiveAnchor>* extra_anchors = nullptr) const {
        Recipe best;
        best.value = T;
        int win_kind = 0;

        auto record_if_better = [&](Recipe&& cand, int tag) {
            if (cand.valid() && cand.cost < best.cost &&
                recipe_scratch_needed(tbl, cand) <= max_scratch) {
                best = std::move(cand);
                win_kind = tag;
            }
        };

        // Stage 1: Core Direct + Binary + 1-Stage QR-MITM + Reverse-Div/Mul (collect cascade cands for free!)
        std::vector<CascCand> cands;
        cands.reserve(1024);
        search_core(T, true, true, deep_mode ? 64 : 24, deep_mode ? 6 : 3, best, 1000, &cands);
        if (best.valid()) {
            if (best.kind == RecipeKind::Direct) win_kind = 1;
            else if (best.kind == RecipeKind::Binary) win_kind = 2;
            else if (best.kind == RecipeKind::QR) win_kind = 3;
        }
        if (best.cost <= 3) {
            bump_telem(telem, win_kind);
            return best;
        }

        // Stage 2: Factor-Down (T = (T / m) * m for m in C0..C1 dividing T)
        {
            struct DivCand {
                uint32_t idx;
                int64_t m;
                int cm;
            };
            std::vector<DivCand> divs;
            for (uint32_t i = 0; i < tbl.c1_end; ++i) {
                const SmallNode& n = tbl.small_nodes[i];
                if (n.val >= 2 && n.val < T && (T % n.val) == 0) {
                    if (static_cast<int>(n.cost) + 1 < best.cost) {
                        divs.push_back(DivCand{i, n.val, static_cast<int>(n.cost)});
                    }
                }
            }
            std::sort(divs.begin(), divs.end(), [](const DivCand& a, const DivCand& b) {
                if (a.cm != b.cm) return a.cm < b.cm;
                return a.m > b.m;  // larger divisor shrinks T' more!
            });
            const int max_divs = deep_mode ? 20 : 10;
            for (int k = 0; k < static_cast<int>(divs.size()) && k < max_divs; ++k) {
                const auto& dc = divs[static_cast<std::size_t>(k)];
                const int sub_cap = best.cost - dc.cm - 1;
                if (sub_cap <= 0) continue;
                Recipe sub;
                sub.value = T / dc.m;
                const bool use_c2 = deep_mode && (k < 4) && (dc.cm == 0);
                search_core(sub.value, use_c2, use_c2, 12, 2, sub, sub_cap);
                if (sub.valid() && sub.cost + dc.cm + 1 < best.cost) {
                    Recipe wrap;
                    wrap.kind = RecipeKind::WrapMul;
                    wrap.cost = sub.cost + dc.cm + 1;
                    wrap.value = T;
                    wrap.m0 = kMetaTagSmall | dc.idx;
                    wrap.v0 = dc.m;
                    wrap.sub = std::make_shared<Recipe>(std::move(sub));
                    record_if_better(std::move(wrap), 4);
                }
            }
        }

        // Stage 3: Overshoot-QR-MITM (T = (T * d) / d for 2 <= d <= L / T)
        if (limit / T >= 2) {
            const int64_t max_d = limit / T;
            struct MultCand {
                uint32_t idx;
                int64_t d;
                int cd;
            };
            std::vector<MultCand> mults;
            for (uint32_t i = 0; i < tbl.c1_end; ++i) {
                const SmallNode& n = tbl.small_nodes[i];
                if (n.val >= 2 && n.val <= max_d && static_cast<int>(n.cost) + 1 < best.cost) {
                    mults.push_back(MultCand{i, n.val, static_cast<int>(n.cost)});
                }
            }
            std::sort(mults.begin(), mults.end(), [](const MultCand& a, const MultCand& b) {
                if (a.cd != b.cd) return a.cd < b.cd;
                return a.d < b.d;
            });
            const int max_mults = deep_mode ? 36 : 16;
            for (int k = 0; k < static_cast<int>(mults.size()) && k < max_mults; ++k) {
                const auto& mc = mults[static_cast<std::size_t>(k)];
                const int sub_cap = best.cost - mc.cd - 1;
                if (sub_cap <= 0) continue;
                int64_t T2 = 0;
                if (!safe_mul(T, mc.d, limit, T2)) continue;
                Recipe sub;
                sub.value = T2;
                const bool use_c2 = deep_mode && (k < 4) && (mc.cd == 0);
                search_core(T2, use_c2, use_c2, deep_mode ? 32 : 12, deep_mode ? 4 : 2, sub, sub_cap);
                if (sub.valid() && sub.cost + mc.cd + 1 < best.cost) {
                    Recipe wrap;
                    wrap.kind = RecipeKind::WrapDiv;
                    wrap.cost = sub.cost + mc.cd + 1;
                    wrap.value = T;
                    wrap.m0 = kMetaTagSmall | mc.idx;
                    wrap.v0 = mc.d;
                    wrap.sub = std::make_shared<Recipe>(std::move(sub));
                    record_if_better(std::move(wrap), 5);
                }
            }
        }

        // Stage 4: Near-Anchor / Cross-Target Shift (T = p_hi +/- Delta)
        {
            struct AnchorCand {
                uint32_t idx;
                int extra_reg;
                int64_t anchor;
                int64_t delta;
                int ca;
                char op;
            };
            std::vector<AnchorCand> anchors;
            if (extra_anchors != nullptr) {
                for (const auto& ea : *extra_anchors) {
                    if (ea.val <= 0 || ea.val == T || ea.reg < 0) continue;
                    const int64_t d = (T > ea.val) ? (T - ea.val) : (ea.val - T);
                    if (d < T / 2) {
                        anchors.push_back(AnchorCand{0u, ea.reg, ea.val, d, 0,
                                                     (T > ea.val) ? '+' : '-'});
                    }
                }
            }
            for (int i = 0; i < tbl.pool_size; ++i) {
                const int64_t a = tbl.pool_vals[static_cast<std::size_t>(i)];
                if (a == T) continue;
                const int64_t d = (T > a) ? (T - a) : (a - T);
                if (d < T / 2) {
                    anchors.push_back(AnchorCand{static_cast<uint32_t>(i), -1, a, d, 0,
                                                 (T > a) ? '+' : '-'});
                }
            }
            if (best.cost > 4) {
                for (uint32_t i = tbl.c1_begin; i < tbl.c1_end; ++i) {
                    const int64_t a = tbl.small_nodes[i].val;
                    if (a == T) continue;
                    const int64_t d = (T > a) ? (T - a) : (a - T);
                    if (d < T / 8) {
                        anchors.push_back(AnchorCand{i, -1, a, d, 1, (T > a) ? '+' : '-'});
                    }
                }
            }
            if (deep_mode && best.cost > 6) {
                // Keep top 2 closest C2 anchors (can shrink 60b -> 44b Delta for 6-op sub-solve!)
                AnchorCand c2_best[2];
                c2_best[0].delta = std::numeric_limits<int64_t>::max();
                c2_best[1].delta = std::numeric_limits<int64_t>::max();
                const int64_t max_c2_d = T / 256;
                for (uint32_t i = tbl.c2_begin; i < tbl.c2_end; ++i) {
                    const int64_t a = tbl.small_nodes[i].val;
                    if (a == T) continue;
                    const int64_t d = (T > a) ? (T - a) : (a - T);
                    if (d < max_c2_d && d < c2_best[1].delta) {
                        AnchorCand ac{i, -1, a, d, 2, (T > a) ? '+' : '-'};
                        if (d < c2_best[0].delta) {
                            c2_best[1] = c2_best[0];
                            c2_best[0] = ac;
                        } else {
                            c2_best[1] = ac;
                        }
                    }
                }
                for (int j = 0; j < 2; ++j) {
                    if (c2_best[j].delta < max_c2_d) anchors.push_back(c2_best[j]);
                }
            }
            std::sort(anchors.begin(), anchors.end(), [](const AnchorCand& x, const AnchorCand& y) {
                const int bx = bit_width_u64(x.delta) + x.ca * 4;
                const int by = bit_width_u64(y.delta) + y.ca * 4;
                if (bx != by) return bx < by;
                return x.delta < y.delta;
            });

            const int max_anchors = deep_mode ? 10 : 5;
            for (int k = 0; k < static_cast<int>(anchors.size()) && k < max_anchors; ++k) {
                const auto& ac = anchors[static_cast<std::size_t>(k)];
                const int sub_cap = best.cost - ac.ca - 1;
                if (sub_cap <= 0) continue;

                Recipe sub;
                sub.value = ac.delta;
                const bool use_c2 = deep_mode && (k < 3) && (ac.ca == 0);
                search_core(ac.delta, use_c2, use_c2, 10, 2, sub, sub_cap);
                if (sub.valid() && sub.cost + ac.ca + 1 < best.cost) {
                    Recipe wrap;
                    wrap.kind = RecipeKind::WrapAddSub;
                    wrap.cost = sub.cost + ac.ca + 1;
                    wrap.value = T;
                    wrap.op = ac.op;
                    wrap.m0 = (ac.extra_reg >= 0) ? kMetaInvalid : (kMetaTagSmall | ac.idx);
                    wrap.extra_reg = ac.extra_reg;
                    wrap.v0 = ac.anchor;
                    wrap.sub = std::make_shared<Recipe>(std::move(sub));
                    record_if_better(std::move(wrap), 6);
                }

                const int sub_cap2 = best.cost - ac.ca - 1;
                if (sub_cap2 > 2 && ac.ca == 0 && limit / ac.delta >= 2) {
                    const int64_t max_d = std::min<int64_t>(limit / ac.delta, 64);
                    int tried_d = 0;
                    for (int pi = 0; pi < tbl.pool_size && tried_d < (deep_mode ? 10 : 5); ++pi) {
                        const int64_t dm = tbl.pool_vals[static_cast<std::size_t>(pi)];
                        if (dm < 2 || dm > max_d) continue;
                        int64_t delta_lift = 0;
                        if (!safe_mul(ac.delta, dm, limit, delta_lift)) continue;
                        ++tried_d;
                        const int lift_cap = best.cost - ac.ca - 2;
                        if (lift_cap <= 0) break;
                        Recipe lsub;
                        lsub.value = delta_lift;
                        search_core(delta_lift, false, (tried_d <= 2 && deep_mode), 8, 2, lsub, lift_cap);
                        if (lsub.valid() && lsub.cost + 2 + ac.ca < best.cost) {
                            Recipe dwrap;
                            dwrap.kind = RecipeKind::WrapDiv;
                            dwrap.cost = lsub.cost + 1;
                            dwrap.value = ac.delta;
                            dwrap.m0 = kMetaTagSmall | static_cast<uint32_t>(pi);
                            dwrap.v0 = dm;
                            dwrap.sub = std::make_shared<Recipe>(std::move(lsub));

                            Recipe swrap;
                            swrap.kind = RecipeKind::WrapAddSub;
                            swrap.cost = dwrap.cost + ac.ca + 1;
                            swrap.value = T;
                            swrap.op = ac.op;
                            swrap.m0 = (ac.extra_reg >= 0) ? kMetaInvalid : (kMetaTagSmall | ac.idx);
                            swrap.extra_reg = ac.extra_reg;
                            swrap.v0 = ac.anchor;
                            swrap.sub = std::make_shared<Recipe>(std::move(dwrap));
                            record_if_better(std::move(swrap), 7);
                        }
                    }
                }
            }
        }

        // Stage 5: 2-Stage Cascaded QR-MITM (using ALL C0..C2 (u1, q1) hits collected in Stage 1!)
        if (best.cost > 6 && max_scratch >= 3 && !cands.empty()) {
            std::sort(cands.begin(), cands.end(), [](const CascCand& a, const CascCand& b) {
                const int sa = bit_width_u64(a.r) + a.base_cost * 6;
                const int sb = bit_width_u64(b.r) + b.base_cost * 6;
                if (sa != sb) return sa < sb;
                return a.r < b.r;
            });

            const int max_casc = deep_mode ? 28 : 12;
            int tried = 0;
            int64_t prev_r = -1;
            for (std::size_t k = 0; k < cands.size() && tried < max_casc; ++k) {
                const auto& rc = cands[k];
                if (rc.r == prev_r) continue;
                prev_r = rc.r;
                const int sub_cap = best.cost - rc.base_cost;
                if (sub_cap <= 0) continue;
                ++tried;
                Recipe rsub;
                rsub.value = rc.r;
                const bool use_c2 = deep_mode && (tried <= 5);
                search_core(rc.r, use_c2, use_c2, 8, 2, rsub, sub_cap);
                if (rsub.valid() && rc.base_cost + rsub.cost < best.cost) {
                    const LookupResult lp = tbl.find(rc.prod);
                    if (lp.found && static_cast<int>(lp.cost) + 1 + rsub.cost <= rc.base_cost + rsub.cost) {
                        Recipe wrap;
                        wrap.kind = RecipeKind::WrapAddSub;
                        wrap.cost = static_cast<int>(lp.cost) + 1 + rsub.cost;
                        wrap.value = T;
                        wrap.op = rc.op;
                        wrap.m0 = lp.meta;
                        wrap.v0 = rc.prod;
                        wrap.sub = std::make_shared<Recipe>(std::move(rsub));
                        record_if_better(std::move(wrap), 8);
                    } else {
                        Recipe casc;
                        casc.kind = RecipeKind::Cascade;
                        casc.cost = rc.base_cost + rsub.cost;
                        casc.value = T;
                        casc.op = rc.op;
                        casc.m0 = rc.mu;
                        casc.m1 = rc.mq;
                        casc.v0 = rc.u;
                        casc.v1 = rc.q;
                        casc.sub = std::make_shared<Recipe>(std::move(rsub));
                        record_if_better(std::move(casc), 8);
                    }
                }
            }
        }

        // Stage 6: Guaranteed exact base-reduction fallback if still unsolved
        if (!best.valid()) {
            best = build_fallback(T, 0);
            win_kind = 9;
        }

        bump_telem(telem, win_kind);
        return best;
    }

private:
    static void bump_telem(SynthTelemetry* telem, int win_kind) noexcept {
        if (!telem) return;
        switch (win_kind) {
            case 1: ++telem->direct_hits; break;
            case 2: ++telem->binary_hits; break;
            case 3: ++telem->qr_hits; break;
            case 4: ++telem->factor_down_hits; break;
            case 5: ++telem->overshoot_hits; break;
            case 6: ++telem->shift_hits; break;
            case 7: ++telem->shift_overshoot_hits; break;
            case 8: ++telem->cascaded_hits; break;
            case 9: ++telem->fallback_hits; break;
            default: break;
        }
    }

    // Guaranteed exact recursive base-reduction: T = q * u + r (using largest u in C0..C2 with r in table or smaller).
    Recipe build_fallback(int64_t T, int depth) const {
        Recipe best;
        best.value = T;
        search_core(T, false, false, 8, 2, best, 1000);
        if (best.valid() || depth >= 16) return best;

        // Pick largest pool/C1 value u <= T / 2 whose remainder T % u is in table (or smallest quotient).
        uint32_t best_mu = kMetaInvalid;
        int64_t best_u = 0;
        uint32_t best_mr = kMetaInvalid;
        int64_t best_r = 0;
        int best_score = 1000000;

        for (uint32_t i = 0; i < tbl.c1_end; ++i) {
            const SmallNode& n = tbl.small_nodes[i];
            const int64_t u = n.val;
            if (u < 2 || u > T / 2) continue;
            const int64_t q = T / u;
            const int64_t r = T % u;
            int sc = bit_width_u64(q) * 4 + static_cast<int>(n.cost) * 3;
            uint32_t mr = kMetaInvalid;
            if (r > 0) {
                const LookupResult lr = tbl.find(r);
                if (!lr.found) continue;
                mr = lr.meta;
                sc += static_cast<int>(lr.cost) * 3;
            }
            if (sc < best_score) {
                best_score = sc;
                best_mu = kMetaTagSmall | i;
                best_u = u;
                best_mr = mr;
                best_r = r;
            }
        }

        // If no exact r in table (very rare), fall back to binary base 2 (or smallest pool > 1)
        if (best_mu == kMetaInvalid) {
            // Find any value in table with 1 < u <= T/2 and split T = u*(T/u) + (T%u)
            for (int i = 0; i < tbl.pool_size; ++i) {
                const int64_t u = tbl.pool_vals[static_cast<std::size_t>(i)];
                if (u >= 2 && u <= T / 2) {
                    best_u = u;
                    best_mu = kMetaTagSmall | static_cast<uint32_t>(i);
                    break;
                }
            }
            if (best_mu == kMetaInvalid) {
                // Find '2' or any small C1 value
                for (uint32_t i = tbl.c1_begin; i < tbl.c1_end; ++i) {
                    const int64_t u = tbl.small_nodes[i].val;
                    if (u >= 2 && u <= T / 2) {
                        best_u = u;
                        best_mu = kMetaTagSmall | i;
                        break;
                    }
                }
            }
            if (best_mu == kMetaInvalid) return best;
            const int64_t r = T % best_u;
            if (r > 0) {
                const LookupResult lr = tbl.find(r);
                if (lr.found) {
                    best_mr = lr.meta;
                    best_r = r;
                } else {
                    // T = (T - 1) + 1 using 1 in table
                    const LookupResult l1 = tbl.find(1);
                    if (l1.found && T > 1) {
                        Recipe sub = build_fallback(T - 1, depth + 1);
                        if (sub.valid()) {
                            Recipe w;
                            w.kind = RecipeKind::WrapAddSub;
                            w.cost = sub.cost + static_cast<int>(l1.cost) + 1;
                            w.value = T;
                            w.op = '+';
                            w.m0 = l1.meta;
                            w.v0 = 1;
                            w.sub = std::make_shared<Recipe>(std::move(sub));
                            return w;
                        }
                    }
                    return best;
                }
            }
        }

        const int64_t q = T / best_u;
        Recipe sub = build_fallback(q, depth + 1);
        if (!sub.valid()) return best;

        Recipe fb;
        fb.kind = RecipeKind::Fallback;
        fb.value = T;
        fb.m0 = best_mu;
        fb.v0 = best_u;
        fb.m1 = best_mr;
        fb.v1 = best_r;
        fb.cost = sub.cost + static_cast<int>(tbl.cost_of_meta(best_mu)) + 1 +
                  (best_mr != kMetaInvalid ? (static_cast<int>(tbl.cost_of_meta(best_mr)) + 1) : 0);
        fb.sub = std::make_shared<Recipe>(std::move(sub));
        return fb;
    }
};

// Backward exact dead-op elimination: removes any instruction whose dst is neither
// read by a later kept instruction nor the first step covering an uncovered target.
inline std::vector<Instruction> prune_dead_ops(const santa2026::Puzzle& pz,
                                               const std::vector<Instruction>& prog) {
    const int n_ops = static_cast<int>(prog.size());
    if (n_ops == 0) return prog;

    std::vector<int64_t> utargets = pz.targets;
    std::sort(utargets.begin(), utargets.end());
    utargets.erase(std::unique(utargets.begin(), utargets.end()), utargets.end());
    std::vector<uint8_t> covered(utargets.size(), 0);

    auto mark = [&](int64_t v) -> bool {
        auto it = std::lower_bound(utargets.begin(), utargets.end(), v);
        if (it != utargets.end() && *it == v) {
            const auto idx = static_cast<std::size_t>(it - utargets.begin());
            if (!covered[idx]) {
                covered[idx] = 1;
                return true;
            }
        }
        return false;
    };

    std::array<int64_t, santa2026::kMaxRegisters> regs{};
    for (std::size_t i = 0; i < pz.starting_values.size(); ++i) {
        regs[i] = pz.starting_values[i];
        mark(regs[i]);
    }

    std::vector<uint8_t> is_target_step(static_cast<std::size_t>(n_ops), 0);
    for (int t = 0; t < n_ops; ++t) {
        const auto& ins = prog[static_cast<std::size_t>(t)];
        const int64_t a = regs[static_cast<std::size_t>(ins.i)];
        const int64_t b = regs[static_cast<std::size_t>(ins.j)];
        int64_t v = 0;
        if (ins.op == '+') v = a + b;
        else if (ins.op == '-') v = a - b;
        else if (ins.op == '*') v = a * b;
        else v = a / b;
        regs[static_cast<std::size_t>(ins.d)] = v;
        if (mark(v)) is_target_step[static_cast<std::size_t>(t)] = 1;
    }

    uint64_t live = 0;
    std::vector<uint8_t> keep(static_cast<std::size_t>(n_ops), 0);
    for (int t = n_ops - 1; t >= 0; --t) {
        const auto& ins = prog[static_cast<std::size_t>(t)];
        const uint64_t bd = uint64_t{1} << ins.d;
        if (((live & bd) != 0) || is_target_step[static_cast<std::size_t>(t)]) {
            keep[static_cast<std::size_t>(t)] = 1;
            live = (live & ~bd) | (uint64_t{1} << ins.i) | (uint64_t{1} << ins.j);
        }
    }

    std::vector<Instruction> pruned;
    pruned.reserve(prog.size());
    for (int t = 0; t < n_ops; ++t) {
        if (keep[static_cast<std::size_t>(t)]) {
            pruned.push_back(prog[static_cast<std::size_t>(t)]);
        }
    }
    return pruned;
}

}  // namespace dense_pool
