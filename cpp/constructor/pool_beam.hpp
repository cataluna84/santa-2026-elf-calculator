#pragma once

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

struct P1Entry {
    uint64_t val;
    uint8_t op;
    uint8_t ri;
    uint8_t rj;
};

struct MachineState {
    const Puzzle* puzzle = nullptr;
    int num_regs = 48;
    uint64_t limit = 0;

    std::array<uint64_t, MAX_REGS> regs{};
    uint64_t defined_mask = 0;
    std::array<int, MAX_REGS> pin{};
    std::array<uint64_t, MAX_REGS> touch{};
    uint64_t clock = 1;

    Program prog;

    FlatHashMap<uint8_t> val_to_reg;
    BloomFilter live_bloom;
    uint64_t max_live_val = 0;
    std::vector<std::pair<uint64_t, uint8_t>> live_list;
    bool live_dirty = true;

    std::vector<P1Entry> p1_entries;
    FlatHashMap<uint32_t> p1_map;
    BloomFilter p1_bloom;
    uint64_t max_p1_val = 0;
    bool p1_dirty = true;

    void init(const Puzzle& p) {
        puzzle = &p;
        num_regs = p.registers;
        limit = p.value_limit;
        regs.fill(0);
        defined_mask = 0;
        pin.fill(0);
        touch.fill(0);
        clock = 1;
        prog.clear();
        prog.reserve(256);
        val_to_reg.reserve(128);
        live_bloom.init(14); // 2 KB L1-resident
        p1_map.reserve(8192);
        p1_bloom.init(18);   // 32 KB L1/L2-resident

        for (size_t k = 0; k < p.starting_values.size(); ++k) {
            regs[k] = p.starting_values[k];
            defined_mask |= (1ULL << k);
            pin[k] = 5;
            touch[k] = clock++;
        }
        live_dirty = true;
        p1_dirty = true;
        rebuild_live();
    }

    void rebuild_live() {
        if (!live_dirty) return;
        val_to_reg.clear();
        live_bloom.clear();
        live_list.clear();
        max_live_val = 0;
        for (int r = 0; r < num_regs; ++r) {
            if ((defined_mask >> r) & 1ULL) {
                uint64_t v = regs[r];
                if (val_to_reg.insert_if_absent(v, static_cast<uint8_t>(r))) {
                    live_list.emplace_back(v, static_cast<uint8_t>(r));
                    live_bloom.add(v);
                    if (v > max_live_val) max_live_val = v;
                }
            }
        }
        live_dirty = false;
    }

    inline int find_reg(uint64_t v) {
        if (live_dirty) rebuild_live();
        if (v == 0 || v > max_live_val || !live_bloom.may_contain(v)) return -1;
        if (const uint8_t* pr = val_to_reg.find(v)) return static_cast<int>(*pr);
        return -1;
    }

    inline const uint32_t* find_p1_fast(uint64_t v) const noexcept {
        if (v == 0 || v > max_p1_val || !p1_bloom.may_contain(v)) return nullptr;
        return p1_map.find(v);
    }

    void touch_reg(uint8_t r) {
        touch[r] = clock++;
    }

    int alloc_reg(uint64_t protect_mask) {
        for (int r = 0; r < num_regs; ++r) {
            if (((defined_mask >> r) & 1ULL) == 0 && ((protect_mask >> r) & 1ULL) == 0) {
                return r;
            }
        }
        for (int r = 0; r < num_regs; ++r) {
            if ((protect_mask >> r) & 1ULL) continue;
            uint64_t v = regs[r];
            for (int r2 = 0; r2 < num_regs; ++r2) {
                if (r2 != r && ((defined_mask >> r2) & 1ULL) && regs[r2] == v) {
                    return r;
                }
            }
        }
        int best_r = -1;
        int best_pin = std::numeric_limits<int>::max();
        uint64_t best_touch = std::numeric_limits<uint64_t>::max();
        for (int r = 0; r < num_regs; ++r) {
            if ((protect_mask >> r) & 1ULL) continue;
            if (pin[r] < best_pin || (pin[r] == best_pin && touch[r] < best_touch)) {
                best_pin = pin[r];
                best_touch = touch[r];
                best_r = r;
            }
        }
        return best_r;
    }

    int emit(uint8_t op, uint8_t ri, uint8_t rj, uint8_t rd, int new_pin = 1) {
        if (((defined_mask >> ri) & 1ULL) == 0 || ((defined_mask >> rj) & 1ULL) == 0) return -1;
        uint64_t out = 0;
        if (!apply_op(op, regs[ri], regs[rj], limit, out)) return -1;
        prog.push_back(Instr{op, ri, rj, rd});
        touch[ri] = clock++;
        touch[rj] = clock++;
        regs[rd] = out;
        defined_mask |= (1ULL << rd);
        pin[rd] = new_pin;
        touch[rd] = clock++;
        live_dirty = true;
        p1_dirty = true;
        return rd;
    }

    int emit_value(uint8_t op, uint8_t ri, uint8_t rj, uint64_t protect_mask, int new_pin = 1, bool reuse_existing = true) {
        if (((defined_mask >> ri) & 1ULL) == 0 || ((defined_mask >> rj) & 1ULL) == 0) return -1;
        uint64_t out = 0;
        if (!apply_op(op, regs[ri], regs[rj], limit, out)) return -1;
        if (reuse_existing) {
            int ex = find_reg(out);
            if (ex >= 0) {
                if (new_pin > pin[ex]) pin[ex] = new_pin;
                touch_reg(static_cast<uint8_t>(ex));
                return ex;
            }
        }
        int rd = alloc_reg(protect_mask);
        if (rd < 0) return -1;
        return emit(op, ri, rj, static_cast<uint8_t>(rd), new_pin);
    }

    void rebuild_p1() {
        rebuild_live();
        if (!p1_dirty) return;
        p1_entries.clear();
        p1_map.clear();
        p1_bloom.clear();
        max_p1_val = 0;
        const size_t n = live_list.size();
        p1_entries.reserve(n * n * 2 + 32);

        auto add_p1 = [&](uint64_t val, uint8_t op, uint8_t ri, uint8_t rj) {
            if (val <= max_live_val && live_bloom.may_contain(val) && val_to_reg.contains(val)) return;
            uint32_t idx = static_cast<uint32_t>(p1_entries.size());
            if (p1_map.insert_if_absent(val, idx)) {
                p1_entries.push_back(P1Entry{val, op, ri, rj});
                p1_bloom.add(val);
                if (val > max_p1_val) max_p1_val = val;
            }
        };

        for (size_t a = 0; a < n; ++a) {
            uint64_t va = live_list[a].first;
            uint8_t ra = live_list[a].second;
            for (size_t b = a; b < n; ++b) {
                uint64_t vb = live_list[b].first;
                uint8_t rb = live_list[b].second;
                uint64_t out = 0;
                if (apply_op(OP_ADD, va, vb, limit, out)) add_p1(out, OP_ADD, ra, rb);
                if (apply_op(OP_MUL, va, vb, limit, out)) add_p1(out, OP_MUL, ra, rb);
                if (va > vb) add_p1(va - vb, OP_SUB, ra, rb);
                else if (vb > va) add_p1(vb - va, OP_SUB, rb, ra);
                if (vb > 0 && (va % vb) == 0) add_p1(va / vb, OP_DIV, ra, rb);
                if (va > 0 && (vb % va) == 0) add_p1(vb / va, OP_DIV, rb, ra);
            }
        }
        p1_dirty = false;
    }
};

struct PlanStep {
    uint8_t op = 0;
    int16_t a = 0;
    int16_t b = 0;
    uint64_t expected_val = 0;
};

struct Plan {
    std::vector<PlanStep> steps;
    int existing_reg = -1;
    bool valid = false;

    int cost() const noexcept {
        if (!valid) return 1000000;
        if (existing_reg >= 0) return 0;
        return static_cast<int>(steps.size());
    }
};

inline int execute_plan(MachineState& st, const Plan& plan, int final_pin = 2, int inter_pin = 1) {
    if (!plan.valid) return -1;
    if (plan.existing_reg >= 0) {
        if (final_pin > st.pin[plan.existing_reg]) st.pin[plan.existing_reg] = final_pin;
        st.touch_reg(static_cast<uint8_t>(plan.existing_reg));
        return plan.existing_reg;
    }
    const int L = static_cast<int>(plan.steps.size());
    if (L == 0) return -1;

    std::array<int, MAX_REGS> reg_last_use{};
    reg_last_use.fill(-1);
    std::vector<int> local_last_use(L, -1);

    for (int s = 0; s < L; ++s) {
        int16_t a = plan.steps[s].a;
        int16_t b = plan.steps[s].b;
        if (a >= 0) reg_last_use[a] = s;
        else local_last_use[-1 - a] = s;
        if (b >= 0) reg_last_use[b] = s;
        else local_last_use[-1 - b] = s;
    }

    std::vector<int> local_reg(L, -1);

    for (int s = 0; s < L; ++s) {
        const PlanStep& ps = plan.steps[s];
        int ra = (ps.a >= 0) ? static_cast<int>(ps.a) : local_reg[-1 - ps.a];
        int rb = (ps.b >= 0) ? static_cast<int>(ps.b) : local_reg[-1 - ps.b];
        if (ra < 0 || rb < 0) return -1;

        int ex = st.find_reg(ps.expected_val);
        if (ex >= 0) {
            local_reg[s] = ex;
            st.touch_reg(static_cast<uint8_t>(ex));
            if (s == L - 1 && final_pin > st.pin[ex]) st.pin[ex] = final_pin;
            continue;
        }

        uint64_t prot = 0;
        for (int r = 0; r < st.num_regs; ++r) {
            if (reg_last_use[r] > s) prot |= (1ULL << r);
        }
        for (int k = 0; k < s; ++k) {
            if (local_last_use[k] > s && local_reg[k] >= 0) {
                prot |= (1ULL << local_reg[k]);
            }
        }

        int rd = -1;
        for (int r = 0; r < st.num_regs; ++r) {
            if (((st.defined_mask >> r) & 1ULL) == 0 && ((prot >> r) & 1ULL) == 0) {
                rd = r;
                break;
            }
        }
        if (rd < 0) rd = st.alloc_reg(prot);
        if (rd < 0) {
            if (ps.a < 0 && local_last_use[-1 - ps.a] == s) rd = ra;
            else if (ps.b < 0 && local_last_use[-1 - ps.b] == s) rd = rb;
            else if (ps.a >= 0 && reg_last_use[ps.a] == s) rd = ra;
            else if (ps.b >= 0 && reg_last_use[ps.b] == s) rd = rb;
        }
        if (rd < 0) return -1;

        int pin_val = (s == L - 1) ? final_pin : inter_pin;
        int res_reg = st.emit(ps.op, static_cast<uint8_t>(ra), static_cast<uint8_t>(rb),
                              static_cast<uint8_t>(rd), pin_val);
        if (res_reg < 0) return -1;
        local_reg[s] = res_reg;
    }

    return local_reg[L - 1];
}

// =========================================================================
// Exact Cost 0 / 1 / 2 / 3 Target Closers (Bloom-accelerated!)
// =========================================================================

inline Plan close_target_upto2(MachineState& st, uint64_t target) {
    Plan pl;
    int r0 = st.find_reg(target);
    if (r0 >= 0) {
        pl.existing_reg = r0;
        pl.valid = true;
        return pl;
    }
    st.rebuild_p1();
    if (const uint32_t* idx = st.find_p1_fast(target)) {
        const P1Entry& e = st.p1_entries[*idx];
        pl.steps.push_back(PlanStep{e.op, e.ri, e.rj, e.val});
        pl.valid = true;
        return pl;
    }
    const uint64_t lim = st.limit;
    for (const auto& [vc, rc] : st.live_list) {
        auto check = [&](uint64_t uval, uint8_t op2, bool u_is_lhs) -> bool {
            if (uval == 0 || uval > lim) return false;
            if (const uint32_t* uidx = st.find_p1_fast(uval)) {
                const P1Entry& e = st.p1_entries[*uidx];
                pl.steps.push_back(PlanStep{e.op, e.ri, e.rj, e.val});
                if (u_is_lhs) pl.steps.push_back(PlanStep{op2, -1, static_cast<int16_t>(rc), target});
                else pl.steps.push_back(PlanStep{op2, static_cast<int16_t>(rc), -1, target});
                pl.valid = true;
                return true;
            }
            return false;
        };
        if (target > vc && check(target - vc, OP_ADD, true)) return pl;
        if (static_cast<__uint128_t>(target) + vc <= lim && check(target + vc, OP_SUB, true)) return pl;
        if (vc > target && check(vc - target, OP_SUB, false)) return pl;
        if (vc > 1 && (target % vc) == 0 && check(target / vc, OP_MUL, true)) return pl;
        if (vc > 1 && static_cast<__uint128_t>(target) * vc <= lim && check(target * vc, OP_DIV, true)) return pl;
        if (target > 0 && (vc % target) == 0 && check(vc / target, OP_DIV, false)) return pl;
    }
    return pl;
}

inline Plan close_target_upto3(MachineState& st, uint64_t target, bool allow_r3a = true, bool allow_r3b = true) {
    Plan pl = close_target_upto2(st, target);
    if (pl.valid) return pl;

    const uint64_t lim = st.limit;
    const uint64_t mp1 = st.max_p1_val;

    // Type 3A: target = u op3 v  (u, v in P1)
    if (allow_r3a && mp1 > 0) {
        bool can_add = (static_cast<__uint128_t>(mp1) * 2 >= target);
        bool can_sub = (mp1 > target);
        bool can_mul = (static_cast<__uint128_t>(mp1) * mp1 >= target);
        if (can_add || can_sub || can_mul) {
            for (const P1Entry& eu : st.p1_entries) {
                uint64_t vu = eu.val;
                auto check_v = [&](uint64_t vval, uint8_t op3, bool u_is_lhs) -> bool {
                    if (const uint32_t* vidx = st.find_p1_fast(vval)) {
                        const P1Entry& ev = st.p1_entries[*vidx];
                        pl.steps.push_back(PlanStep{eu.op, eu.ri, eu.rj, eu.val});
                        if (ev.val == eu.val) {
                            pl.steps.push_back(PlanStep{op3, -1, -1, target});
                        } else {
                            pl.steps.push_back(PlanStep{ev.op, ev.ri, ev.rj, ev.val});
                            if (u_is_lhs) pl.steps.push_back(PlanStep{op3, -1, -2, target});
                            else pl.steps.push_back(PlanStep{op3, -2, -1, target});
                        }
                        pl.valid = true;
                        return true;
                    }
                    return false;
                };
                if (can_add && target > vu && vu <= target - vu && (target - vu) <= mp1 &&
                    check_v(target - vu, OP_ADD, true)) return pl;
                if (can_sub && static_cast<__uint128_t>(target) + vu <= mp1 &&
                    check_v(target + vu, OP_SUB, false)) return pl;
                if (can_mul && vu > 1 && vu <= target / vu && (target % vu) == 0 && (target / vu) <= mp1 &&
                    check_v(target / vu, OP_MUL, true)) return pl;
                if (can_sub && vu > 1 && static_cast<__uint128_t>(target) * vu <= mp1 &&
                    check_v(target * vu, OP_DIV, false)) return pl;
            }
        }
    }

    // Type 3B: target = (u op2 c) op3 d  (u in P1, c, d in R)
    if (allow_r3b) {
        for (const auto& [vd, rd] : st.live_list) {
            auto check_w = [&](uint64_t w, uint8_t op3, bool w_is_lhs) -> bool {
                if (w == 0 || w > lim) return false;
                Plan sub = close_target_upto2(st, w);
                if (sub.valid && sub.cost() == 2) {
                    pl = std::move(sub);
                    int16_t last_local = static_cast<int16_t>(-static_cast<int>(pl.steps.size()));
                    if (w_is_lhs) pl.steps.push_back(PlanStep{op3, last_local, static_cast<int16_t>(rd), target});
                    else pl.steps.push_back(PlanStep{op3, static_cast<int16_t>(rd), last_local, target});
                    pl.valid = true;
                    return true;
                }
                return false;
            };
            if (target > vd && check_w(target - vd, OP_ADD, true)) return pl;
            if (static_cast<__uint128_t>(target) + vd <= lim && check_w(target + vd, OP_SUB, true)) return pl;
            if (vd > target && check_w(vd - target, OP_SUB, false)) return pl;
            if (vd > 1 && (target % vd) == 0 && check_w(target / vd, OP_MUL, true)) return pl;
            if (vd > 1 && static_cast<__uint128_t>(target) * vd <= lim && check_w(target * vd, OP_DIV, true)) return pl;
            if (target > 0 && (vd % target) == 0 && check_w(vd / target, OP_DIV, false)) return pl;
        }
    }

    return pl;
}

// =========================================================================
// Fast Ceiling-Aware Backward Beam Search
// =========================================================================

struct BeamConfig {
    int beam_width = 40;
    int max_depth = 8;
    double bits_per_op = 6.2;
    bool use_p1_divisors = true;
    bool use_p1_p1_qr = true;
    bool use_squares = true;
    bool use_r3_close = true;
    int max_expansions = 160;
    int max_p1_div_scan = 450; // curated subset of P1 divisors (5x faster!)
};

struct RevStep {
    uint8_t op;
    int16_t a;
    int16_t b;
    uint64_t val;
};

struct BeamNode {
    uint64_t val = 0;
    int g = 0;
    int parent = -1;
    uint8_t edge_len = 0;
    std::array<RevStep, 4> edge{};
};

inline Plan reconstruct_beam_plan(const std::vector<BeamNode>& arena, int node_idx, const Plan& base_plan) {
    Plan full;
    if (!base_plan.valid) return full;

    std::vector<int> chain;
    for (int cur = node_idx; cur >= 0; cur = arena[cur].parent) {
        if (arena[cur].edge_len > 0) chain.push_back(cur);
    }

    int16_t cur_ref = 0;
    if (base_plan.existing_reg >= 0) {
        cur_ref = static_cast<int16_t>(base_plan.existing_reg);
    } else {
        full.steps = base_plan.steps;
        cur_ref = static_cast<int16_t>(-static_cast<int>(full.steps.size()));
    }

    for (int idx : chain) {
        const BeamNode& nd = arena[idx];
        int base_offset = static_cast<int>(full.steps.size());
        auto map_ref = [&](int16_t r) -> int16_t {
            if (r == -1000) return cur_ref;
            if (r >= 0) return r;
            int k = -1 - r;
            return static_cast<int16_t>(-(base_offset + k + 1));
        };
        for (uint8_t k = 0; k < nd.edge_len; ++k) {
            const RevStep& rs = nd.edge[k];
            full.steps.push_back(PlanStep{rs.op, map_ref(rs.a), map_ref(rs.b), rs.val});
        }
        cur_ref = static_cast<int16_t>(-static_cast<int>(full.steps.size()));
    }

    if (full.steps.empty()) {
        full.existing_reg = base_plan.existing_reg;
    }
    full.valid = true;
    return full;
}

inline Plan build_target_beam(MachineState& st, uint64_t target, const BeamConfig& cfg) {
    Plan quick = close_target_upto3(st, target, cfg.use_r3_close, cfg.use_r3_close);
    if (quick.valid) return quick;

    st.rebuild_p1();
    const uint64_t lim = st.limit;

    // Build curated P1 divisor list: prioritize medium values (where mod hits R or P1 most often!)
    // + a few large P1 values near `target`.
    std::vector<uint32_t> p1_divs;
    {
        std::vector<std::pair<uint64_t, uint32_t>> all_p1;
        all_p1.reserve(st.p1_entries.size());
        for (uint32_t i = 0; i < static_cast<uint32_t>(st.p1_entries.size()); ++i) {
            uint64_t v = st.p1_entries[i].val;
            if (v >= 2 && v <= target * 2) all_p1.emplace_back(v, i);
        }
        std::sort(all_p1.begin(), all_p1.end());
        if (static_cast<int>(all_p1.size()) <= cfg.max_p1_div_scan) {
            p1_divs.reserve(all_p1.size());
            for (auto& kv : all_p1) p1_divs.push_back(kv.second);
        } else {
            p1_divs.reserve(cfg.max_p1_div_scan + 16);
            // Keep top useful small/medium P1 divisors (best hit rate for q*b +/- r) + evenly strided rest
            int small_keep = cfg.max_p1_div_scan / 2;
            for (int i = 0; i < small_keep && i < static_cast<int>(all_p1.size()); ++i) {
                p1_divs.push_back(all_p1[i].second);
            }
            int rest_n = static_cast<int>(all_p1.size()) - small_keep;
            int rest_keep = cfg.max_p1_div_scan - small_keep;
            for (int k = 0; k < rest_keep; ++k) {
                int pos = small_keep + static_cast<int>(static_cast<int64_t>(k) * rest_n / rest_keep);
                p1_divs.push_back(all_p1[pos].second);
            }
        }
    }

    std::vector<BeamNode> arena;
    arena.reserve(cfg.beam_width * cfg.max_depth + 64);
    BeamNode root;
    root.val = target;
    root.g = 0;
    root.parent = -1;
    root.edge_len = 0;
    arena.push_back(root);

    std::vector<int> cur_layer = {0};
    FlatHashMap<int> best_g(cfg.beam_width * cfg.max_depth * 4 + 128);
    best_g.insert_or_assign(target, 0);

    Plan best_plan;
    int best_total = 1000000;

    auto try_close_node = [&](int node_idx, bool allow_r3) {
        const BeamNode& nd = arena[node_idx];
        if (nd.g >= best_total) return;
        Plan cl = allow_r3 ? close_target_upto3(st, nd.val, true, true)
                           : close_target_upto2(st, nd.val);
        if (cl.valid && nd.g + cl.cost() < best_total) {
            Plan cand = reconstruct_beam_plan(arena, node_idx, cl);
            if (cand.valid && cand.cost() < best_total) {
                best_total = cand.cost();
                best_plan = std::move(cand);
            }
        }
    };

    struct NextCand {
        double score;
        BeamNode node;
    };
    std::vector<NextCand> next_cands;
    next_cands.reserve(cfg.beam_width * 24);

    int total_expansions = 0;

    for (int depth = 0; depth < cfg.max_depth && !cur_layer.empty(); ++depth) {
        next_cands.clear();

        for (int idx : cur_layer) {
            if (total_expansions >= cfg.max_expansions) break;
            const BeamNode nd = arena[idx];
            if (nd.g + 1 >= best_total) continue;
            ++total_expansions;

            const uint64_t x = nd.val;
            const int g = nd.g;

            auto push_cand = [&](uint64_t y, int dg, uint8_t elen, const std::array<RevStep, 4>& edge) {
                if (y == 0 || y > lim) return;
                int ng = g + dg;
                if (ng >= best_total) return;
                if (const int* old_g = best_g.find(y); old_g && *old_g <= ng) return;

                int r0 = st.find_reg(y);
                if (r0 >= 0) {
                    BeamNode tmp;
                    tmp.val = y; tmp.g = ng; tmp.parent = idx; tmp.edge_len = elen; tmp.edge = edge;
                    int tid = static_cast<int>(arena.size());
                    arena.push_back(tmp);
                    Plan bp; bp.existing_reg = r0; bp.valid = true;
                    Plan cand = reconstruct_beam_plan(arena, tid, bp);
                    if (cand.valid && cand.cost() < best_total) {
                        best_total = cand.cost();
                        best_plan = std::move(cand);
                    }
                    return;
                }
                if (ng + 1 < best_total) {
                    if (const uint32_t* p1i = st.find_p1_fast(y)) {
                        const P1Entry& e = st.p1_entries[*p1i];
                        BeamNode tmp;
                        tmp.val = y; tmp.g = ng; tmp.parent = idx; tmp.edge_len = elen; tmp.edge = edge;
                        int tid = static_cast<int>(arena.size());
                        arena.push_back(tmp);
                        Plan bp; bp.steps.push_back(PlanStep{e.op, e.ri, e.rj, e.val}); bp.valid = true;
                        Plan cand = reconstruct_beam_plan(arena, tid, bp);
                        if (cand.valid && cand.cost() < best_total) {
                            best_total = cand.cost();
                            best_plan = std::move(cand);
                        }
                        return;
                    }
                }

                double est_rem = (y <= 1) ? 0.0 : (std::log2(static_cast<double>(y)) / cfg.bits_per_op);
                double sc = static_cast<double>(ng) + est_rem;
                BeamNode bn;
                bn.val = y; bn.g = ng; bn.parent = idx; bn.edge_len = elen; bn.edge = edge;
                next_cands.push_back(NextCand{sc, bn});
            };

            // 1. Live registers b in R
            bool x_near_limit = (static_cast<double>(x) > 0.78 * static_cast<double>(lim));
            for (const auto& [vb, rb_u8] : st.live_list) {
                int16_t rb = static_cast<int16_t>(rb_u8);

                if (vb >= 2 && (x % vb) == 0) {
                    std::array<RevStep, 4> e{};
                    e[0] = RevStep{OP_MUL, -1000, rb, x};
                    push_cand(x / vb, 1, 1, e);
                }

                if (vb >= 2 && (x_near_limit || vb <= 16) &&
                    static_cast<__uint128_t>(x) * vb <= lim) {
                    std::array<RevStep, 4> e{};
                    e[0] = RevStep{OP_DIV, -1000, rb, x};
                    push_cand(x * vb, 1, 1, e);
                }

                if (x > vb && (x - vb) < (x / 2 + 1)) {
                    std::array<RevStep, 4> e{};
                    e[0] = RevStep{OP_ADD, -1000, rb, x};
                    push_cand(x - vb, 1, 1, e);
                } else if (vb > x && (vb - x) < (x / 2 + 1)) {
                    std::array<RevStep, 4> e{};
                    e[0] = RevStep{OP_SUB, rb, -1000, x};
                    push_cand(vb - x, 1, 1, e);
                }

                if (vb >= 2 && x > vb) {
                    uint64_t q = x / vb;
                    uint64_t rem = x % vb;
                    if (rem > 0) {
                        int r_rem = st.find_reg(rem);
                        if (r_rem >= 0) {
                            std::array<RevStep, 4> e{};
                            e[0] = RevStep{OP_MUL, -1000, rb, q * vb};
                            e[1] = RevStep{OP_ADD, -1, static_cast<int16_t>(r_rem), x};
                            push_cand(q, 2, 2, e);
                        } else if (const uint32_t* p1r = st.find_p1_fast(rem)) {
                            const P1Entry& pe = st.p1_entries[*p1r];
                            std::array<RevStep, 4> e{};
                            e[0] = RevStep{pe.op, pe.ri, pe.rj, pe.val};
                            e[1] = RevStep{OP_MUL, -1000, rb, q * vb};
                            e[2] = RevStep{OP_ADD, -2, -1, x};
                            push_cand(q, 3, 3, e);
                        }
                        uint64_t rem2 = vb - rem;
                        __uint128_t up = static_cast<__uint128_t>(q + 1) * vb;
                        if (up <= lim) {
                            uint64_t up64 = static_cast<uint64_t>(up);
                            int r_rem2 = st.find_reg(rem2);
                            if (r_rem2 >= 0) {
                                std::array<RevStep, 4> e{};
                                e[0] = RevStep{OP_MUL, -1000, rb, up64};
                                e[1] = RevStep{OP_SUB, -1, static_cast<int16_t>(r_rem2), x};
                                push_cand(q + 1, 2, 2, e);
                            } else if (const uint32_t* p1r = st.find_p1_fast(rem2)) {
                                const P1Entry& pe = st.p1_entries[*p1r];
                                std::array<RevStep, 4> e{};
                                e[0] = RevStep{pe.op, pe.ri, pe.rj, pe.val};
                                e[1] = RevStep{OP_MUL, -1000, rb, up64};
                                e[2] = RevStep{OP_SUB, -2, -1, x};
                                push_cand(q + 1, 3, 3, e);
                            }
                        }
                    }

                    // Flipped affine & shifted ancestor for large live register vb
                    uint64_t qr = (x + vb / 2) / vb;
                    if (qr >= 2 && qr <= 1000000) {
                        __uint128_t prod = static_cast<__uint128_t>(qr) * vb;
                        if (prod <= lim) {
                            uint64_t p64 = static_cast<uint64_t>(prod);
                            uint64_t diff = (p64 >= x) ? (p64 - x) : (x - p64);
                            if (diff > 0 && diff < (x / 16 + 1)) {
                                uint8_t adj_op = (x > p64) ? OP_ADD : OP_SUB;
                                int rq = st.find_reg(qr);
                                if (rq >= 0) {
                                    std::array<RevStep, 4> e{};
                                    e[0] = RevStep{OP_MUL, static_cast<int16_t>(rq), rb, p64};
                                    e[1] = RevStep{adj_op, -1, -1000, x};
                                    push_cand(diff, 2, 2, e);
                                } else if (const uint32_t* p1q = st.find_p1_fast(qr)) {
                                    const P1Entry& pe = st.p1_entries[*p1q];
                                    std::array<RevStep, 4> e{};
                                    e[0] = RevStep{pe.op, pe.ri, pe.rj, pe.val};
                                    e[1] = RevStep{OP_MUL, -1, rb, p64};
                                    e[2] = RevStep{adj_op, -2, -1000, x};
                                    push_cand(diff, 3, 3, e);
                                }
                            }
                        }
                        __uint128_t prod2 = static_cast<__uint128_t>(qr) * vb;
                        uint64_t abs_rem = (prod2 >= x) ? static_cast<uint64_t>(prod2 - x)
                                                        : static_cast<uint64_t>(x - prod2);
                        if (abs_rem > 0 && (abs_rem % qr) == 0) {
                            uint64_t delta = abs_rem / qr;
                            uint64_t anc = (prod2 > x) ? (vb - delta) : (vb + delta);
                            if (anc >= 1 && anc <= lim && qr < x / 8) {
                                uint8_t d_op = (prod2 > x) ? OP_SUB : OP_ADD;
                                int rd = st.find_reg(delta);
                                if (rd >= 0) {
                                    std::array<RevStep, 4> e{};
                                    e[0] = RevStep{d_op, rb, static_cast<int16_t>(rd), anc};
                                    e[1] = RevStep{OP_MUL, -1000, -1, x};
                                    push_cand(qr, 2, 2, e);
                                } else if (const uint32_t* p1d = st.find_p1_fast(delta)) {
                                    const P1Entry& pe = st.p1_entries[*p1d];
                                    std::array<RevStep, 4> e{};
                                    e[0] = RevStep{pe.op, pe.ri, pe.rj, pe.val};
                                    e[1] = RevStep{d_op, rb, -1, anc};
                                    e[2] = RevStep{OP_MUL, -1000, -2, x};
                                    push_cand(qr, 3, 3, e);
                                }
                            }
                        }
                    }
                }
            }

            // 2. Squares, near-squares, scaled near-squares
            if (cfg.use_squares && x >= 16) {
                uint64_t s = isqrt_u64(x);
                for (uint64_t cand_s : {s, s + 1}) {
                    if (cand_s < 2) continue;
                    __uint128_t sq = static_cast<__uint128_t>(cand_s) * cand_s;
                    if (sq > lim) continue;
                    uint64_t sq64 = static_cast<uint64_t>(sq);
                    if (sq64 == x) {
                        std::array<RevStep, 4> e{};
                        e[0] = RevStep{OP_MUL, -1000, -1000, x};
                        push_cand(cand_s, 1, 1, e);
                    } else {
                        uint64_t diff = (x > sq64) ? (x - sq64) : (sq64 - x);
                        uint8_t dop = (x > sq64) ? OP_ADD : OP_SUB;
                        int rr = st.find_reg(diff);
                        if (rr >= 0) {
                            std::array<RevStep, 4> e{};
                            e[0] = RevStep{OP_MUL, -1000, -1000, sq64};
                            e[1] = RevStep{dop, -1, static_cast<int16_t>(rr), x};
                            push_cand(cand_s, 2, 2, e);
                        } else if (const uint32_t* p1d = st.find_p1_fast(diff)) {
                            const P1Entry& pe = st.p1_entries[*p1d];
                            std::array<RevStep, 4> e{};
                            e[0] = RevStep{pe.op, pe.ri, pe.rj, pe.val};
                            e[1] = RevStep{OP_MUL, -1000, -1000, sq64};
                            e[2] = RevStep{dop, -2, -1, x};
                            push_cand(cand_s, 3, 3, e);
                        }
                    }
                }
                for (const auto& [vm, rm_u8] : st.live_list) {
                    if (vm < 2 || vm > 256 || vm >= x) continue;
                    uint64_t ms = isqrt_u64(x / vm);
                    for (uint64_t cs : {ms, ms + 1}) {
                        if (cs < 4) continue;
                        __uint128_t sq = static_cast<__uint128_t>(cs) * cs;
                        __uint128_t prod = sq * vm;
                        if (prod > lim) continue;
                        uint64_t sq64 = static_cast<uint64_t>(sq);
                        uint64_t p64 = static_cast<uint64_t>(prod);
                        if (p64 == x) {
                            std::array<RevStep, 4> e{};
                            e[0] = RevStep{OP_MUL, -1000, -1000, sq64};
                            e[1] = RevStep{OP_MUL, -1, static_cast<int16_t>(rm_u8), x};
                            push_cand(cs, 2, 2, e);
                        } else {
                            uint64_t diff = (x > p64) ? (x - p64) : (p64 - x);
                            uint8_t dop = (x > p64) ? OP_ADD : OP_SUB;
                            int rr = st.find_reg(diff);
                            if (rr >= 0) {
                                std::array<RevStep, 4> e{};
                                e[0] = RevStep{OP_MUL, -1000, -1000, sq64};
                                e[1] = RevStep{OP_MUL, -1, static_cast<int16_t>(rm_u8), p64};
                                e[2] = RevStep{dop, -2, static_cast<int16_t>(rr), x};
                                push_cand(cs, 3, 3, e);
                            }
                        }
                    }
                }
            }

            // 3. Curated P1 divisors (Bloom-guarded!)
            if (cfg.use_p1_divisors && x > 32) {
                int p1p1_hits = 0;
                const int max_p1p1_per_node = 18;
                for (uint32_t pi : p1_divs) {
                    const P1Entry& eb = st.p1_entries[pi];
                    uint64_t vb = eb.val;
                    if (vb >= x) {
                        if (vb - x < x / 8) {
                            std::array<RevStep, 4> e{};
                            e[0] = RevStep{eb.op, eb.ri, eb.rj, vb};
                            e[1] = RevStep{OP_SUB, -1, -1000, x};
                            push_cand(vb - x, 2, 2, e);
                        }
                        continue;
                    }
                    if (x - vb < x / 8) {
                        std::array<RevStep, 4> e{};
                        e[0] = RevStep{eb.op, eb.ri, eb.rj, vb};
                        e[1] = RevStep{OP_ADD, -1000, -1, x};
                        push_cand(x - vb, 2, 2, e);
                    }

                    uint64_t q = x / vb;
                    uint64_t rem = x % vb;
                    if (rem == 0) {
                        std::array<RevStep, 4> e{};
                        e[0] = RevStep{eb.op, eb.ri, eb.rj, vb};
                        e[1] = RevStep{OP_MUL, -1000, -1, x};
                        push_cand(q, 2, 2, e);
                        continue;
                    }
                    int r_rem = st.find_reg(rem);
                    if (r_rem >= 0) {
                        std::array<RevStep, 4> e{};
                        e[0] = RevStep{eb.op, eb.ri, eb.rj, vb};
                        e[1] = RevStep{OP_MUL, -1000, -1, q * vb};
                        e[2] = RevStep{OP_ADD, -2, static_cast<int16_t>(r_rem), x};
                        push_cand(q, 3, 3, e);
                    } else if (cfg.use_p1_p1_qr && p1p1_hits < max_p1p1_per_node && vb >= 64) {
                        if (const uint32_t* p1r = st.find_p1_fast(rem)) {
                            const P1Entry& er = st.p1_entries[*p1r];
                            std::array<RevStep, 4> e{};
                            e[0] = RevStep{eb.op, eb.ri, eb.rj, vb};
                            e[1] = RevStep{er.op, er.ri, er.rj, rem};
                            e[2] = RevStep{OP_MUL, -1000, -1, q * vb};
                            e[3] = RevStep{OP_ADD, -3, -2, x};
                            push_cand(q, 4, 4, e);
                            ++p1p1_hits;
                        }
                    }

                    uint64_t rem2 = vb - rem;
                    __uint128_t up = static_cast<__uint128_t>(q + 1) * vb;
                    if (up <= lim) {
                        uint64_t up64 = static_cast<uint64_t>(up);
                        int r_rem2 = st.find_reg(rem2);
                        if (r_rem2 >= 0) {
                            std::array<RevStep, 4> e{};
                            e[0] = RevStep{eb.op, eb.ri, eb.rj, vb};
                            e[1] = RevStep{OP_MUL, -1000, -1, up64};
                            e[2] = RevStep{OP_SUB, -2, static_cast<int16_t>(r_rem2), x};
                            push_cand(q + 1, 3, 3, e);
                        } else if (cfg.use_p1_p1_qr && p1p1_hits < max_p1p1_per_node && vb >= 64) {
                            if (const uint32_t* p1r = st.find_p1_fast(rem2)) {
                                const P1Entry& er = st.p1_entries[*p1r];
                                std::array<RevStep, 4> e{};
                                e[0] = RevStep{eb.op, eb.ri, eb.rj, vb};
                                e[1] = RevStep{er.op, er.ri, er.rj, rem2};
                                e[2] = RevStep{OP_MUL, -1000, -1, up64};
                                e[3] = RevStep{OP_SUB, -3, -2, x};
                                push_cand(q + 1, 4, 4, e);
                                ++p1p1_hits;
                            }
                        }
                    }
                }
            }
        }

        std::sort(next_cands.begin(), next_cands.end(), [](const NextCand& a, const NextCand& b) {
            return a.score < b.score;
        });

        cur_layer.clear();
        for (const auto& nc : next_cands) {
            if (static_cast<int>(cur_layer.size()) >= cfg.beam_width) break;
            if (nc.node.g >= best_total) continue;
            if (const int* old_g = best_g.find(nc.node.val); old_g && *old_g <= nc.node.g) continue;
            best_g.insert_or_assign(nc.node.val, nc.node.g);
            int nid = static_cast<int>(arena.size());
            arena.push_back(nc.node);
            cur_layer.push_back(nid);
            bool allow3 = cfg.use_r3_close && (static_cast<int>(cur_layer.size()) <= 4);
            try_close_node(nid, allow3);
        }
    }

    return best_plan;
}

// =========================================================================
// Guaranteed Ceiling-Safe Fallback Constructor
// =========================================================================

inline int ensure_const_one(MachineState& st, int pin_lvl = 10) {
    int r1 = st.find_reg(1);
    if (r1 >= 0) {
        st.pin[r1] = std::max(st.pin[r1], pin_lvl);
        return r1;
    }
    st.rebuild_live();
    if (st.live_list.empty()) return -1;
    uint8_t r0 = st.live_list[0].second;
    return st.emit_value(OP_DIV, r0, r0, (1ULL << r0), pin_lvl);
}

inline int ensure_small_int(MachineState& st, uint64_t val, int pin_lvl = 6) {
    if (val == 0 || val > st.limit) return -1;
    int ex = st.find_reg(val);
    if (ex >= 0) {
        st.pin[ex] = std::max(st.pin[ex], pin_lvl);
        return ex;
    }
    Plan pl = close_target_upto2(st, val);
    if (pl.valid) return execute_plan(st, pl, pin_lvl, 1);

    int r1 = ensure_const_one(st, 10);
    if (r1 < 0) return -1;
    if (val == 1) return r1;

    int msb = bit_len(val) - 1;
    int acc = r1;
    for (int b = msb - 1; b >= 0; --b) {
        uint64_t prot = (1ULL << r1) | (1ULL << acc);
        acc = st.emit_value(OP_ADD, static_cast<uint8_t>(acc), static_cast<uint8_t>(acc), prot, 1);
        if (acc < 0) return -1;
        if ((val >> b) & 1ULL) {
            prot = (1ULL << r1) | (1ULL << acc);
            acc = st.emit_value(OP_ADD, static_cast<uint8_t>(acc), static_cast<uint8_t>(r1), prot, 1);
            if (acc < 0) return -1;
        }
    }
    st.pin[acc] = std::max(st.pin[acc], pin_lvl);
    return acc;
}

inline int build_target_safe_fallback(MachineState& st, uint64_t target, int final_pin = 2) {
    int ex = st.find_reg(target);
    if (ex >= 0) return ex;
    Plan cl = close_target_upto2(st, target);
    if (cl.valid) return execute_plan(st, cl, final_pin, 1);

    int r1 = ensure_const_one(st, 10);
    if (r1 < 0) return -1;
    if (target <= 32) return ensure_small_int(st, target, final_pin);

    st.rebuild_live();
    int best_rb = -1;
    uint64_t best_vb = 0;
    uint64_t sq = isqrt_u64(target);
    for (const auto& [v, r] : st.live_list) {
        if (v >= 2 && v <= sq && v > best_vb) {
            best_vb = v;
            best_rb = r;
        }
    }
    if (best_rb >= 0 && best_vb >= 16) {
        uint64_t q = target / best_vb;
        uint64_t rem = target % best_vb;
        int old_pin = st.pin[best_rb];
        st.pin[best_rb] = std::max(st.pin[best_rb], 20);
        int rq = build_target_safe_fallback(st, q, 18);
        if (rq < 0) return -1;
        int rb_now = st.find_reg(best_vb);
        if (rb_now < 0) return -1;
        uint64_t prot = (1ULL << rq) | (1ULL << rb_now);
        int rprod = st.emit_value(OP_MUL, static_cast<uint8_t>(rq), static_cast<uint8_t>(rb_now), prot, 18);
        if (rprod < 0) return -1;
        st.pin[rb_now] = old_pin;
        st.pin[rq] = 1;
        if (rem == 0) {
            st.pin[rprod] = std::max(st.pin[rprod], final_pin);
            return rprod;
        }
        int rrem = build_target_safe_fallback(st, rem, 1);
        if (rrem < 0) return -1;
        int rprod_now = st.find_reg(q * best_vb);
        if (rprod_now < 0) return -1;
        int rfin = st.emit_value(OP_ADD, static_cast<uint8_t>(rprod_now), static_cast<uint8_t>(rrem),
                                 (1ULL << rprod_now) | (1ULL << rrem), final_pin);
        st.pin[rprod_now] = 1;
        return rfin;
    }

    int msb = bit_len(target) - 1;
    int acc = r1;
    for (int b = msb - 1; b >= 0; --b) {
        int r1_now = st.find_reg(1);
        if (r1_now < 0) return -1;
        uint64_t prot = (1ULL << r1_now) | (1ULL << acc);
        acc = st.emit_value(OP_ADD, static_cast<uint8_t>(acc), static_cast<uint8_t>(acc), prot, 1);
        if (acc < 0) return -1;
        if ((target >> b) & 1ULL) {
            r1_now = st.find_reg(1);
            prot = (1ULL << r1_now) | (1ULL << acc);
            acc = st.emit_value(OP_ADD, static_cast<uint8_t>(acc), static_cast<uint8_t>(r1_now), prot, 1);
            if (acc < 0) return -1;
        }
    }
    st.pin[acc] = std::max(st.pin[acc], final_pin);
    return acc;
}

// =========================================================================
// General Large-Register Affine, Shifted-Ancestor & Rational Decomposition!
// Catches T = q*(vb +/- delta), T = q*vb +/- rem, and T = q*(vb/d) +/- rem
// EVEN WHEN q and delta/rem are NOT yet in R or P1!
// =========================================================================

struct AffineDecomp {
    enum Kind : uint8_t { NONE = 0, SHIFTED_ANC, GENERAL_AFFINE };
    Kind kind = NONE;
    int bit_gain = 0;
    uint64_t base_val = 0;   // vb (or vb / div_d)
    uint64_t orig_vb = 0;
    uint64_t div_d = 1;      // >1 if base_val = orig_vb / div_d
    uint64_t q = 0;
    uint64_t delta_or_rem = 0;
    bool is_add = true;      // for SHIFTED_ANC: H = base +/- delta; for GENERAL_AFFINE: T = q*base +/- rem
};

inline AffineDecomp find_best_live_decomposition(MachineState& st, uint64_t target) {
    AffineDecomp best;
    const int bt = bit_len(target);
    if (bt < 18) return best;
    st.rebuild_live();
    const uint64_t lim = st.limit;

    auto eval_base = [&](uint64_t u, uint64_t orig_vb, uint64_t div_d, int extra_bit_pen) {
        if (u < 512 || u >= target) return;
        uint64_t q = (target + u / 2) / u;
        if (q < 2 || q > (target >> 9)) return;

        __uint128_t prod = static_cast<__uint128_t>(q) * u;
        uint64_t abs_rem = (prod >= target) ? static_cast<uint64_t>(prod - target)
                                            : static_cast<uint64_t>(target - prod);
        int bq = bit_len(q);

        // (A) Exact Shifted Ancestor: target = q * (u +/- delta)
        if (abs_rem > 0 && (abs_rem % q) == 0) {
            uint64_t delta = abs_rem / q;
            bool add_d = (target > prod);
            if ((!add_d && u > delta) || (add_d && static_cast<__uint128_t>(u) + delta <= lim)) {
                int bd = bit_len(delta);
                int gain = bt - (bq + bd + 6 + extra_bit_pen);
                if (gain > best.bit_gain) {
                    best.kind = AffineDecomp::SHIFTED_ANC;
                    best.bit_gain = gain;
                    best.base_val = u;
                    best.orig_vb = orig_vb;
                    best.div_d = div_d;
                    best.q = q;
                    best.delta_or_rem = delta;
                    best.is_add = add_d;
                }
            }
        }

        // (B) General Affine / Exact Product: target = q * u +/- rem (requires prod <= lim!)
        if (prod <= lim) {
            int br = (abs_rem == 0) ? 0 : bit_len(abs_rem);
            int pen = (abs_rem == 0) ? 4 : 8;
            int gain = bt - (bq + br + pen + extra_bit_pen);
            if (gain > best.bit_gain) {
                best.kind = AffineDecomp::GENERAL_AFFINE;
                best.bit_gain = gain;
                best.base_val = u;
                best.orig_vb = orig_vb;
                best.div_d = div_d;
                best.q = q;
                best.delta_or_rem = abs_rem;
                best.is_add = (target >= prod);
            }
        }
    };

    for (const auto& [vb, rb] : st.live_list) {
        (void)rb;
        if (vb < 1024) continue;
        eval_base(vb, vb, 1, 0);
        // Also check small exact divisors of vb (catches rational chains like (9/2)*T_i!)
        for (uint64_t d : {2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 8ULL, 9ULL, 10ULL, 12ULL, 15ULL, 16ULL}) {
            if ((vb % d) == 0 && (vb / d) >= 512) {
                int pen = (st.find_reg(d) >= 0) ? 3 : 6;
                eval_base(vb / d, vb, d, pen);
            }
        }
    }

    return best;
}

inline int solve_one_target_core(MachineState& st, uint64_t target, const BeamConfig& cfg,
                                 int final_pin, bool allow_decomp) {
    int ex = st.find_reg(target);
    if (ex >= 0) {
        if (final_pin > st.pin[ex]) st.pin[ex] = final_pin;
        return ex;
    }

    // Immediate <= 3 op closure always wins
    Plan quick = close_target_upto3(st, target, cfg.use_r3_close, cfg.use_r3_close);
    if (quick.valid && quick.cost() <= 3) {
        int r = execute_plan(st, quick, final_pin, 1);
        if (r >= 0 && st.regs[r] == target) return r;
    }

    // Check if there is a high-gain general affine / shifted-ancestor decomposition against a live register!
    if (allow_decomp) {
        AffineDecomp dec = find_best_live_decomposition(st, target);
        if (dec.kind != AffineDecomp::NONE && dec.bit_gain >= 8) {
            // Execute decomposition on a trial copy, and compare against direct beam on another trial copy!
            size_t orig_len = st.prog.size();
            MachineState st_dec = st;
            bool dec_ok = false;
            int r_dec = -1;

            BeamConfig sub_cfg = cfg;
            sub_cfg.beam_width = std::min(cfg.beam_width, 32);
            sub_cfg.max_expansions = std::min(cfg.max_expansions, 100);

            int r_base = -1;
            if (dec.div_d == 1) {
                r_base = st_dec.find_reg(dec.orig_vb);
            } else {
                int rd = solve_one_target_core(st_dec, dec.div_d, sub_cfg, 18, false);
                int rorig = st_dec.find_reg(dec.orig_vb);
                if (rd >= 0 && rorig >= 0) {
                    r_base = st_dec.emit_value(OP_DIV, static_cast<uint8_t>(rorig), static_cast<uint8_t>(rd),
                                               (1ULL << rorig) | (1ULL << rd), 18);
                }
            }

            if (r_base >= 0) {
                int old_base_pin = st_dec.pin[r_base];
                st_dec.pin[r_base] = std::max(st_dec.pin[r_base], 20);

                if (dec.kind == AffineDecomp::SHIFTED_ANC) {
                    int r_delta = solve_one_target_core(st_dec, dec.delta_or_rem, sub_cfg, 18, false);
                    int rb_now = st_dec.find_reg(dec.base_val);
                    if (r_delta >= 0 && rb_now >= 0) {
                        uint8_t hop = dec.is_add ? OP_ADD : OP_SUB;
                        int r_anc = st_dec.emit_value(hop, static_cast<uint8_t>(rb_now), static_cast<uint8_t>(r_delta),
                                                      (1ULL << rb_now) | (1ULL << r_delta), 20);
                        uint64_t anc_val = (r_anc >= 0) ? st_dec.regs[r_anc] : 0;
                        st_dec.pin[rb_now] = old_base_pin;
                        if (r_anc >= 0) {
                            int r_q = solve_one_target_core(st_dec, dec.q, sub_cfg, 5, false);
                            int ranc_now = st_dec.find_reg(anc_val);
                            if (r_q >= 0 && ranc_now >= 0) {
                                r_dec = st_dec.emit_value(OP_MUL, static_cast<uint8_t>(r_q), static_cast<uint8_t>(ranc_now),
                                                          (1ULL << r_q) | (1ULL << ranc_now), final_pin);
                                // Keep ancestor at moderate pin (siblings may reuse it!)
                                st_dec.pin[ranc_now] = 4;
                                if (r_dec >= 0 && st_dec.regs[r_dec] == target) dec_ok = true;
                            }
                        }
                    }
                } else {
                    // GENERAL_AFFINE: P = q * base; target = P +/- rem
                    int r_q = solve_one_target_core(st_dec, dec.q, sub_cfg, 5, false);
                    int rb_now = st_dec.find_reg(dec.base_val);
                    if (r_q >= 0 && rb_now >= 0) {
                        int r_prod = st_dec.emit_value(OP_MUL, static_cast<uint8_t>(r_q), static_cast<uint8_t>(rb_now),
                                                       (1ULL << r_q) | (1ULL << rb_now), 20);
                        uint64_t prod_val = (r_prod >= 0) ? st_dec.regs[r_prod] : 0;
                        st_dec.pin[rb_now] = old_base_pin;
                        if (r_prod >= 0) {
                            if (dec.delta_or_rem == 0) {
                                st_dec.pin[r_prod] = std::max(st_dec.pin[r_prod], final_pin);
                                r_dec = r_prod;
                                if (st_dec.regs[r_dec] == target) dec_ok = true;
                            } else {
                                int r_rem = solve_one_target_core(st_dec, dec.delta_or_rem, sub_cfg, 2, false);
                                int rp_now = st_dec.find_reg(prod_val);
                                if (r_rem >= 0 && rp_now >= 0) {
                                    uint8_t aop = dec.is_add ? OP_ADD : OP_SUB;
                                    r_dec = st_dec.emit_value(aop, static_cast<uint8_t>(rp_now), static_cast<uint8_t>(r_rem),
                                                              (1ULL << rp_now) | (1ULL << r_rem), final_pin);
                                    st_dec.pin[rp_now] = 2;
                                    if (r_dec >= 0 && st_dec.regs[r_dec] == target) dec_ok = true;
                                }
                            }
                        }
                    }
                }
            }

            if (dec_ok) {
                size_t dec_cost = st_dec.prog.size() - orig_len;
                // Only run direct beam to compete if dec_cost > 4
                if (dec_cost <= 4) {
                    st = std::move(st_dec);
                    return r_dec;
                }
                Plan direct = build_target_beam(st, target, cfg);
                if (!direct.valid || dec_cost <= static_cast<size_t>(direct.cost())) {
                    st = std::move(st_dec);
                    return r_dec;
                }
                int r = execute_plan(st, direct, final_pin, 1);
                if (r >= 0 && st.regs[r] == target) return r;
                st = std::move(st_dec);
                return r_dec;
            }
        }
    }

    Plan pl = build_target_beam(st, target, cfg);

    // If pool is still small and beam failed or was expensive (> bits/2.4 + 2), try exact isqrt split T = s^2 +/- r!
    if (allow_decomp && target >= (1ULL << 22) &&
        (!pl.valid || pl.cost() > static_cast<int>(bit_len(target) / 2.4) + 2)) {
        uint64_t s0 = isqrt_u64(target);
        uint64_t best_s = s0;
        uint64_t best_r = target - s0 * s0;
        bool best_add = true;
        if (static_cast<__uint128_t>(s0 + 1) * (s0 + 1) <= st.limit) {
            uint64_t r1 = (s0 + 1) * (s0 + 1) - target;
            if (r1 < best_r) { best_s = s0 + 1; best_r = r1; best_add = false; }
        }
        MachineState st_sq = st;
        size_t orig_len = st.prog.size();
        BeamConfig sub_cfg = cfg;
        sub_cfg.beam_width = std::min(cfg.beam_width, 32);
        sub_cfg.max_expansions = std::min(cfg.max_expansions, 100);
        int rs = solve_one_target_core(st_sq, best_s, sub_cfg, 18, true);
        int r_sq_res = -1;
        if (rs >= 0) {
            int r_s2 = st_sq.emit_value(OP_MUL, static_cast<uint8_t>(rs), static_cast<uint8_t>(rs), (1ULL << rs), 20);
            uint64_t s2_val = (r_s2 >= 0) ? st_sq.regs[r_s2] : 0;
            st_sq.pin[rs] = 4;
            if (r_s2 >= 0) {
                if (best_r == 0) {
                    st_sq.pin[r_s2] = std::max(st_sq.pin[r_s2], final_pin);
                    r_sq_res = r_s2;
                } else {
                    int r_rem = solve_one_target_core(st_sq, best_r, sub_cfg, 2, false);
                    int rs2_now = st_sq.find_reg(s2_val);
                    if (r_rem >= 0 && rs2_now >= 0) {
                        uint8_t aop = best_add ? OP_ADD : OP_SUB;
                        r_sq_res = st_sq.emit_value(aop, static_cast<uint8_t>(rs2_now), static_cast<uint8_t>(r_rem),
                                                    (1ULL << rs2_now) | (1ULL << r_rem), final_pin);
                        st_sq.pin[rs2_now] = 2;
                    }
                }
            }
        }
        if (r_sq_res >= 0 && st_sq.regs[r_sq_res] == target) {
            size_t sq_cost = st_sq.prog.size() - orig_len;
            if (!pl.valid || sq_cost < static_cast<size_t>(pl.cost())) {
                st = std::move(st_sq);
                return r_sq_res;
            }
        }
    }

    if (pl.valid) {
        int r = execute_plan(st, pl, final_pin, 1);
        if (r >= 0 && st.regs[r] == target) return r;
    }
    return build_target_safe_fallback(st, target, final_pin);
}

inline int solve_one_target(MachineState& st, uint64_t target, const BeamConfig& cfg, int final_pin = 2) {
    return solve_one_target_core(st, target, cfg, final_pin, true);
}

// =========================================================================
// Constant Kit Builders
// =========================================================================

enum class KitPreset {
    Minimal,
    SmallDense,
    StartDerived,
    MultiScale
};

inline void build_kit(MachineState& st, const PuzzleStructure& ps, KitPreset preset) {
    const uint64_t lim = st.limit;
    if (lim <= 4) return;

    auto safe_add_small = [&](uint64_t v, int p_lvl) {
        if (v >= 1 && v <= lim) ensure_small_int(st, v, p_lvl);
    };

    if (preset == KitPreset::Minimal) {
        safe_add_small(1, 9);
        if (lim >= 2) safe_add_small(2, 8);
        return;
    }

    if (preset == KitPreset::SmallDense) {
        safe_add_small(1, 9);
        for (uint64_t v : {2ULL, 3ULL, 4ULL, 5ULL, 7ULL, 8ULL, 11ULL, 13ULL, 16ULL}) {
            if (v <= lim && v <= ps.max_target) safe_add_small(v, 7);
        }
        uint64_t cap = std::min(isqrt_u64(ps.max_target), lim);
        uint64_t p2 = 16;
        int added = 0;
        while (p2 * 16ULL <= cap && added < 6) {
            int rp = st.find_reg(p2);
            if (rp < 0) break;
            int r2 = st.emit_value(OP_MUL, static_cast<uint8_t>(rp), static_cast<uint8_t>(rp), (1ULL << rp), 6);
            if (r2 < 0) break;
            p2 = st.regs[r2];
            ++added;
        }
        return;
    }

    if (preset == KitPreset::StartDerived) {
        safe_add_small(1, 9);
        if (lim >= 2) safe_add_small(2, 8);
        if (lim >= 3) safe_add_small(3, 7);
        st.rebuild_p1();
        std::vector<P1Entry> cands = st.p1_entries;
        std::sort(cands.begin(), cands.end(), [](const P1Entry& a, const P1Entry& b) {
            return a.val < b.val;
        });
        int budget = std::min(12, static_cast<int>(cands.size()));
        if (budget > 0) {
            for (int k = 0; k < budget; ++k) {
                size_t idx = static_cast<size_t>(k) * cands.size() / static_cast<size_t>(budget);
                const auto& e = cands[idx];
                if (e.val <= ps.max_target && st.find_reg(e.val) < 0) {
                    st.emit_value(e.op, e.ri, e.rj, 0, 5);
                }
            }
        }
        return;
    }

    if (preset == KitPreset::MultiScale) {
        safe_add_small(1, 9);
        for (uint64_t v : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL}) {
            if (v <= lim && v <= ps.max_target) safe_add_small(v, 7);
        }
        double log_hi = std::log2(static_cast<double>(std::max<uint64_t>(16, isqrt_u64(ps.max_target))));
        int target_count = std::min(24, st.num_regs - 14);
        int cur_cnt = std::popcount(st.defined_mask);
        for (int step = 0; cur_cnt < target_count && step < 24; ++step) {
            double want_log = 2.0 + (log_hi - 2.0) * (static_cast<double>(step + 1) / 24.0);
            uint64_t want = static_cast<uint64_t>(std::pow(2.0, want_log));
            if (want < 4 || want > lim) continue;
            st.rebuild_p1();
            int best_idx = -1;
            double best_err = 1e9;
            for (size_t i = 0; i < st.p1_entries.size(); ++i) {
                uint64_t v = st.p1_entries[i].val;
                if (v < 4 || v > lim) continue;
                double err = std::abs(std::log2(static_cast<double>(v)) - want_log);
                if (err < best_err) {
                    best_err = err;
                    best_idx = static_cast<int>(i);
                }
            }
            if (best_idx >= 0) {
                const auto& e = st.p1_entries[best_idx];
                if (st.emit_value(e.op, e.ri, e.rj, 0, 6) >= 0) ++cur_cnt;
            }
        }
        return;
    }
}

enum class OrderMode {
    CheapestFirst,
    Ascending,
    ClusterOrder,
    Descending,
    HubSeeded
};

inline Program run_pool_beam_strategy(const Puzzle& p, const PuzzleStructure& ps,
                                      KitPreset kit, OrderMode order_mode, const BeamConfig& cfg) {
    MachineState st;
    st.init(p);

    const int n = static_cast<int>(ps.sorted_targets.size());
    std::vector<uint8_t> solved(n, 0);
    int remaining = 0;
    for (int i = 0; i < n; ++i) {
        if (st.find_reg(ps.sorted_targets[i]) >= 0) solved[i] = 1;
        else ++remaining;
    }
    if (remaining == 0) return st.prog;

    build_kit(st, ps, kit);
    for (int i = 0; i < n; ++i) {
        if (!solved[i] && st.find_reg(ps.sorted_targets[i]) >= 0) {
            solved[i] = 1;
            --remaining;
        }
    }

    if (order_mode == OrderMode::HubSeeded) {
        // Seed top shared small prime/multiplicative atoms first (very cheap, unlock exact products!)
        for (size_t a = 0; a < std::min<size_t>(4, ps.shared_atoms.size()); ++a) {
            uint64_t av = ps.shared_atoms[a];
            if (av >= 2 && av <= p.value_limit && st.find_reg(av) < 0) {
                solve_one_target(st, av, cfg, 7);
            }
        }
        // Seed top MDL-scored hubs in ascending order (so smaller hubs help build larger hubs!)
        std::vector<uint64_t> hub_vals;
        int max_hubs = std::min(3, static_cast<int>(ps.hubs.size()));
        for (int h = 0; h < max_hubs; ++h) {
            if (ps.hubs[h].score < 16.0) break;
            hub_vals.push_back(ps.hubs[h].val);
        }
        std::sort(hub_vals.begin(), hub_vals.end());
        for (uint64_t hv : hub_vals) {
            if (hv <= p.value_limit && st.find_reg(hv) < 0) {
                solve_one_target(st, hv, cfg, 8);
            }
        }
        for (int i = 0; i < n; ++i) {
            if (!solved[i] && st.find_reg(ps.sorted_targets[i]) >= 0) {
                solved[i] = 1;
                --remaining;
            }
        }
    }

    std::vector<int> rem_children(n, 0);
    for (int i = 0; i < n; ++i) {
        for (int ch : ps.children[i]) {
            if (!solved[ch]) rem_children[i]++;
        }
    }

    auto mark_solved_and_decay_pins = [&](int ti, int r_out) {
        solved[ti] = 1;
        --remaining;
        if (r_out >= 0) {
            int p_lvl = (rem_children[ti] > 0 || ps.target_pin_val[ti] > 5.0) ? 7 : 3;
            st.pin[r_out] = std::max(st.pin[r_out], p_lvl);
        }
        for (int k = 0; k < n; ++k) {
            if (!solved[k] && st.find_reg(ps.sorted_targets[k]) >= 0) {
                solved[k] = 1;
                --remaining;
            }
        }
        for (int u = 0; u < n; ++u) {
            if (!solved[u]) continue;
            int left = 0;
            for (int ch : ps.children[u]) if (!solved[ch]) ++left;
            rem_children[u] = left;
            if (left == 0) {
                int ru = st.find_reg(ps.sorted_targets[u]);
                if (ru >= 0 && st.pin[ru] == 7) st.pin[ru] = 2;
            }
        }
    };

    if (order_mode == OrderMode::CheapestFirst || order_mode == OrderMode::HubSeeded) {
        while (remaining > 0) {
            int best_ti = -1;
            Plan best_pl;
            int best_cost = 1000000;

            for (int i = 0; i < n; ++i) {
                if (solved[i]) continue;
                Plan pl = close_target_upto2(st, ps.sorted_targets[i]);
                if (pl.valid && pl.cost() < best_cost) {
                    best_cost = pl.cost();
                    best_ti = i;
                    best_pl = std::move(pl);
                    if (best_cost <= 1) break;
                }
            }
            if (best_ti < 0) {
                for (int i = 0; i < n; ++i) {
                    if (solved[i]) continue;
                    Plan pl = close_target_upto3(st, ps.sorted_targets[i], true, true);
                    if (pl.valid && pl.cost() < best_cost) {
                        best_cost = pl.cost();
                        best_ti = i;
                        best_pl = std::move(pl);
                        break;
                    }
                }
            }
            if (best_ti >= 0) {
                int r_out = execute_plan(st, best_pl, 4, 1);
                if (r_out < 0 || st.regs[r_out] != ps.sorted_targets[best_ti]) {
                    r_out = build_target_safe_fallback(st, ps.sorted_targets[best_ti], 4);
                }
                mark_solved_and_decay_pins(best_ti, r_out);
                continue;
            }

            // Pick next target: prefer unsolved target with a high-gain live decomposition OR smallest unsolved!
            int pick = -1;
            int best_gain = 14;
            for (int i = 0; i < n; ++i) {
                if (solved[i]) continue;
                AffineDecomp d = find_best_live_decomposition(st, ps.sorted_targets[i]);
                if (d.kind != AffineDecomp::NONE && d.bit_gain > best_gain) {
                    best_gain = d.bit_gain;
                    pick = i;
                }
            }
            if (pick < 0) {
                for (int i = 0; i < n; ++i) {
                    if (!solved[i]) { pick = i; break; }
                }
            }
            if (pick < 0) break;
            int r_out = solve_one_target(st, ps.sorted_targets[pick], cfg, 5);
            mark_solved_and_decay_pins(pick, r_out);
        }
    } else {
        std::vector<int> seq;
        seq.reserve(n);
        if (order_mode == OrderMode::Ascending) {
            for (int i = 0; i < n; ++i) seq.push_back(i);
        } else if (order_mode == OrderMode::Descending) {
            for (int i = n - 1; i >= 0; --i) seq.push_back(i);
        } else {
            seq = ps.cluster_order;
        }
        for (int ti : seq) {
            if (solved[ti]) continue;
            int p_lvl = (rem_children[ti] > 0) ? 7 : 3;
            int r_out = solve_one_target(st, ps.sorted_targets[ti], cfg, p_lvl);
            mark_solved_and_decay_pins(ti, r_out);
        }
    }

    return st.prog;
}

} // namespace elf
