#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <numeric>
#include <random>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "arith.hpp"
#include "bank_gen.hpp"
#include "gpu_oracle.cuh"
#include "reg_sched.hpp"
#include "verifier.hpp"

namespace gpu_synth {

inline constexpr uint8_t kSrcTargetReuse = 6;
inline constexpr uint8_t kSrcFallback = 7;

struct CandidateRecipe {
    std::vector<OpStep> steps;      // non-bank ops in topological order producing target
    std::vector<int> dep_targets;   // indices in uncovered targets that this recipe reads
    uint8_t probe_src = 0;
};

struct CompileResult {
    bool valid = false;
    int length = 1000000;
    int peak_live_regs = 99;
    int used_bank_ops = 0;
    int sharing_saved_ops = 0;
    int fallback_targets = 0;
    std::array<int, 8> src_counts{};
    std::vector<santa2026::Instruction> program;
    std::vector<int> bank_utility;
    std::vector<std::vector<std::tuple<uint64_t, uint64_t, uint8_t, uint64_t>>> top_shared_chains;
};

// Strictly verify a ResolvedHit against bank_set and value_limit on CPU.
inline bool resolved_hit_to_recipe(
    const ResolvedHit& rh,
    uint64_t target_val,
    const std::unordered_set<uint64_t>& bank_set,
    uint64_t limit,
    CandidateRecipe& out) {
    if (rh.status != 1U || rh.n_ops > kMaxStepsPerHit) return false;
    out.steps.clear();
    out.dep_targets.clear();
    out.probe_src = rh.probe_src;

    std::unordered_set<uint64_t> avail = bank_set;
    for (uint8_t k = 0; k < rh.n_ops; ++k) {
        const OpStep& st = rh.steps[k];
        if (!avail.count(st.a) || !avail.count(st.b)) return false;
        uint64_t chk = 0;
        if (!apply_op_exact(st.a, st.b, st.op, limit, chk) || chk != st.res) return false;
        if (!avail.count(st.res)) {
            out.steps.push_back(st);
            avail.insert(st.res);
        }
    }
    return avail.count(target_val) > 0;
}

// Guaranteed-valid recursive base-bank decomposition fallback for any uncovered target.
inline CandidateRecipe build_fallback_recipe(
    uint64_t target,
    const std::vector<uint64_t>& bank_vals,
    uint64_t limit) {
    CandidateRecipe rec;
    rec.probe_src = kSrcFallback;

    std::unordered_set<uint64_t> avail(bank_vals.begin(), bank_vals.end());
    if (avail.count(target)) return rec;

    auto emit = [&](uint64_t a, uint64_t b, uint8_t op, uint64_t res) {
        if (avail.count(res)) return;
        OpStep st{};
        st.a = a; st.b = b; st.op = op; st.res = res;
        rec.steps.push_back(st);
        avail.insert(res);
    };

    if (!avail.count(1ULL) && !bank_vals.empty()) {
        emit(bank_vals[0], bank_vals[0], OP_DIV, 1ULL);
    }
    if (!avail.count(2ULL) && limit >= 2ULL) {
        emit(1ULL, 1ULL, OP_ADD, 2ULL);
    }

    std::function<void(uint64_t)> build_val = [&](uint64_t v) {
        if (avail.count(v)) return;

        for (uint64_t x : bank_vals) {
            if (x < v && avail.count(v - x)) { emit(v - x, x, OP_ADD, v); return; }
            if (x > 1ULL && (v % x) == 0ULL && avail.count(v / x)) { emit(v / x, x, OP_MUL, v); return; }
        }

        uint64_t best_m = 2ULL;
        for (uint64_t x : bank_vals) {
            if (x >= 2ULL && x <= v && x > best_m) best_m = x;
        }
        if (best_m == 2ULL) {
            uint64_t half = v >> 1;
            build_val(half);
            uint64_t dbl = half + half;
            emit(half, half, OP_ADD, dbl);
            if (v & 1ULL) {
                emit(dbl, 1ULL, OP_ADD, v);
            }
            return;
        }
        uint64_t q = v / best_m;
        uint64_t r = v % best_m;
        build_val(q);
        uint64_t prod = q * best_m;
        emit(q, best_m, OP_MUL, prod);
        if (r > 0ULL) {
            build_val(r);
            emit(prod, r, OP_ADD, v);
        }
    };

    build_val(target);
    return rec;
}

// Exact backward dead-code elimination on a verified straight-line register program.
// Preserves register indices & <=48-reg validity while dropping any unused instructions!
inline std::vector<santa2026::Instruction> prune_dead_instructions(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog) {
    if (prog.empty()) return prog;

    std::unordered_set<uint64_t> target_set;
    for (int64_t tv : puzzle.targets) target_set.insert(static_cast<uint64_t>(tv));

    std::array<uint64_t, 64> regs{};
    std::unordered_set<uint64_t> covered;
    for (size_t r = 0; r < puzzle.starting_values.size(); ++r) {
        uint64_t v = static_cast<uint64_t>(puzzle.starting_values[r]);
        regs[r] = v;
        if (target_set.count(v)) covered.insert(v);
    }

    const size_t n = prog.size();
    std::vector<uint8_t> first_cov(n, 0);
    for (size_t t = 0; t < n; ++t) {
        const auto& ins = prog[t];
        uint64_t a = regs[static_cast<size_t>(ins.i)];
        uint64_t b = regs[static_cast<size_t>(ins.j)];
        uint64_t v = 0;
        if (ins.op == '+') v = a + b;
        else if (ins.op == '-') v = a - b;
        else if (ins.op == '*') v = a * b;
        else v = a / b;
        regs[static_cast<size_t>(ins.d)] = v;
        if (target_set.count(v) && !covered.count(v)) {
            covered.insert(v);
            first_cov[t] = 1;
        }
    }

    std::vector<uint8_t> keep(n, 0);
    uint64_t live = 0;
    for (int t = static_cast<int>(n) - 1; t >= 0; --t) {
        const auto& ins = prog[static_cast<size_t>(t)];
        uint64_t bd = 1ULL << ins.d;
        if (first_cov[static_cast<size_t>(t)] || (live & bd) != 0ULL) {
            keep[static_cast<size_t>(t)] = 1;
            live = (live & ~bd) | (1ULL << ins.i) | (1ULL << ins.j);
        }
    }

    std::vector<santa2026::Instruction> out;
    out.reserve(n);
    for (size_t t = 0; t < n; ++t) {
        if (keep[t]) out.push_back(prog[t]);
    }
    auto vr = santa2026::verify_program(puzzle, out, false);
    return vr.valid ? out : prog;
}

// Run reg_sched::compact_program on a verified program to discover cross-recipes & compact ops.
inline bool compact_with_reg_sched(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& in_prog,
    bool thorough,
    uint64_t seed,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak) {
    reg_sched::PuzzleSpec spec;
    for (int64_t s : puzzle.starting_values) spec.starting_values.push_back(static_cast<uint64_t>(s));
    for (int64_t tv : puzzle.targets) spec.targets.push_back(static_cast<uint64_t>(tv));
    spec.value_limit = static_cast<uint64_t>(puzzle.value_limit);
    spec.num_registers = puzzle.registers;

    std::vector<reg_sched::Instruction> rprog;
    rprog.reserve(in_prog.size());
    for (const auto& ins : in_prog) {
        reg_sched::Op op = reg_sched::Op::Add;
        reg_sched::char_to_op(ins.op, op);
        rprog.push_back(reg_sched::Instruction{
            op,
            static_cast<uint8_t>(ins.i),
            static_cast<uint8_t>(ins.j),
            static_cast<uint8_t>(ins.d)});
    }

    reg_sched::ScheduleOptions opts;
    opts.mode = thorough ? reg_sched::Mode::Thorough : reg_sched::Mode::Fast;
    opts.target_registers = puzzle.registers;
    opts.allow_cross_recipes = true;
    opts.prune_dead_nodes = true;
    opts.minimize_peak_strictly = false;
    opts.max_recomputations = 0;
    opts.time_budget_ms = thorough ? 500.0 : 45.0;
    opts.seed = seed;
    opts.verify = true;

    auto sr = reg_sched::compact_program(spec, rprog, opts);
    if (!sr.verified || sr.peak_registers > puzzle.registers) return false;

    std::vector<santa2026::Instruction> sp;
    sp.reserve(sr.program.size());
    for (const auto& ins : sr.program) {
        sp.push_back(santa2026::Instruction{
            reg_sched::op_to_char(ins.op),
            static_cast<int>(ins.i),
            static_cast<int>(ins.j),
            static_cast<int>(ins.d)});
    }
    auto vr = santa2026::verify_program(puzzle, sp, true);
    if (!vr.valid || vr.peak_live_regs > puzzle.registers) return false;
    out_prog = std::move(sp);
    out_peak = vr.peak_live_regs;
    return true;
}

// ============================================================================
// Rolling-Bank Constructive Synthesizer (Guaranteed <= 48 regs by construction!)
// ============================================================================

struct RollingParams {
    int k_live = 43;            // active live bank cap (<= max_regs - 4, guarantees >=4 scratch regs)
    int batch_k = 4;            // targets harvested per GPU D3-Bloom round
    int refresh_per_round = 6;  // max active slots refreshed per round once at k_live
    double max_bank_log2 = 28.0;
    bool keep_close_targets = true;
};

struct RollingRolloutResult {
    bool valid = false;
    int length = 1000000;
    int peak_live_regs = 99;
    int init_bank_ops = 0;
    int rounds = 0;
    int sharing_saved_ops = 0;
    int fallback_targets = 0;
    std::array<int, 8> src_counts{};
    std::vector<santa2026::Instruction> program;
    double sum_gpu_ms = 0.0;
    double sum_clear_ms = 0.0;
    double sum_build_ms = 0.0;
    double sum_probe_ms = 0.0;
    double sum_resolve_ms = 0.0;
    uint32_t last_n_d1 = 0;
    uint32_t last_n_d2 = 0;
    uint64_t total_fp_rejected = 0;
};

// Execute one complete rolling-bank synthesis rollout from initial base bank `init_bank`.
// Every register write is explicitly simulated and guaranteed <= puzzle.registers!
inline RollingRolloutResult run_rolling_rollout(
    const santa2026::Puzzle& puzzle,
    const Bank& init_bank,
    const std::vector<uint64_t>& all_uncovered_targets,
    GpuOracle& oracle,
    const RollingParams& rp,
    std::mt19937_64& rng) {
    RollingRolloutResult out;
    const int max_regs = puzzle.registers;
    const uint64_t limit = static_cast<uint64_t>(puzzle.value_limit);
    const int k_live_cap = std::max(init_bank.n_starts + 2, std::min(max_regs - 3, rp.k_live));

    // Exact live register file state:
    //   reg_active[r] = 1 -> pure bank register (sent to GPU oracle to generate D1/D2/D3)
    //   reg_anchor[r] = 1 -> covered boundary target kept live for T_u = T_anchor +/- Delta (-5..-10 bits!)
    //   total protected = active + anchor <= k_live_cap (<= max_regs - 4, guaranteeing >=4 free scratch regs!)
    std::vector<uint64_t> reg_val(static_cast<size_t>(max_regs), 0ULL);
    std::vector<uint8_t> reg_active(static_cast<size_t>(max_regs), 0);
    std::vector<uint8_t> reg_anchor(static_cast<size_t>(max_regs), 0);
    std::vector<int> reg_uses(static_cast<size_t>(max_regs), 0);
    std::vector<int> reg_last_round(static_cast<size_t>(max_regs), 0);
    std::unordered_map<uint64_t, int> val_to_reg;
    std::vector<santa2026::Instruction> prog;

    for (size_t r = 0; r < puzzle.starting_values.size(); ++r) {
        uint64_t v = static_cast<uint64_t>(puzzle.starting_values[r]);
        reg_val[r] = v;
        if (!val_to_reg.count(v)) {
            val_to_reg[v] = static_cast<int>(r);
            reg_active[r] = 1;
        }
    }

    auto count_protected = [&]() {
        int c = 0;
        for (int r = 0; r < max_regs; ++r) {
            if (reg_active[static_cast<size_t>(r)] || reg_anchor[static_cast<size_t>(r)]) ++c;
        }
        return c;
    };

    auto count_anchors = [&]() {
        int c = 0;
        for (int r = 0; r < max_regs; ++r) c += reg_anchor[static_cast<size_t>(r)];
        return c;
    };

    auto find_free_reg = [&]() -> int {
        for (int r = 0; r < max_regs; ++r) {
            if (!reg_active[static_cast<size_t>(r)] && !reg_anchor[static_cast<size_t>(r)]) return r;
        }
        return -1;
    };

    // Emit initial base bank B_0 into active registers (leaving room for initial target anchors)
    const int init_cap = std::max(init_bank.n_starts + 2, k_live_cap - 2);
    for (int i = init_bank.n_starts; i < init_bank.size(); ++i) {
        if (count_protected() >= init_cap) break;
        uint64_t va = init_bank.vals[static_cast<size_t>(init_bank.ops[static_cast<size_t>(i)].a)];
        uint64_t vb = init_bank.vals[static_cast<size_t>(init_bank.ops[static_cast<size_t>(i)].b)];
        uint64_t res_v = init_bank.vals[static_cast<size_t>(i)];
        if (val_to_reg.count(res_v)) continue;
        auto ita = val_to_reg.find(va);
        auto itb = val_to_reg.find(vb);
        if (ita == val_to_reg.end() || itb == val_to_reg.end()) continue;
        int rd = find_free_reg();
        if (rd < 0) break;

        prog.push_back(santa2026::Instruction{
            op_char(init_bank.ops[static_cast<size_t>(i)].op),
            ita->second, itb->second, rd});
        if (reg_val[static_cast<size_t>(rd)] != 0ULL) {
            auto it_old = val_to_reg.find(reg_val[static_cast<size_t>(rd)]);
            if (it_old != val_to_reg.end() && it_old->second == rd) val_to_reg.erase(it_old);
        }
        reg_val[static_cast<size_t>(rd)] = res_v;
        reg_active[static_cast<size_t>(rd)] = 1;
        val_to_reg[res_v] = rd;
        ++out.init_bank_ops;
    }

    // Track remaining uncovered targets (sorted ascending!)
    std::vector<uint64_t> rem_targets;
    for (uint64_t T : all_uncovered_targets) {
        if (!val_to_reg.count(T)) rem_targets.push_back(T);
    }
    std::sort(rem_targets.begin(), rem_targets.end());

    struct DeltaLink {
        int target_idx = -1;
        uint64_t anchor_val = 0;  // live anchor value in reg_anchor/reg_active
        uint64_t mul_val = 1;     // 1 = direct T_anchor +/- delta; >=2 = (mul_val * T_anchor) +/- delta
        uint8_t final_op = OP_ADD;// OP_ADD: base + delta; OP_SUB: base - delta (or delta - base if flip=1)
        uint8_t flip = 0;         // 0: base op delta; 1: delta - base
        uint64_t delta_val = 0;
        int query_idx = -1;
    };

    int round = 0;
    while (!rem_targets.empty()) {
        ++round;
        ++out.rounds;
        const int nr = static_cast<int>(rem_targets.size());

        // Garbage-collect obsolete target anchors: release ANY anchor not closest to any remaining target,
        // and keep at most 4 boundary anchors so pure active_bank stays at 41-43 regs (maximizing |D1|, |D2|, |D3|)!
        std::vector<int> live_anchor_regs;
        for (int r = 0; r < max_regs; ++r) {
            if (reg_anchor[static_cast<size_t>(r)] && reg_val[static_cast<size_t>(r)] > 0ULL) {
                live_anchor_regs.push_back(r);
            }
        }
        if (!live_anchor_regs.empty()) {
            std::unordered_map<int, int> anchor_score;
            for (int u = 0; u < nr; ++u) {
                uint64_t Tu = rem_targets[static_cast<size_t>(u)];
                int best_ar = -1;
                uint64_t best_d = ~0ULL;
                for (int ar : live_anchor_regs) {
                    uint64_t av = reg_val[static_cast<size_t>(ar)];
                    uint64_t d = (Tu > av) ? (Tu - av) : (av - Tu);
                    if (d < best_d) { best_d = d; best_ar = ar; }
                }
                if (best_ar >= 0) anchor_score[best_ar]++;
            }
            std::sort(live_anchor_regs.begin(), live_anchor_regs.end(), [&](int a, int b) {
                return anchor_score[a] > anchor_score[b];
            });
            std::vector<int> kept;
            for (int ar : live_anchor_regs) {
                if (anchor_score[ar] > 0 && kept.size() < 4) {
                    kept.push_back(ar);
                } else {
                    reg_anchor[static_cast<size_t>(ar)] = 0;
                }
            }
            live_anchor_regs = std::move(kept);
        }

        // Build current pure active bank vector + collect all live anchor values
        std::vector<uint64_t> active_vals;
        std::unordered_set<uint64_t> active_set;
        std::vector<uint64_t> anchor_vals;
        active_vals.reserve(static_cast<size_t>(max_regs));
        for (int r = 0; r < max_regs; ++r) {
            uint64_t v = reg_val[static_cast<size_t>(r)];
            if (v == 0ULL) continue;
            if (reg_active[static_cast<size_t>(r)]) {
                active_vals.push_back(v);
                active_set.insert(v);
            }
            if (reg_anchor[static_cast<size_t>(r)]) {
                anchor_vals.push_back(v);
            }
        }

        // Build deduplicated GPU query list:
        //   (1) all nr raw remaining targets T_u
        //   (2) for each T_u, closest live anchor delta |T_u - A| (typically 5-10 bits smaller!)
        //   (3) for each T_u, best small-multiple delta |T_u - m * A| when much smaller (mixed puzzles!)
        std::vector<uint64_t> gpu_queries;
        std::unordered_map<uint64_t, int> query_to_idx;
        auto add_query = [&](uint64_t qv) -> int {
            if (qv == 0ULL || qv > limit) return -1;
            auto it = query_to_idx.find(qv);
            if (it != query_to_idx.end()) return it->second;
            if (static_cast<int>(gpu_queries.size()) >= kMaxTargets) return -1;
            int idx = static_cast<int>(gpu_queries.size());
            gpu_queries.push_back(qv);
            query_to_idx[qv] = idx;
            return idx;
        };

        std::vector<int> raw_qidx(static_cast<size_t>(nr), -1);
        for (int t = 0; t < nr; ++t) {
            raw_qidx[static_cast<size_t>(t)] = add_query(rem_targets[static_cast<size_t>(t)]);
        }

        std::vector<DeltaLink> delta_links;
        if (!anchor_vals.empty()) {
            // Collect small bank multipliers (<= 64) for m * A +/- delta (mixed puzzles!)
            std::vector<uint64_t> small_muls;
            for (uint64_t bv : active_vals) {
                if (bv >= 2ULL && bv <= 64ULL) small_muls.push_back(bv);
            }
            for (int t = 0; t < nr; ++t) {
                uint64_t T = rem_targets[static_cast<size_t>(t)];
                // Best and 2nd-best 1x anchor deltas
                uint64_t best_d = T, best_d2 = T;
                uint64_t best_a = 0, best_a2 = 0;
                for (uint64_t av : anchor_vals) {
                    uint64_t d = (T > av) ? (T - av) : (av - T);
                    if (d == 0ULL) continue;
                    if (d < best_d) {
                        best_d2 = best_d; best_a2 = best_a;
                        best_d = d; best_a = av;
                    } else if (d < best_d2) {
                        best_d2 = d; best_a2 = av;
                    }
                }
                if (best_a > 0ULL && best_d < (T >> 1)) {
                    int qid = add_query(best_d);
                    if (qid >= 0) {
                        DeltaLink dl;
                        dl.target_idx = t;
                        dl.anchor_val = best_a;
                        dl.mul_val = 1ULL;
                        dl.final_op = (T > best_a) ? OP_ADD : OP_SUB;
                        dl.flip = 0;
                        dl.delta_val = best_d;
                        dl.query_idx = qid;
                        delta_links.push_back(dl);
                    }
                }
                if (nr <= 20 && best_a2 > 0ULL && best_d2 < (T >> 1)) {
                    int qid2 = add_query(best_d2);
                    if (qid2 >= 0) {
                        DeltaLink dl;
                        dl.target_idx = t;
                        dl.anchor_val = best_a2;
                        dl.mul_val = 1ULL;
                        dl.final_op = (T > best_a2) ? OP_ADD : OP_SUB;
                        dl.flip = 0;
                        dl.delta_val = best_d2;
                        dl.query_idx = qid2;
                        delta_links.push_back(dl);
                    }
                }
                // Best small-multiple anchor delta (2*A = A+A, or m*A for m in B_small)
                uint64_t best_md = best_d >> 1;
                uint64_t best_ma = 0;
                uint64_t best_m = 1ULL;
                uint64_t best_prod = 0;
                for (uint64_t av : anchor_vals) {
                    // Try 2*av = av + av (always 1 op even if 2 not in B!)
                    uint64_t prod2 = 0;
                    if (add_le_limit(av, av, limit, prod2)) {
                        uint64_t d = (T > prod2) ? (T - prod2) : (prod2 - T);
                        if (d < best_md) {
                            best_md = d; best_ma = av; best_m = 2ULL; best_prod = prod2;
                        }
                    }
                    for (uint64_t m : small_muls) {
                        uint64_t prod = 0;
                        if (mul_le_limit(av, m, limit, prod)) {
                            uint64_t d = (T > prod) ? (T - prod) : (prod - T);
                            if (d < best_md) {
                                best_md = d; best_ma = av; best_m = m; best_prod = prod;
                            }
                        }
                    }
                }
                if (best_ma > 0ULL) {
                    if (best_md == 0ULL) {
                        // Exact multiple T == m * A (0 delta ops!!)
                        DeltaLink dl;
                        dl.target_idx = t;
                        dl.anchor_val = best_ma;
                        dl.mul_val = best_m;
                        dl.delta_val = 0ULL;
                        dl.query_idx = -1;
                        delta_links.push_back(dl);
                    } else if (best_md < (T >> 2)) {
                        int qid = add_query(best_md);
                        if (qid >= 0) {
                            DeltaLink dl;
                            dl.target_idx = t;
                            dl.anchor_val = best_ma;
                            dl.mul_val = best_m;
                            dl.final_op = (T > best_prod) ? OP_ADD : OP_SUB;
                            dl.flip = 0;
                            dl.delta_val = best_md;
                            dl.query_idx = qid;
                            delta_links.push_back(dl);
                        }
                    }
                }
            }
        }

        // Evaluate active bank on GPU against ALL raw targets + live-anchor deltas in ONE call!
        BankEvalOutput eval = oracle.evaluate_bank(active_vals, gpu_queries, limit);
        out.sum_gpu_ms += eval.stats.ms_total;
        out.sum_clear_ms += eval.stats.ms_clear;
        out.sum_build_ms += eval.stats.ms_build;
        out.sum_probe_ms += eval.stats.ms_probe;
        out.sum_resolve_ms += eval.stats.ms_resolve;
        out.last_n_d1 = eval.stats.n_d1;
        out.last_n_d2 = eval.stats.n_d2;
        out.total_fp_rejected += eval.stats.fp_rejected;

        std::vector<std::vector<CandidateRecipe>> recs(static_cast<size_t>(nr));
        std::unordered_map<uint64_t, int> future_inter_pop;
        std::unordered_map<uint64_t, int> future_bank_use;

        // 1. Raw target recipes
        for (int t = 0; t < nr; ++t) {
            uint64_t T = rem_targets[static_cast<size_t>(t)];
            auto& dst = recs[static_cast<size_t>(t)];
            if (val_to_reg.count(T)) {
                CandidateRecipe r0;
                r0.probe_src = SRC_P0;
                dst.push_back(std::move(r0));
            }
            int qid = raw_qidx[static_cast<size_t>(t)];
            if (qid >= 0) {
                for (const auto& rh : eval.hits_by_target[static_cast<size_t>(qid)]) {
                    CandidateRecipe r;
                    if (resolved_hit_to_recipe(rh, T, active_set, limit, r)) {
                        dst.push_back(std::move(r));
                    }
                }
            }
        }

        // 2. Live-anchor delta & small-multiple recipes (T = A +/- Delta or T = (m * A) +/- Delta)!
        for (const auto& dl : delta_links) {
            uint64_t T = rem_targets[static_cast<size_t>(dl.target_idx)];
            auto& dst = recs[static_cast<size_t>(dl.target_idx)];

            auto append_anchor_steps = [&](CandidateRecipe& r) -> bool {
                uint64_t base = dl.anchor_val;
                if (dl.mul_val > 1ULL) {
                    if (dl.mul_val == 2ULL) {
                        uint64_t p2 = base + base;
                        if (p2 > limit) return false;
                        OpStep ms{base, base, p2, OP_ADD, {}};
                        r.steps.push_back(ms);
                        base = p2;
                    } else {
                        uint64_t pm = 0;
                        if (!mul_le_limit(base, dl.mul_val, limit, pm)) return false;
                        OpStep ms{base, dl.mul_val, pm, OP_MUL, {}};
                        r.steps.push_back(ms);
                        base = pm;
                    }
                }
                if (dl.delta_val > 0ULL) {
                    uint64_t lhs = (dl.flip == 0) ? base : dl.delta_val;
                    uint64_t rhs = (dl.flip == 0) ? dl.delta_val : base;
                    uint64_t chk = 0;
                    if (!apply_op_exact(lhs, rhs, dl.final_op, limit, chk) || chk != T) return false;
                    OpStep fs{lhs, rhs, T, dl.final_op, {}};
                    r.steps.push_back(fs);
                }
                return true;
            };

            if (dl.delta_val == 0ULL) {
                CandidateRecipe r;
                r.probe_src = kSrcTargetReuse;
                if (append_anchor_steps(r)) dst.push_back(std::move(r));
            } else if (active_set.count(dl.delta_val)) {
                CandidateRecipe r;
                r.probe_src = kSrcTargetReuse;
                if (append_anchor_steps(r)) dst.push_back(std::move(r));
            } else if (dl.query_idx >= 0) {
                int added = 0;
                for (const auto& rh : eval.hits_by_target[static_cast<size_t>(dl.query_idx)]) {
                    CandidateRecipe r;
                    if (resolved_hit_to_recipe(rh, dl.delta_val, active_set, limit, r)) {
                        r.probe_src = kSrcTargetReuse;
                        if (append_anchor_steps(r)) {
                            dst.push_back(std::move(r));
                            if (++added >= 8) break;
                        }
                    }
                }
            }
        }

        for (int t = 0; t < nr; ++t) {
            uint64_t T = rem_targets[static_cast<size_t>(t)];
            auto& dst = recs[static_cast<size_t>(t)];
            std::sort(dst.begin(), dst.end(), [](const CandidateRecipe& a, const CandidateRecipe& b) {
                return a.steps.size() < b.steps.size();
            });
            if (dst.empty()) {
                dst.push_back(build_fallback_recipe(T, active_vals, limit));
            }
            for (size_t k = 0; k < dst.size() && k < 4; ++k) {
                for (const auto& st : dst[k].steps) {
                    if (!active_set.count(st.res)) future_inter_pop[st.res]++;
                    if (k < 2) {
                        if (active_set.count(st.a)) future_bank_use[st.a]++;
                        if (active_set.count(st.b)) future_bank_use[st.b]++;
                    }
                }
            }
        }

        // Select batch of up to batch_k cheapest targets (left-tail order-statistic harvesting!)
        // On Round 1 (before any target anchors exist), harvest only 1-2 targets so Round 2 immediately unlocks -5..-10 bit delta probing!
        int cur_prot = count_protected();
        int eff_batch = rp.batch_k;
        if (anchor_vals.empty() && nr >= 6) {
            eff_batch = std::min(eff_batch, 2);
        } else if (cur_prot < k_live_cap - 4) {
            eff_batch = std::min(eff_batch, 3);
        }
        if (nr <= eff_batch) {
            eff_batch = nr;
        }

        std::vector<uint8_t> picked(static_cast<size_t>(nr), 0);
        std::vector<std::pair<int, int>> batch_picks;
        std::unordered_set<uint64_t> batch_produced = active_set;
        for (uint64_t av : anchor_vals) batch_produced.insert(av);

        for (int b = 0; b < eff_batch; ++b) {
            int best_t = -1;
            int best_r = 0;
            int best_marg = 1000000;
            int best_pop = -1;

            for (int t = 0; t < nr; ++t) {
                if (picked[static_cast<size_t>(t)]) continue;
                const auto& cands = recs[static_cast<size_t>(t)];
                for (int ri = 0; ri < static_cast<int>(cands.size()) && ri < 16; ++ri) {
                    const auto& c = cands[static_cast<size_t>(ri)];
                    int marg = 0;
                    int pop = 0;
                    for (const auto& st : c.steps) {
                        if (!batch_produced.count(st.res)) {
                            ++marg;
                            auto it = future_inter_pop.find(st.res);
                            if (it != future_inter_pop.end()) pop += it->second;
                        }
                    }
                    int jitter = static_cast<int>(rng() % 3ULL);
                    if (marg < best_marg ||
                        (marg == best_marg && pop + jitter > best_pop)) {
                        best_marg = marg;
                        best_pop = pop + jitter;
                        best_t = t;
                        best_r = ri;
                    }
                }
            }
            if (best_t < 0) break;

            if (b > 0 && nr - b >= 2) {
                int first_cost = static_cast<int>(recs[static_cast<size_t>(batch_picks[0].first)]
                                                      [static_cast<size_t>(batch_picks[0].second)].steps.size());
                if (best_marg > first_cost + 1 && cur_prot >= k_live_cap - 2) {
                    break;
                }
            }

            picked[static_cast<size_t>(best_t)] = 1;
            batch_picks.push_back({best_t, best_r});
            for (const auto& st : recs[static_cast<size_t>(best_t)][static_cast<size_t>(best_r)].steps) {
                batch_produced.insert(st.res);
            }
        }

        // Helper: evict the stalest/lowest-utility non-protected active (or surplus anchor) register
        auto evict_one_victim = [&](const std::unordered_set<uint64_t>& protect_vals, bool allow_anchor) -> int {
            int best_vic = -1;
            double worst_score = 1e18;
            for (int r = 0; r < max_regs; ++r) {
                bool is_act = (reg_active[static_cast<size_t>(r)] != 0);
                bool is_anc = (reg_anchor[static_cast<size_t>(r)] != 0);
                if (!is_act && !(allow_anchor && is_anc)) continue;
                uint64_t v = reg_val[static_cast<size_t>(r)];
                if (protect_vals.count(v)) continue;
                double prot = 0.0;
                if (is_anc) prot = 40.0;
                if (v <= 3ULL) prot += 100.0;
                else if (v <= 10ULL) prot += 20.0;
                auto it_fu = future_bank_use.find(v);
                int f_use = (it_fu != future_bank_use.end()) ? it_fu->second : 0;
                double sc = prot + 6.0 * f_use
                            + 1.2 * reg_uses[static_cast<size_t>(r)]
                            + 0.8 * reg_last_round[static_cast<size_t>(r)]
                            + (static_cast<double>(rng() % 100ULL) * 0.01);
                if (sc < worst_score) {
                    worst_score = sc;
                    best_vic = r;
                }
            }
            if (best_vic >= 0) {
                reg_active[static_cast<size_t>(best_vic)] = 0;
                reg_anchor[static_cast<size_t>(best_vic)] = 0;
                auto it = val_to_reg.find(reg_val[static_cast<size_t>(best_vic)]);
                if (it != val_to_reg.end() && it->second == best_vic) val_to_reg.erase(it);
                reg_val[static_cast<size_t>(best_vic)] = 0ULL;
            }
            return best_vic;
        };

        std::unordered_set<uint64_t> round_targets_emitted;
        int refreshes_left = rp.refresh_per_round;

        for (size_t bidx = 0; bidx < batch_picks.size(); ++bidx) {
            int t_idx = batch_picks[bidx].first;
            int r_idx = batch_picks[bidx].second;
            uint64_t T = rem_targets[static_cast<size_t>(t_idx)];
            const auto& rec = recs[static_cast<size_t>(t_idx)][static_cast<size_t>(r_idx)];

            std::vector<OpStep> todo;
            std::unordered_set<uint64_t> sim_live;
            bool inputs_ok = true;
            for (const auto& st : rec.steps) {
                if (val_to_reg.count(st.res) || sim_live.count(st.res)) {
                    continue;
                }
                if ((!val_to_reg.count(st.a) && !sim_live.count(st.a)) ||
                    (!val_to_reg.count(st.b) && !sim_live.count(st.b))) {
                    inputs_ok = false;
                    break;
                }
                todo.push_back(st);
                sim_live.insert(st.res);
            }
            if (!inputs_ok) {
                if (bidx > 0) break;
                return out;
            }
            out.sharing_saved_ops += static_cast<int>(rec.steps.size() - todo.size());
            if (rec.probe_src < out.src_counts.size()) out.src_counts[rec.probe_src]++;
            if (rec.probe_src == kSrcFallback) ++out.fallback_targets;

            std::unordered_set<uint64_t> later_batch_inputs;
            for (size_t bj = bidx + 1; bj < batch_picks.size(); ++bj) {
                const auto& rlater = recs[static_cast<size_t>(batch_picks[bj].first)]
                                         [static_cast<size_t>(batch_picks[bj].second)];
                for (const auto& st2 : rlater.steps) {
                    later_batch_inputs.insert(st2.a);
                    later_batch_inputs.insert(st2.b);
                }
            }

            std::unordered_map<uint64_t, int> local_last_use;
            for (int si = 0; si < static_cast<int>(todo.size()); ++si) {
                local_last_use[todo[static_cast<size_t>(si)].a] = si;
                local_last_use[todo[static_cast<size_t>(si)].b] = si;
            }

            for (int si = 0; si < static_cast<int>(todo.size()); ++si) {
                const OpStep& st = todo[static_cast<size_t>(si)];
                auto ita = val_to_reg.find(st.a);
                auto itb = val_to_reg.find(st.b);
                if (ita == val_to_reg.end() || itb == val_to_reg.end()) {
                    return out;
                }
                int ra = ita->second;
                int rb = itb->second;
                reg_uses[static_cast<size_t>(ra)]++;
                reg_uses[static_cast<size_t>(rb)]++;
                reg_last_round[static_cast<size_t>(ra)] = round;
                reg_last_round[static_cast<size_t>(rb)] = round;

                std::unordered_set<uint64_t> protect_this;
                for (int sj = si; sj < static_cast<int>(todo.size()); ++sj) {
                    protect_this.insert(todo[static_cast<size_t>(sj)].a);
                    protect_this.insert(todo[static_cast<size_t>(sj)].b);
                }
                std::unordered_set<uint64_t> protect_batch = protect_this;
                for (uint64_t lv : later_batch_inputs) protect_batch.insert(lv);

                int rd = -1;
                bool a_free = (!reg_active[static_cast<size_t>(ra)] && !reg_anchor[static_cast<size_t>(ra)] &&
                               local_last_use[st.a] == si);
                bool b_free = (!reg_active[static_cast<size_t>(rb)] && !reg_anchor[static_cast<size_t>(rb)] &&
                               local_last_use[st.b] == si);
                if (a_free && !later_batch_inputs.count(st.a)) {
                    rd = ra;
                } else if (b_free && !later_batch_inputs.count(st.b)) {
                    rd = rb;
                } else {
                    for (int r = 0; r < max_regs; ++r) {
                        if (reg_active[static_cast<size_t>(r)] || reg_anchor[static_cast<size_t>(r)]) continue;
                        uint64_t rv = reg_val[static_cast<size_t>(r)];
                        if (rv == 0ULL || !protect_batch.count(rv)) {
                            rd = r;
                            if (rv == 0ULL) break;
                        }
                    }
                    if (rd < 0) {
                        for (int r = 0; r < max_regs; ++r) {
                            if (reg_active[static_cast<size_t>(r)] || reg_anchor[static_cast<size_t>(r)]) continue;
                            uint64_t rv = reg_val[static_cast<size_t>(r)];
                            if (!protect_this.count(rv)) {
                                rd = r;
                                break;
                            }
                        }
                    }
                }
                if (rd < 0) {
                    rd = evict_one_victim(protect_batch, false);
                    if (rd < 0) rd = evict_one_victim(protect_this, true);
                    if (rd < 0) return out;
                }

                prog.push_back(santa2026::Instruction{op_char(st.op), ra, rb, rd});

                uint64_t prev_v = reg_val[static_cast<size_t>(rd)];
                if (prev_v != 0ULL) {
                    auto it_prev = val_to_reg.find(prev_v);
                    if (it_prev != val_to_reg.end() && it_prev->second == rd) {
                        val_to_reg.erase(it_prev);
                    }
                }
                reg_val[static_cast<size_t>(rd)] = st.res;
                reg_uses[static_cast<size_t>(rd)] = 1;
                reg_last_round[static_cast<size_t>(rd)] = round;
                val_to_reg[st.res] = rd;

                bool is_t = (st.res == T);
                if (is_t && nr > 1) {
                    // Keep newly covered target as a live boundary anchor for -5..-10 bit delta probing!
                    if (count_protected() < k_live_cap) {
                        reg_anchor[static_cast<size_t>(rd)] = 1;
                    } else {
                        protect_batch.insert(st.res);
                        if (evict_one_victim(protect_batch, count_anchors() >= 4) >= 0) {
                            reg_anchor[static_cast<size_t>(rd)] = 1;
                        }
                    }
                } else {
                    bool batch_shared = (later_batch_inputs.count(st.res) > 0);
                    double lv = std::log2(std::max<double>(1.0, static_cast<double>(st.res)));
                    bool good_scale = (lv >= 2.0 && lv <= rp.max_bank_log2 + 5.0);
                    bool popular_future = (future_inter_pop.count(st.res) && future_inter_pop[st.res] >= 2);

                    int cur_p = count_protected();
                    if (cur_p < k_live_cap && (lv <= rp.max_bank_log2 + 12.0 || batch_shared || popular_future)) {
                        reg_active[static_cast<size_t>(rd)] = 1;
                    } else if (cur_p >= k_live_cap && (batch_shared ||
                               (refreshes_left > 0 && (popular_future || (good_scale && (rng() % 2ULL) == 0ULL))))) {
                        protect_batch.insert(st.res);
                        if (evict_one_victim(protect_batch, false) >= 0) {
                            reg_active[static_cast<size_t>(rd)] = 1;
                            if (!batch_shared) --refreshes_left;
                        }
                    }
                }
            }
            round_targets_emitted.insert(T);
        }

        // Remove covered targets from rem_targets (keeping ascending order)
        std::vector<uint64_t> next_rem;
        next_rem.reserve(rem_targets.size());
        for (uint64_t T : rem_targets) {
            if (!round_targets_emitted.count(T) && !val_to_reg.count(T)) {
                next_rem.push_back(T);
            }
        }
        rem_targets = std::move(next_rem);
    }

    // Exact backward dead-code elimination + mandatory full verification!
    prog = prune_dead_instructions(puzzle, prog);
    auto vr = santa2026::verify_program(puzzle, prog, true);
    if (vr.valid && vr.peak_live_regs <= puzzle.registers) {
        out.valid = true;
        out.length = vr.length;
        out.peak_live_regs = vr.peak_live_regs;
        out.program = std::move(prog);
    }
    return out;
}

}  // namespace gpu_synth
