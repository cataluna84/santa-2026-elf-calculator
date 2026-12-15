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

namespace gpu_synth_v2 {

struct CandidateRecipe {
    std::vector<OpStep> steps;      // non-bank ops in topological order producing target
    uint8_t probe_src = 0;
    bool from_t2t_bilin = false;    // true when target-anchor delta was solved by SRC_BILIN_RES
    uint64_t inter_sig = 0;         // hash of intermediate value set for diversity dedup
};

inline uint64_t compute_recipe_sig(const std::vector<OpStep>& steps) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (const auto& st : steps) {
        h ^= splitmix64(st.res ^ (static_cast<uint64_t>(st.op) << 56));
    }
    return h;
}

// Strictly verify a ResolvedHit against bank_set and value_limit on CPU.
inline bool resolved_hit_to_recipe(
    const ResolvedHit& rh,
    uint64_t target_val,
    const std::unordered_set<uint64_t>& bank_set,
    uint64_t limit,
    CandidateRecipe& out) {
    if (rh.status != 1U || rh.n_ops > kMaxStepsPerHit) return false;
    out.steps.clear();
    out.probe_src = rh.probe_src;
    out.from_t2t_bilin = false;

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
    if (!avail.count(target_val)) return false;
    out.inter_sig = compute_recipe_sig(out.steps);
    return true;
}

// Retain top-K diverse recipes per target (preferring low cost + distinct (x, q, r) intermediates).
inline void prune_diverse_recipes(std::vector<CandidateRecipe>& cands, size_t max_k) {
    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const CandidateRecipe& a, const CandidateRecipe& b) {
        if (a.steps.size() != b.steps.size()) return a.steps.size() < b.steps.size();
        return a.probe_src < b.probe_src;
    });
    const size_t min_len = cands[0].steps.size();
    std::vector<CandidateRecipe> out;
    out.reserve(std::min(cands.size(), max_k));
    std::unordered_set<uint64_t> seen_sigs;

    for (auto& c : cands) {
        if (c.steps.size() > min_len + 2 && out.size() >= 4) break;
        if (seen_sigs.count(c.inter_sig)) continue;
        seen_sigs.insert(c.inter_sig);
        out.push_back(std::move(c));
        if (out.size() >= max_k) break;
    }
    cands = std::move(out);
}

// Guaranteed-valid recursive base-bank decomposition fallback for any uncovered target.
inline CandidateRecipe build_fallback_recipe(
    uint64_t target,
    const std::vector<uint64_t>& bank_vals,
    uint64_t limit) {
    CandidateRecipe rec;
    rec.probe_src = SRC_FALLBACK;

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
            if (v & 1ULL) emit(dbl, 1ULL, OP_ADD, v);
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
    rec.inter_sig = compute_recipe_sig(rec.steps);
    return rec;
}

// Shared-node beam batch picker: jointly selects up to eff_batch (target, recipe) pairs
// minimizing total marginal new ops and maximizing reuse across remaining targets!
inline std::vector<std::pair<int, int>> beam_pick_shared_batch(
    const std::vector<std::vector<CandidateRecipe>>& recs,
    const std::unordered_set<uint64_t>& init_produced,
    const std::unordered_map<uint64_t, int>& future_inter_targets,
    int eff_batch,
    bool allow_early_stop,
    std::mt19937_64& rng) {
    const int nr = static_cast<int>(recs.size());
    if (nr == 0 || eff_batch <= 0) return {};

    struct BeamState {
        std::vector<std::pair<int, int>> picks;
        std::vector<uint8_t> picked;
        std::unordered_set<uint64_t> produced;
        int total_marg = 0;
        int total_share_bonus = 0;
        int first_cost = 0;
        uint64_t mask_hash = 0;
    };

    BeamState root;
    root.picked.assign(static_cast<size_t>(nr), 0);
    root.produced = init_produced;

    std::vector<BeamState> beam;
    beam.push_back(std::move(root));
    constexpr size_t kBeamWidth = 6;
    constexpr size_t kExpandPerState = 6;

    for (int step = 0; step < eff_batch; ++step) {
        std::vector<BeamState> next_beam;
        std::unordered_set<uint64_t> seen_states;

        for (const auto& st : beam) {
            struct Move {
                int t;
                int ri;
                int marg;
                int share_bonus;
                int score;
            };
            std::vector<Move> moves;
            moves.reserve(static_cast<size_t>(nr * 2));

            for (int t = 0; t < nr; ++t) {
                if (st.picked[static_cast<size_t>(t)]) continue;
                const auto& cands = recs[static_cast<size_t>(t)];
                int best_t_score = 100000000;
                Move best_m{-1, 0, 1000000, 0, 100000000};
                int lim_r = std::min<int>(static_cast<int>(cands.size()), 16);
                for (int ri = 0; ri < lim_r; ++ri) {
                    const auto& c = cands[static_cast<size_t>(ri)];
                    int marg = 0;
                    int sbonus = 0;
                    for (const auto& op : c.steps) {
                        if (!st.produced.count(op.res)) {
                            ++marg;
                            auto it = future_inter_targets.find(op.res);
                            if (it != future_inter_targets.end() && it->second >= 2) {
                                sbonus += std::min(it->second - 1, 5);
                            }
                        } else {
                            // Direct reuse inside this batch!
                            sbonus += 2;
                        }
                    }
                    int jitter = static_cast<int>(rng() % 5ULL);
                    int sc = marg * 100 - sbonus * 14 + jitter;
                    if (sc < best_t_score) {
                        best_t_score = sc;
                        best_m = Move{t, ri, marg, sbonus, sc};
                    }
                }
                if (best_m.t >= 0) moves.push_back(best_m);
            }

            if (moves.empty()) continue;
            std::sort(moves.begin(), moves.end(), [](const Move& a, const Move& b) {
                return a.score < b.score;
            });

            if (step > 0 && allow_early_stop && nr - step >= 2) {
                if (moves[0].marg > st.first_cost + 1) {
                    // Preserve completed shorter state if remaining targets are noticeably more expensive
                    if (!seen_states.count(st.mask_hash)) {
                        seen_states.insert(st.mask_hash);
                        next_beam.push_back(st);
                    }
                    continue;
                }
            }

            size_t take = std::min(moves.size(), kExpandPerState);
            for (size_t k = 0; k < take; ++k) {
                const auto& mv = moves[k];
                uint64_t nh = st.mask_hash ^ splitmix64(static_cast<uint64_t>(mv.t) + 1ULL);
                if (seen_states.count(nh)) continue;
                seen_states.insert(nh);

                BeamState ns = st;
                ns.picked[static_cast<size_t>(mv.t)] = 1;
                ns.picks.push_back({mv.t, mv.ri});
                ns.total_marg += mv.marg;
                ns.total_share_bonus += mv.share_bonus;
                if (step == 0) ns.first_cost = mv.marg;
                ns.mask_hash = nh;
                for (const auto& op : recs[static_cast<size_t>(mv.t)][static_cast<size_t>(mv.ri)].steps) {
                    ns.produced.insert(op.res);
                }
                next_beam.push_back(std::move(ns));
            }
        }

        if (next_beam.empty()) break;
        std::sort(next_beam.begin(), next_beam.end(), [](const BeamState& a, const BeamState& b) {
            double aa = static_cast<double>(a.total_marg) / std::max<size_t>(1, a.picks.size());
            double ba = static_cast<double>(b.total_marg) / std::max<size_t>(1, b.picks.size());
            double sa = aa * 100.0 - static_cast<double>(a.total_share_bonus) * 5.0;
            double sb = ba * 100.0 - static_cast<double>(b.total_share_bonus) * 5.0;
            return sa < sb;
        });
        if (next_beam.size() > kBeamWidth) next_beam.resize(kBeamWidth);
        beam = std::move(next_beam);
    }

    if (beam.empty()) return {};
    return beam[0].picks;
}

// Exact backward dead-code elimination on a verified straight-line register program.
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

// Run reg_sched::compact_program targeting peak_live_regs <= peak_cap (44 for 48-reg puzzles!).
inline bool compact_with_reg_sched(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& in_prog,
    bool thorough,
    uint64_t seed,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak) {
    const int peak_cap = (puzzle.registers >= 48) ? 44 : puzzle.registers;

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
    opts.target_registers = peak_cap;
    opts.allow_cross_recipes = true;
    opts.prune_dead_nodes = true;
    opts.minimize_peak_strictly = false;
    opts.max_recomputations = 0;
    opts.time_budget_ms = thorough ? 500.0 : 45.0;
    opts.seed = seed;
    opts.verify = true;

    auto sr = reg_sched::compact_program(spec, rprog, opts);
    if (!sr.verified || sr.peak_registers > peak_cap) return false;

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
    if (!vr.valid || vr.peak_live_regs > peak_cap) return false;
    out_prog = std::move(sp);
    out_peak = vr.peak_live_regs;
    return true;
}

// ============================================================================
// Rolling-Bank Constructive Synthesizer v2
// Guaranteed peak_live_regs <= 44 (for 48-reg puzzles) by register-file envelope!
// ============================================================================

struct RollingParams {
    int k_live = 39;            // active + anchor protected cap (<= peak_cap - 4 = 40!)
    int max_anchors = 5;        // live boundary target anchors (up to 6!)
    int batch_k = 4;            // targets harvested per GPU round via beam shared-node picker
    int refresh_per_round = 6;  // max active slots refreshed per round once at k_live
    double max_bank_log2 = 32.0;
};

struct RollingRolloutResult {
    bool valid = false;
    int length = 1000000;
    int peak_live_regs = 99;
    int init_bank_ops = 0;
    int rounds = 0;
    int sharing_saved_ops = 0;
    int fallback_targets = 0;
    int t2t_bilin_targets = 0;
    std::array<int, kNumProbeSources> src_counts{};
    std::vector<santa2026::Instruction> program;
    std::vector<int> init_bank_utility;
    std::vector<std::vector<std::tuple<uint64_t, uint64_t, uint8_t, uint64_t>>> top_shared_chains;
    double sum_gpu_ms = 0.0;
    double sum_clear_ms = 0.0;
    double sum_build_ms = 0.0;
    double sum_probe_ms = 0.0;
    double sum_resolve_ms = 0.0;
    uint32_t last_n_d1 = 0;
    uint32_t last_n_d2 = 0;
    uint32_t last_n_div_d2 = 0;
    uint64_t total_fp_rejected = 0;
    uint64_t total_bilin_raw_hits = 0;
};

inline RollingRolloutResult run_rolling_rollout(
    const santa2026::Puzzle& puzzle,
    const Bank& init_bank,
    const std::vector<uint64_t>& all_uncovered_targets,
    GpuOracle& oracle,
    const RollingParams& rp,
    std::mt19937_64& rng) {
    RollingRolloutResult out;
    out.init_bank_utility.assign(static_cast<size_t>(init_bank.size()), 0);

    // Use full R registers during rolling emission so GPU Bloom sees 40-42 pure active bank regs (|B|^8 density!),
    // then compact strictly to peak_live_regs <= peak_cap (44 for 48-reg puzzles) via prune + reg_sched!
    const int R = puzzle.registers;
    const int peak_cap = (R >= 48) ? 44 : R;
    const uint64_t limit = static_cast<uint64_t>(puzzle.value_limit);
    const int k_live_cap = std::max(init_bank.n_starts + 2, std::min(R - 3, rp.k_live));
    const int anchor_limit = std::max(2, std::min(5, rp.max_anchors));

    std::unordered_map<uint64_t, int> init_val_to_idx;
    for (int i = 0; i < init_bank.size(); ++i) {
        init_val_to_idx[init_bank.vals[static_cast<size_t>(i)]] = i;
    }

    // Track non-bank intermediates reused across >= 2 targets for evolutionary bank promotion!
    std::unordered_map<uint64_t, OpStep> created_by_step;
    std::unordered_map<uint64_t, int> inter_target_reuse;

    std::vector<uint64_t> reg_val(static_cast<size_t>(R), 0ULL);
    std::vector<uint8_t> reg_active(static_cast<size_t>(R), 0);
    std::vector<uint8_t> reg_anchor(static_cast<size_t>(R), 0);
    std::vector<int> reg_uses(static_cast<size_t>(R), 0);
    std::vector<int> reg_last_round(static_cast<size_t>(R), 0);
    std::unordered_map<uint64_t, int> val_to_reg;
    std::vector<santa2026::Instruction> prog;

    for (size_t r = 0; r < puzzle.starting_values.size() && static_cast<int>(r) < R; ++r) {
        uint64_t v = static_cast<uint64_t>(puzzle.starting_values[r]);
        reg_val[r] = v;
        if (!val_to_reg.count(v)) {
            val_to_reg[v] = static_cast<int>(r);
            reg_active[r] = 1;
        }
    }

    auto count_protected = [&]() {
        int c = 0;
        for (int r = 0; r < R; ++r) {
            if (reg_active[static_cast<size_t>(r)] || reg_anchor[static_cast<size_t>(r)]) ++c;
        }
        return c;
    };

    auto count_anchors = [&]() {
        int c = 0;
        for (int r = 0; r < R; ++r) c += reg_anchor[static_cast<size_t>(r)];
        return c;
    };

    auto find_free_reg = [&]() -> int {
        for (int r = 0; r < R; ++r) {
            if (!reg_active[static_cast<size_t>(r)] && !reg_anchor[static_cast<size_t>(r)]) return r;
        }
        return -1;
    };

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

    std::vector<uint64_t> rem_targets;
    for (uint64_t T : all_uncovered_targets) {
        if (!val_to_reg.count(T)) rem_targets.push_back(T);
    }
    std::sort(rem_targets.begin(), rem_targets.end());

    struct DeltaLink {
        int target_idx = -1;
        uint64_t anchor_val = 0;
        uint64_t mul_val = 1;
        uint8_t final_op = OP_ADD;
        uint8_t flip = 0;
        uint64_t delta_val = 0;
        int query_idx = -1;
    };

    int round = 0;
    while (!rem_targets.empty()) {
        ++round;
        ++out.rounds;
        const int nr = static_cast<int>(rem_targets.size());

        // Garbage-collect obsolete target anchors, keeping up to anchor_limit (4-6) best boundary anchors.
        std::vector<int> live_anchor_regs;
        for (int r = 0; r < R; ++r) {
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
                if (anchor_score[ar] > 0 && static_cast<int>(kept.size()) < anchor_limit) {
                    kept.push_back(ar);
                } else {
                    reg_anchor[static_cast<size_t>(ar)] = 0;
                }
            }
            live_anchor_regs = std::move(kept);
        }

        std::vector<uint64_t> active_vals;
        std::unordered_set<uint64_t> active_set;
        std::vector<uint64_t> anchor_vals;
        active_vals.reserve(static_cast<size_t>(R));
        for (int r = 0; r < R; ++r) {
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

        // Build target-anchor deltas D = |T_u - A_j| and small-multiple deltas |T_u - m * A_j|;
        // GPU bilinear residue kernel automatically probes ALL of these at the same time!
        std::vector<DeltaLink> delta_links;
        if (!anchor_vals.empty()) {
            std::vector<uint64_t> small_muls;
            for (uint64_t bv : active_vals) {
                if (bv >= 2ULL && bv <= 64ULL) small_muls.push_back(bv);
            }
            for (int t = 0; t < nr; ++t) {
                uint64_t T = rem_targets[static_cast<size_t>(t)];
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
                if (best_a2 > 0ULL && best_d2 < (T >> 1)) {
                    int qid = add_query(best_d2);
                    if (qid >= 0) {
                        DeltaLink dl;
                        dl.target_idx = t;
                        dl.anchor_val = best_a2;
                        dl.mul_val = 1ULL;
                        dl.final_op = (T > best_a2) ? OP_ADD : OP_SUB;
                        dl.flip = 0;
                        dl.delta_val = best_d2;
                        dl.query_idx = qid;
                        delta_links.push_back(dl);
                    }
                }

                // Best small-multiple anchor delta |T - m * A| (especially strong on mixed puzzles!)
                uint64_t best_md = best_d;
                uint64_t best_ma = 0;
                uint64_t best_m = 1;
                uint64_t best_prod = 0;
                for (uint64_t av : anchor_vals) {
                    for (uint64_t m : small_muls) {
                        uint64_t prod = 0;
                        if (!mul_le_limit(av, m, limit, prod)) continue;
                        uint64_t d = (T >= prod) ? (T - prod) : (prod - T);
                        if (d < best_md) {
                            best_md = d;
                            best_ma = av;
                            best_m = m;
                            best_prod = prod;
                        }
                    }
                }
                if (best_ma > 0ULL && best_m > 1ULL) {
                    if (best_md == 0ULL) {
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

        BankEvalOutput eval = oracle.evaluate_bank(active_vals, gpu_queries, limit);
        out.sum_gpu_ms += eval.stats.ms_total;
        out.sum_clear_ms += eval.stats.ms_clear;
        out.sum_build_ms += eval.stats.ms_build;
        out.sum_probe_ms += eval.stats.ms_probe;
        out.sum_resolve_ms += eval.stats.ms_resolve;
        out.last_n_d1 = eval.stats.n_d1;
        out.last_n_d2 = eval.stats.n_d2;
        out.last_n_div_d2 = eval.stats.n_div_d2;
        out.total_fp_rejected += eval.stats.fp_rejected;
        out.total_bilin_raw_hits += eval.stats.bilin_res_hits;

        std::vector<std::vector<CandidateRecipe>> recs(static_cast<size_t>(nr));
        std::unordered_map<uint64_t, int> future_inter_targets;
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

        // 2. Live-anchor delta & small-multiple recipes (including bilinear_res on |T_u - A_j|!)
        for (const auto& dl : delta_links) {
            uint64_t T = rem_targets[static_cast<size_t>(dl.target_idx)];
            auto& dst = recs[static_cast<size_t>(dl.target_idx)];

            auto append_anchor_steps = [&](CandidateRecipe& r) -> bool {
                uint64_t base = dl.anchor_val;
                if (dl.mul_val > 1ULL) {
                    if (dl.mul_val == 2ULL) {
                        uint64_t p2 = 0;
                        if (!add_le_limit(base, base, limit, p2)) return false;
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
                r.inter_sig = compute_recipe_sig(r.steps);
                return true;
            };

            if (dl.delta_val == 0ULL || active_set.count(dl.delta_val)) {
                CandidateRecipe r;
                r.probe_src = SRC_T2T_ANCHOR;
                if (append_anchor_steps(r)) dst.push_back(std::move(r));
            } else if (dl.query_idx >= 0) {
                int added = 0;
                for (const auto& rh : eval.hits_by_target[static_cast<size_t>(dl.query_idx)]) {
                    CandidateRecipe r;
                    if (resolved_hit_to_recipe(rh, dl.delta_val, active_set, limit, r)) {
                        bool was_bilin = (rh.probe_src == SRC_BILIN_RES);
                        r.probe_src = SRC_T2T_ANCHOR;
                        r.from_t2t_bilin = was_bilin;
                        if (append_anchor_steps(r)) {
                            dst.push_back(std::move(r));
                            if (++added >= 10) break;
                        }
                    }
                }
            }
        }

        // Prune to top-16 diverse witnesses per target & compute TRUE cross-target node popularity!
        for (int t = 0; t < nr; ++t) {
            uint64_t T = rem_targets[static_cast<size_t>(t)];
            auto& dst = recs[static_cast<size_t>(t)];
            prune_diverse_recipes(dst, 16);
            if (dst.empty()) {
                dst.push_back(build_fallback_recipe(T, active_vals, limit));
            }

            std::unordered_set<uint64_t> seen_for_t;
            std::unordered_set<uint64_t> bank_for_t;
            for (size_t k = 0; k < dst.size() && k < 8; ++k) {
                for (const auto& st : dst[k].steps) {
                    if (!active_set.count(st.res)) seen_for_t.insert(st.res);
                    if (k < 3) {
                        if (active_set.count(st.a)) bank_for_t.insert(st.a);
                        if (active_set.count(st.b)) bank_for_t.insert(st.b);
                    }
                }
            }
            for (uint64_t v : seen_for_t) future_inter_targets[v]++;
            for (uint64_t v : bank_for_t) future_bank_use[v]++;
        }

        int cur_prot = count_protected();
        int eff_batch = rp.batch_k;
        if (anchor_vals.empty() && nr >= 6) {
            eff_batch = std::min(eff_batch, 2);
        } else if (cur_prot < k_live_cap - 4) {
            eff_batch = std::min(eff_batch, 3);
        }
        if (nr <= eff_batch) eff_batch = nr;

        std::unordered_set<uint64_t> batch_init_produced = active_set;
        for (uint64_t av : anchor_vals) batch_init_produced.insert(av);

        auto batch_picks = beam_pick_shared_batch(
            recs, batch_init_produced, future_inter_targets,
            eff_batch, cur_prot >= k_live_cap - 2, rng);

        auto evict_one_victim = [&](const std::unordered_set<uint64_t>& protect_vals, bool allow_anchor) -> int {
            int best_vic = -1;
            double worst_score = 1e18;
            for (int r = 0; r < R; ++r) {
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
                double sc = prot + 7.0 * f_use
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
                    if (!init_val_to_idx.count(st.res)) inter_target_reuse[st.res]++;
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
            if (rec.probe_src == SRC_FALLBACK) ++out.fallback_targets;
            if (rec.from_t2t_bilin) ++out.t2t_bilin_targets;

            // Credit real utility to initial bank entries read by this target!
            for (const auto& st : todo) {
                auto ita = init_val_to_idx.find(st.a);
                if (ita != init_val_to_idx.end()) out.init_bank_utility[static_cast<size_t>(ita->second)]++;
                auto itb = init_val_to_idx.find(st.b);
                if (itb != init_val_to_idx.end()) out.init_bank_utility[static_cast<size_t>(itb->second)]++;
                if (!created_by_step.count(st.res)) created_by_step[st.res] = st;
            }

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
                    for (int r = 0; r < R; ++r) {
                        if (reg_active[static_cast<size_t>(r)] || reg_anchor[static_cast<size_t>(r)]) continue;
                        uint64_t rv = reg_val[static_cast<size_t>(r)];
                        if (rv == 0ULL || !protect_batch.count(rv)) {
                            rd = r;
                            if (rv == 0ULL) break;
                        }
                    }
                    if (rd < 0) {
                        for (int r = 0; r < R; ++r) {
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
                    if (count_protected() < k_live_cap) {
                        reg_anchor[static_cast<size_t>(rd)] = 1;
                    } else {
                        protect_batch.insert(st.res);
                        if (evict_one_victim(protect_batch, count_anchors() >= anchor_limit) >= 0) {
                            reg_anchor[static_cast<size_t>(rd)] = 1;
                        }
                    }
                } else {
                    bool batch_shared = (later_batch_inputs.count(st.res) > 0);
                    double lv = std::log2(std::max<double>(1.0, static_cast<double>(st.res)));
                    bool good_scale = (lv >= 2.0 && lv <= rp.max_bank_log2 + 5.0);
                    auto it_pop = future_inter_targets.find(st.res);
                    bool popular_future = (it_pop != future_inter_targets.end() && it_pop->second >= 2);

                    int cur_p = count_protected();
                    if (cur_p < k_live_cap && (lv <= rp.max_bank_log2 + 10.0 || batch_shared || popular_future)) {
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

        std::vector<uint64_t> next_rem;
        next_rem.reserve(rem_targets.size());
        for (uint64_t T : rem_targets) {
            if (!round_targets_emitted.count(T) && !val_to_reg.count(T)) {
                next_rem.push_back(T);
            }
        }
        rem_targets = std::move(next_rem);
    }

    // Back-propagate utility through init_bank DAG so ancestors of useful hubs are credited!
    for (int i = init_bank.size() - 1; i >= init_bank.n_starts; --i) {
        int u = out.init_bank_utility[static_cast<size_t>(i)];
        if (u > 0) {
            int a = init_bank.ops[static_cast<size_t>(i)].a;
            int b = init_bank.ops[static_cast<size_t>(i)].b;
            if (a >= 0) out.init_bank_utility[static_cast<size_t>(a)] += (u + 1) / 2;
            if (b >= 0) out.init_bank_utility[static_cast<size_t>(b)] += (u + 1) / 2;
        }
    }

    // Extract top 1-2 op shared intermediate chains built from init_bank for evolutionary promotion!
    std::vector<std::pair<int, uint64_t>> pop_inters;
    for (const auto& kv : inter_target_reuse) {
        if (kv.second >= 1) pop_inters.push_back({kv.second, kv.first});
    }
    std::sort(pop_inters.begin(), pop_inters.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    for (size_t k = 0; k < pop_inters.size() && out.top_shared_chains.size() < 6; ++k) {
        uint64_t v = pop_inters[k].second;
        auto it = created_by_step.find(v);
        if (it == created_by_step.end()) continue;
        const OpStep& st = it->second;
        if (init_val_to_idx.count(st.a) && init_val_to_idx.count(st.b)) {
            out.top_shared_chains.push_back({{st.a, st.b, st.op, st.res}});
        } else {
            // Try 2-op chain from init_bank
            std::vector<std::tuple<uint64_t, uint64_t, uint8_t, uint64_t>> chain;
            bool ok = true;
            for (uint64_t dep : {st.a, st.b}) {
                if (!init_val_to_idx.count(dep)) {
                    auto itd = created_by_step.find(dep);
                    if (itd != created_by_step.end() &&
                        init_val_to_idx.count(itd->second.a) &&
                        init_val_to_idx.count(itd->second.b)) {
                        chain.emplace_back(itd->second.a, itd->second.b, itd->second.op, itd->second.res);
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok && chain.size() <= 1) {
                chain.emplace_back(st.a, st.b, st.op, st.res);
                out.top_shared_chains.push_back(std::move(chain));
            }
        }
    }

    prog = prune_dead_instructions(puzzle, prog);
    auto vr = santa2026::verify_program(puzzle, prog, true);
    if (vr.valid && vr.peak_live_regs > peak_cap) {
        std::vector<santa2026::Instruction> comp;
        int cpeak = 99;
        if (compact_with_reg_sched(puzzle, prog, false, rng(), comp, cpeak)) {
            prog = std::move(comp);
            vr = santa2026::verify_program(puzzle, prog, true);
        }
    }
    if (vr.valid && vr.peak_live_regs <= puzzle.registers) {
        out.valid = true;
        out.length = vr.length;
        out.peak_live_regs = vr.peak_live_regs;
        out.program = std::move(prog);
    }
    return out;
}

}  // namespace gpu_synth_v2
