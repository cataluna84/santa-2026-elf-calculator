#pragma once

// Mode 2: Cold-Start Rolling-Pool Horner Synthesizer (no --init-csv).
//
// Maintains a 43-register variable-radix multiplier+residue pool P
// (~22 regs in 1..17b, ~14 regs in 18..32b, ~7 regs in 33..64b) directly on the
// 48-register hardware file (leaving >= 5 scratch registers so every Horner chain
// executes with guaranteed <= 48 registers!), emits the cheapest remaining target
// greedily via Multi-Stage Backward Horner MITM (B1..B5 intersect F0..F3), runs
// multiple diverse restarts, and finishes with Mode 1 Warm Horner polish.

#include "arith.hpp"
#include "backward_horner.hpp"
#include "forward_oracle.hpp"
#include "horner_warm.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <random>
#include <vector>

namespace horner_mitm {

struct ColdOptions {
    double time_budget_sec = 30.0;
    uint64_t seed = 42;
    uint32_t f3_log2_blocks = 19;  // 8 MiB fast bloom for rolling iterations
    int f3_threads = 1;
    double polish_fraction = 0.35; // fraction of budget reserved for Mode 1 self-polish
    bool quiet = true;
};

struct ColdStats {
    bool valid = false;
    int pre_polish_ops = 0;
    int best_ops = 0;
    int best_peak = 0;
    int restarts = 0;
    int bank_ops = 0;
    int horner_hits = 0;
    int f3_hits = 0;
    int fallback_hits = 0;
    int polish_ops_saved = 0;
    double elapsed_sec = 0.0;
    std::vector<reg_sched::Instruction> best_program;
    std::string error;
};

namespace cold_detail {

// Live 48-register hardware machine maintaining a rolling <= 43-reg pool P + >= 5 scratch regs.
struct RollingMachine {
    int num_regs = 48;
    int pool_cap = 43;
    uint64_t limit = 0;

    std::array<uint64_t, 64> reg_val{};
    std::array<uint8_t, 64> reg_def{};
    std::array<uint8_t, 64> reg_in_pool{};
    std::array<int, 64> reg_age{};
    int tick = 0;

    std::vector<reg_sched::Instruction> prog;

    void init(const reg_sched::PuzzleSpec& spec) {
        num_regs = spec.num_registers;
        pool_cap = std::max(4, num_regs - 5);
        limit = spec.value_limit;
        reg_val.fill(0);
        reg_def.fill(0);
        reg_in_pool.fill(0);
        reg_age.fill(0);
        tick = 0;
        prog.clear();

        for (std::size_t i = 0; i < spec.starting_values.size(); ++i) {
            reg_val[i] = spec.starting_values[i];
            reg_def[i] = 1;
            reg_in_pool[i] = 1;
            reg_age[i] = ++tick;
        }
    }

    int find_reg_with_val(uint64_t v) const noexcept {
        for (int r = 0; r < num_regs; ++r) {
            if (reg_def[static_cast<std::size_t>(r)] && reg_in_pool[static_cast<std::size_t>(r)] &&
                reg_val[static_cast<std::size_t>(r)] == v) {
                return r;
            }
        }
        for (int r = 0; r < num_regs; ++r) {
            if (reg_def[static_cast<std::size_t>(r)] && reg_val[static_cast<std::size_t>(r)] == v) {
                return r;
            }
        }
        return -1;
    }

    std::vector<uint64_t> pool_values() const {
        std::vector<uint64_t> out;
        out.reserve(static_cast<std::size_t>(pool_cap));
        for (int r = 0; r < num_regs; ++r) {
            if (reg_def[static_cast<std::size_t>(r)] && reg_in_pool[static_cast<std::size_t>(r)]) {
                out.push_back(reg_val[static_cast<std::size_t>(r)]);
            }
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    int pool_count() const noexcept {
        int c = 0;
        for (int r = 0; r < num_regs; ++r) {
            if (reg_def[static_cast<std::size_t>(r)] && reg_in_pool[static_cast<std::size_t>(r)]) ++c;
        }
        return c;
    }

    // Pick a register to evict from the pool to maintain balanced variable-radix Horner bands
    // (~51% in 1..17b, ~33% in 18..32b, ~16% in 33..64b).
    int pick_pool_victim(const std::vector<uint64_t>& protect_vals) const {
        auto is_protected = [&](uint64_t v) -> bool {
            for (uint64_t pv : protect_vals) {
                if (pv == v) return true;
            }
            return false;
        };

        int q_low = std::max(2, (pool_cap * 51) / 100);
        int q_mid = std::max(1, (pool_cap * 33) / 100);
        int q_hi = std::max(1, pool_cap - q_low - q_mid);

        int c_low = 0, c_mid = 0, c_hi = 0;
        std::array<int, 65> bl_cnt{};
        for (int r = 0; r < num_regs; ++r) {
            if (!reg_def[static_cast<std::size_t>(r)] || !reg_in_pool[static_cast<std::size_t>(r)]) continue;
            int bl = bit_len(reg_val[static_cast<std::size_t>(r)]);
            if (bl >= 0 && bl <= 64) ++bl_cnt[static_cast<std::size_t>(bl)];
            if (bl <= 17) ++c_low;
            else if (bl <= 32) ++c_mid;
            else ++c_hi;
        }

        // First evict any duplicate value in the pool
        for (int r = 0; r < num_regs; ++r) {
            if (!reg_def[static_cast<std::size_t>(r)] || !reg_in_pool[static_cast<std::size_t>(r)]) continue;
            for (int r2 = r + 1; r2 < num_regs; ++r2) {
                if (reg_def[static_cast<std::size_t>(r2)] && reg_in_pool[static_cast<std::size_t>(r2)] &&
                    reg_val[static_cast<std::size_t>(r2)] == reg_val[static_cast<std::size_t>(r)]) {
                    return r2;
                }
            }
        }

        // Target whichever band is most over quota
        int target_band = 0;
        int over_low = c_low - q_low;
        int over_mid = c_mid - q_mid;
        int over_hi = c_hi - q_hi;
        if (over_hi >= over_mid && over_hi >= over_low) target_band = 2;
        else if (over_mid >= over_low) target_band = 1;
        else target_band = 0;

        int best_r = -1;
        double best_evict_score = -1e18;

        for (int pass = 0; pass < 2 && best_r < 0; ++pass) {
            for (int r = 0; r < num_regs; ++r) {
                if (!reg_def[static_cast<std::size_t>(r)] || !reg_in_pool[static_cast<std::size_t>(r)]) continue;
                uint64_t v = reg_val[static_cast<std::size_t>(r)];
                if (pass == 0 && (v == 1ULL || is_protected(v))) continue;
                int bl = bit_len(v);
                int band = (bl <= 17) ? 0 : ((bl <= 32) ? 1 : 2);
                double sc = 0.0;
                if (band == target_band) sc += 100.0;
                // Prefer evicting crowded bit-lengths
                if (bl >= 0 && bl <= 64) sc += 15.0 * static_cast<double>(bl_cnt[static_cast<std::size_t>(bl)] - 1);
                // Prefer evicting older entries slightly
                sc += 0.05 * static_cast<double>(tick - reg_age[static_cast<std::size_t>(r)]);
                if (sc > best_evict_score) {
                    best_evict_score = sc;
                    best_r = r;
                }
            }
        }
        return best_r;
    }

    void trim_pool(const std::vector<uint64_t>& protect_vals) {
        while (pool_count() > pool_cap) {
            int vr = pick_pool_victim(protect_vals);
            if (vr < 0) break;
            reg_in_pool[static_cast<std::size_t>(vr)] = 0;
        }
    }

    // Emit a single step (val = a op b) into a free scratch register (or evict a non-needed pool reg)
    // and optionally promote the result into the pool.
    bool emit_step(const RecipeStep& st, const std::vector<uint64_t>& needed_later, bool promote_to_pool) {
        int ex = find_reg_with_val(st.val);
        if (ex >= 0) {
            if (promote_to_pool) {
                reg_in_pool[static_cast<std::size_t>(ex)] = 1;
                reg_age[static_cast<std::size_t>(ex)] = ++tick;
            }
            return true;
        }

        int ra = find_reg_with_val(st.a);
        int rb = find_reg_with_val(st.b);
        if (ra < 0 || rb < 0) return false;

        uint64_t chk = 0;
        if (!eval_op(st.op, reg_val[static_cast<std::size_t>(ra)],
                     reg_val[static_cast<std::size_t>(rb)], limit, chk) ||
            chk != st.val) {
            return false;
        }

        auto is_needed = [&](uint64_t v) -> bool {
            for (uint64_t nv : needed_later) {
                if (nv == v) return true;
            }
            return false;
        };

        // Pick destination register rd:
        // 1. Undefined register
        // 2. Non-pool register whose value is not needed later
        // 3. Evict a pool victim not needed later
        int rd = -1;
        for (int r = 0; r < num_regs; ++r) {
            if (!reg_def[static_cast<std::size_t>(r)]) {
                rd = r;
                break;
            }
        }
        if (rd < 0) {
            for (int r = 0; r < num_regs; ++r) {
                if (!reg_in_pool[static_cast<std::size_t>(r)] &&
                    !is_needed(reg_val[static_cast<std::size_t>(r)])) {
                    rd = r;
                    break;
                }
            }
        }
        if (rd < 0) {
            rd = pick_pool_victim(needed_later);
        }
        if (rd < 0) return false;

        prog.push_back(reg_sched::Instruction{
            st.op, static_cast<uint8_t>(ra), static_cast<uint8_t>(rb), static_cast<uint8_t>(rd)
        });
        reg_val[static_cast<std::size_t>(rd)] = st.val;
        reg_def[static_cast<std::size_t>(rd)] = 1;
        reg_in_pool[static_cast<std::size_t>(rd)] = promote_to_pool ? 1 : 0;
        reg_age[static_cast<std::size_t>(rd)] = ++tick;
        return true;
    }

    // Emit an entire verified Horner chain on the rolling hardware register file,
    // promoting useful intermediates into P and trimming back to <= pool_cap.
    bool emit_chain(const std::vector<RecipeStep>& chain, bool promote_intermediates) {
        const int m = static_cast<int>(chain.size());
        std::vector<uint64_t> needed;
        needed.reserve(16);

        for (int s = 0; s < m; ++s) {
            needed.clear();
            for (int k = s + 1; k < m; ++k) {
                needed.push_back(chain[static_cast<std::size_t>(k)].a);
                needed.push_back(chain[static_cast<std::size_t>(k)].b);
            }
            bool keep = promote_intermediates;
            if (!emit_step(chain[static_cast<std::size_t>(s)], needed, keep)) {
                return false;
            }
        }
        trim_pool({});
        return true;
    }
};

// Target-guided variable-radix Horner bootstrap bank (populates 1..17b radices+residues and 18..32b mid-band).
inline int build_horner_bootstrap(
    const PuzzleRecord& pz,
    RollingMachine& mach,
    int bank_ops,
    std::mt19937_64& rng) {
    int emitted = 0;
    const uint64_t limit = pz.spec.value_limit;

    // Sample up to 12 targets for resonance scoring
    std::vector<uint64_t> sample_t = pz.spec.targets;
    if (sample_t.size() > 12) {
        std::shuffle(sample_t.begin(), sample_t.end(), rng);
        sample_t.resize(12);
    }

    FlatU64Map<uint8_t> target_set;
    target_set.reserve(pz.spec.targets.size() + 8);
    for (uint64_t t : pz.spec.targets) target_set.emplace_if_absent(t, 1);

    // Ensure 1 is in pool if not already present (costs 1 op: s0 / s0)
    if (mach.find_reg_with_val(1ULL) < 0 && !pz.spec.starting_values.empty()) {
        uint64_t s0 = pz.spec.starting_values[0];
        if (mach.emit_step(RecipeStep{1ULL, s0, s0, Op::Div}, {}, true)) {
            ++emitted;
        }
    }

    // Target bit-length profile we want to populate during bootstrap
    const int target_max_b = std::max(16, pz.max_target_bits);

    for (int step = 0; step < bank_ops; ++step) {
        std::vector<uint64_t> P = mach.pool_values();
        if (P.empty()) break;

        FlatU64Map<uint8_t> in_p;
        in_p.reserve(P.size() * 2 + 16);
        std::array<int, 65> bl_cnt{};
        int c_low = 0, c_mid = 0;
        for (uint64_t v : P) {
            in_p.emplace_if_absent(v, 1);
            int bl = bit_len(v);
            if (bl >= 0 && bl <= 64) ++bl_cnt[static_cast<std::size_t>(bl)];
            if (bl <= 17) ++c_low;
            else if (bl <= 32) ++c_mid;
        }

        // Phase schedule: first populate [2..17b], then mix in [18..32b]
        const bool prefer_low = (c_low < 16) || (step < (bank_ops * 2) / 3 && c_low < 22);
        const bool prefer_mid = (!prefer_low && c_mid < 10 && target_max_b >= 36);
        const uint64_t step_salt = rng();

        bool found_best = false;
        double best_score = -1e18;
        RecipeStep best_step;

        auto consider = [&](uint64_t v, uint64_t a, uint64_t b, Op op) {
            if (v == 0 || v > limit || in_p.contains(v)) return;
            int bl = bit_len(v);
            double sc = 0.0;

            if (target_set.contains(v)) sc += 500.0;

            // Strongly reward filling missing bit-lengths in [2..17] (radices & residues!)
            if (bl >= 2 && bl <= 17) {
                sc += prefer_low ? 30.0 : 12.0;
                if (bl_cnt[static_cast<std::size_t>(bl)] == 0) sc += 28.0;
                else if (bl_cnt[static_cast<std::size_t>(bl)] == 1) sc += 10.0;
                // Extra bonus for 13..17b Horner radix sweet spot
                if (bl >= 13 && bl <= 17) sc += 14.0;
                // Extra bonus for small odd/prime-like residues in 2..10b
                if (bl >= 2 && bl <= 10 && (v & 1ULL)) sc += 6.0;
            } else if (bl >= 18 && bl <= 32) {
                sc += prefer_mid ? 28.0 : 10.0;
                if (bl_cnt[static_cast<std::size_t>(bl)] == 0) sc += 20.0;
            } else if (bl >= 33 && bl <= target_max_b) {
                sc += 4.0;
                if (bl_cnt[static_cast<std::size_t>(bl)] == 0) sc += 6.0;
            }

            // Target Horner resonance for potential 12..18-bit radices
            if (bl >= 11 && bl <= 18) {
                int hits = 0;
                for (uint64_t t : sample_t) {
                    uint64_t rem = t % v;
                    if (rem == 0 || in_p.contains(rem) || in_p.contains(v - rem)) {
                        ++hits;
                    }
                }
                sc += 18.0 * static_cast<double>(hits);
            }

            // Mild jitter for multi-start diversity
            uint64_t h = splitmix64(v ^ static_cast<uint64_t>(step * 0x9e3779b9ULL) ^ step_salt);
            sc += static_cast<double>(h & 0xFFFFULL) * (6.0 / 65536.0);

            if (!found_best || sc > best_score) {
                found_best = true;
                best_score = sc;
                best_step = RecipeStep{v, a, b, op};
            }
        };

        const std::size_t np = P.size();
        for (std::size_t i = 0; i < np; ++i) {
            uint64_t a = P[i];
            uint64_t s = 0, m = 0;
            if (add_fits(a, a, limit, s)) consider(s, a, a, Op::Add);
            if (mul_fits(a, a, limit, m)) consider(m, a, a, Op::Mul);
            for (std::size_t j = i + 1; j < np; ++j) {
                uint64_t b = P[j];
                if (add_fits(a, b, limit, s)) consider(s, a, b, Op::Add);
                consider(b - a, b, a, Op::Sub);
                if (mul_fits(a, b, limit, m)) consider(m, a, b, Op::Mul);
                if (a >= 2 && (b % a) == 0) consider(b / a, b, a, Op::Div);
            }
        }

        if (!found_best) break;
        if (!mach.emit_step(best_step, {}, true)) break;
        ++emitted;
        mach.trim_pool({});
    }

    return emitted;
}

}  // namespace cold_detail

inline ColdStats run_horner_cold(
    const PuzzleRecord& pz,
    const ColdOptions& opts = ColdOptions{}) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    auto elapsed_sec = [&]() -> double {
        return std::chrono::duration<double>(Clock::now() - t_start).count();
    };

    ColdStats st;
    std::mt19937_64 rng(splitmix64(opts.seed ^ fnv1a_hash(pz.id)));

    std::vector<uint64_t> unique_targets = pz.spec.targets;
    std::sort(unique_targets.begin(), unique_targets.end());
    unique_targets.erase(
        std::unique(unique_targets.begin(), unique_targets.end()),
        unique_targets.end());

    const double cold_budget = opts.time_budget_sec * (1.0 - std::clamp(opts.polish_fraction, 0.0, 0.6));
    const std::array<int, 6> bank_sizes = {20, 24, 16, 28, 22, 18};
    const std::array<double, 6> bit_alphas = {0.0, 0.05, 0.02, 0.09, 0.03, 0.06};

    ForwardOracle oracle;

    for (int restart = 0; restart < 12; ++restart) {
        if (restart > 0 && elapsed_sec() >= cold_budget) break;
        ++st.restarts;

        cold_detail::RollingMachine mach;
        mach.init(pz.spec);

        int b_ops = bank_sizes[static_cast<std::size_t>(restart % bank_sizes.size())];
        if (pz.max_target_bits <= 30) b_ops = std::min(b_ops, 14);
        int built = cold_detail::build_horner_bootstrap(pz, mach, b_ops, rng);
        if (restart == 0) st.bank_ops = built;

        // Track remaining uncovered targets
        std::vector<uint64_t> remaining;
        remaining.reserve(unique_targets.size());
        auto is_covered = [&](uint64_t tv) -> bool {
            for (uint64_t sv : pz.spec.starting_values) {
                if (sv == tv) return true;
            }
            if (mach.find_reg_with_val(tv) >= 0) return true;
            return false;
        };
        for (uint64_t tv : unique_targets) {
            if (!is_covered(tv)) remaining.push_back(tv);
        }

        const double alpha = bit_alphas[static_cast<std::size_t>(restart % bit_alphas.size())];
        int local_horner = 0, local_f3 = 0, local_fb = 0;

        OracleBuildOptions o_fast;
        o_fast.build_f2 = true;
        o_fast.build_f3 = false;

        OracleBuildOptions o_f3;
        o_f3.build_f2 = true;
        o_f3.build_f3 = true;
        o_f3.bloom_log2_blocks = opts.f3_log2_blocks;
        o_f3.f3_max_f2_inputs = 140000;
        o_f3.f3_threads = opts.f3_threads;

        bool aborted_restart = false;

        while (!remaining.empty()) {
            if (restart > 0 && elapsed_sec() >= cold_budget) {
                aborted_restart = true;
                break;
            }

            // Check if any remaining target was accidentally produced already
            std::vector<uint64_t> still;
            still.reserve(remaining.size());
            for (uint64_t tv : remaining) {
                if (mach.find_reg_with_val(tv) < 0) still.push_back(tv);
            }
            remaining.swap(still);
            if (remaining.empty()) break;

            const bool low_time = (elapsed_sec() >= cold_budget * 0.88);

            std::vector<uint64_t> P = mach.pool_values();
            oracle.build(P, pz.spec.value_limit, o_fast);

            // Dynamic best-cost search across a bounded sample of remaining targets
            int best_idx = -1;
            double best_obj = 1e18;
            int best_ops_found = (pz.max_target_bits >= 54) ? 10 : 9;
            HornerChain best_chain;
            bool best_was_f3 = false;

            std::vector<std::size_t> scan(remaining.size());
            for (std::size_t i = 0; i < remaining.size(); ++i) scan[i] = i;
            std::shuffle(scan.begin(), scan.end(), rng);
            const std::size_t fast_cap = low_time ? 4 : 16;
            if (scan.size() > fast_cap) scan.resize(fast_cap);

            // Tier 1: Fast F0..F2 scan
            for (std::size_t idx : scan) {
                if (restart > 0 && elapsed_sec() >= cold_budget) {
                    aborted_restart = true;
                    break;
                }
                uint64_t tv = remaining[idx];
                HornerSearchOptions hs;
                hs.max_ops = best_ops_found;
                hs.max_b_cost = std::min(5, best_ops_found);
                hs.max_depth = low_time ? 2 : ((bit_len(tv) >= 48) ? 3 : 3);
                hs.beam_width = low_time ? 64 : ((best_idx < 0) ? 140 : 96);
                hs.allow_f1_mults = !low_time;
                hs.allow_f1_m_f1_r = false;
                hs.allow_div_dual = !low_time;

                auto res = backward_horner_search(oracle, tv, hs);
                if (res.found) {
                    double obj = static_cast<double>(res.best.ops) -
                                 alpha * static_cast<double>(bit_len(tv));
                    if (best_idx < 0 || obj < best_obj) {
                        best_idx = static_cast<int>(idx);
                        best_obj = obj;
                        best_chain = std::move(res.best);
                        best_was_f3 = false;
                        best_ops_found = std::min(best_ops_found, best_chain.ops);
                    }
                    if (best_ops_found <= 3) break;
                }
            }
            if (aborted_restart) break;

            // Tier 2: Lazy F0..F3 Bloom scan only if F0..F2 didn't find a short chain and time remains
            const int f3_trigger = (pz.max_target_bits >= 54) ? 7 : 6;
            if (!low_time && (best_idx < 0 || best_ops_found >= f3_trigger) &&
                elapsed_sec() < cold_budget * 0.85) {
                oracle.build(P, pz.spec.value_limit, o_f3);
                const std::size_t f3_cap = std::min<std::size_t>(scan.size(), 6);
                for (std::size_t si = 0; si < f3_cap; ++si) {
                    if (elapsed_sec() >= cold_budget * 0.90) break;
                    std::size_t idx = scan[si];
                    uint64_t tv = remaining[idx];
                    HornerSearchOptions hs;
                    hs.max_ops = (best_idx >= 0) ? (best_ops_found - 1) : best_ops_found;
                    if (hs.max_ops < 3) break;
                    hs.max_b_cost = std::min(6, hs.max_ops);
                    hs.max_depth = (bit_len(tv) >= 48) ? 4 : 3;
                    hs.beam_width = 160;
                    hs.allow_f1_mults = true;
                    hs.allow_f1_m_f1_r = (hs.max_ops >= 6);
                    hs.allow_div_dual = true;

                    auto res = backward_horner_search(oracle, tv, hs);
                    if (res.found) {
                        double obj = static_cast<double>(res.best.ops) -
                                     alpha * static_cast<double>(bit_len(tv));
                        if (best_idx < 0 || obj < best_obj) {
                            best_idx = static_cast<int>(idx);
                            best_obj = obj;
                            best_chain = std::move(res.best);
                            best_was_f3 = (best_chain.f_cost == 3);
                            best_ops_found = std::min(best_ops_found, best_chain.ops);
                        }
                    }
                }
            }

            if (best_idx >= 0) {
                ++local_horner;
                if (best_was_f3) ++local_f3;
                if (!mach.emit_chain(best_chain.steps, true)) {
                    std::vector<RecipeStep> fb;
                    if (deterministic_horner_fallback(oracle, remaining[static_cast<std::size_t>(best_idx)], fb)) {
                        mach.emit_chain(fb, true);
                        ++local_fb;
                    } else {
                        break;
                    }
                }
                remaining.erase(remaining.begin() + best_idx);
            } else {
                // Retry wider beam on smallest remaining target (if time allows), else deterministic fallback
                std::size_t sm_idx = 0;
                for (std::size_t i = 1; i < remaining.size(); ++i) {
                    if (remaining[i] < remaining[sm_idx]) sm_idx = i;
                }
                uint64_t tv = remaining[sm_idx];
                bool emitted_sm = false;
                if (!low_time) {
                    HornerSearchOptions hs_wide;
                    hs_wide.max_ops = 11;
                    hs_wide.max_b_cost = 6;
                    hs_wide.max_depth = 4;
                    hs_wide.beam_width = 224;
                    auto res = backward_horner_search(oracle, tv, hs_wide);
                    if (res.found && mach.emit_chain(res.best.steps, true)) {
                        ++local_horner;
                        if (res.best.f_cost == 3) ++local_f3;
                        emitted_sm = true;
                    }
                }
                if (!emitted_sm) {
                    std::vector<RecipeStep> fb;
                    if (!deterministic_horner_fallback(oracle, tv, fb) || !mach.emit_chain(fb, true)) {
                        break;
                    }
                    ++local_fb;
                }
                remaining.erase(remaining.begin() + static_cast<std::ptrdiff_t>(sm_idx));
            }
        }
        if (aborted_restart) continue;

        // Verify hardware-allocated rolling program AND also try DAG pruning + compaction!
        DualVerifyOutcome dv_raw = strict_verify_program(pz, mach.prog);
        std::vector<reg_sched::Instruction> cand_prog;
        int cand_ops = std::numeric_limits<int>::max();
        int cand_peak = 99;
        bool cand_ok = false;

        if (dv_raw.valid) {
            cand_ok = true;
            cand_ops = dv_raw.length;
            cand_peak = dv_raw.peak_live_regs;
            cand_prog = mach.prog;
        }

        std::vector<RecipeStep> lifted;
        if (lift_program_to_steps(pz.spec, mach.prog, lifted)) {
            SchedOutcome pruned_sc = schedule_and_verify_dag(pz, lifted, false, rng());
            if (pruned_sc.valid &&
                (!cand_ok || pruned_sc.length < cand_ops ||
                 (pruned_sc.length == cand_ops && pruned_sc.peak_live_regs < cand_peak))) {
                cand_ok = true;
                cand_ops = pruned_sc.length;
                cand_peak = pruned_sc.peak_live_regs;
                cand_prog = std::move(pruned_sc.program);
            }
        }

        if (cand_ok && (!st.valid || cand_ops < st.best_ops ||
                        (cand_ops == st.best_ops && cand_peak < st.best_peak))) {
            st.valid = true;
            st.best_ops = cand_ops;
            st.best_peak = cand_peak;
            st.best_program = std::move(cand_prog);
            st.horner_hits = local_horner;
            st.f3_hits = local_f3;
            st.fallback_hits = local_fb;
        }
    }

    if (!st.valid) {
        st.error = "Cold Rolling Horner failed to synthesize a valid program";
        st.elapsed_sec = elapsed_sec();
        return st;
    }

    st.pre_polish_ops = st.best_ops;

    // ------------------------------------------------------------------------
    // Self-Polish: Mode 1 Warm Horner Rip on the best Cold program (pure cold!)
    // ------------------------------------------------------------------------
    double rem_sec = opts.time_budget_sec - elapsed_sec();
    if (rem_sec > 1.0 && opts.polish_fraction > 0.0) {
        WarmOptions wopts;
        wopts.time_budget_sec = rem_sec;
        wopts.seed = opts.seed ^ 0xA5A5A5A5ULL;
        wopts.f3_log2_blocks = 20;
        wopts.f3_threads = opts.f3_threads;
        wopts.enable_joint_pairs = true;
        wopts.enable_neutral_hops = true;

        WarmStats ws = run_horner_warm(pz, st.best_program, wopts);
        if (ws.valid && (ws.best_ops < st.best_ops ||
                         (ws.best_ops == st.best_ops && ws.best_peak < st.best_peak))) {
            st.polish_ops_saved = st.best_ops - ws.best_ops;
            st.best_ops = ws.best_ops;
            st.best_peak = ws.best_peak;
            st.best_program = std::move(ws.best_program);
        }
    }

    st.elapsed_sec = elapsed_sec();
    return st;
}

}  // namespace horner_mitm
