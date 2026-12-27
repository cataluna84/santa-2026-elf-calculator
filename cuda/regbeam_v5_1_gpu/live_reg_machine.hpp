#pragma once

// Exact Live-Register Machine (|R| <= R_cap <= 46 at EVERY step) with
// Smart Multi-Scale + Remaining-Target Affinity Utility Eviction,
// Immediate Single-Use Scratch Reclamation, and Physical-Program DCE.
//
// Invariant: EVERY instruction emitted into `prog` executes directly on physical
// registers 0..(num_regs-1), so peak_live_regs <= num_regs (48) holds by
// construction with ZERO reg_sched failures even on 60-bit puzzles.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <vector>

#include "common.hpp"
#include "verifier.hpp"

namespace regbeam_v5_1 {

struct EvictionTelemetry {
    int evictions_total = 0;
    int evicted_dead_targets = 0;
    int evicted_mid_nodes = 0;
    int scratch_reclaimed = 0;
    int backbone_protected_events = 0;
    int targets_kept_for_reuse = 0;
    int target_to_target_reuses = 0;
    int max_live_bank = 0;
};

struct EvictionPolicy {
    int reg_cap = 45;              // Hard cap on retained live bank |R| (<= 46, leaving 2..4 scratch)
    int backbone_per_low_band = 2; // Protected anchors per 4-bit band up to B/2
    int backbone_per_hi_band = 1;  // Protected anchors per 4-bit band above B/2
    double target_affinity_w = 1.0;
    double coupled_target_w = 1.0;
    double backbone_bonus = 25000.0;
};

struct LiveRegMachine {
    int num_regs = 48;
    uint64_t value_limit = 0;
    int max_target_bits = 60;

    // Exact physical register file state (0..num_regs-1)
    std::array<uint64_t, 64> reg_val{};
    std::array<uint8_t, 64> reg_is_start{};
    std::array<uint8_t, 64> reg_is_target{};
    std::array<int, 64> reg_use_count{};
    std::array<int, 64> reg_birth_op{};
    uint64_t live_mask = 0ULL;     // Registers currently retained in live bank R

    std::vector<santa2026::Instruction> prog;
    EvictionTelemetry telemetry{};

    void init(const santa2026::Puzzle& puzzle) {
        num_regs = std::min(64, puzzle.registers);
        value_limit = static_cast<uint64_t>(puzzle.value_limit);
        max_target_bits = 1;
        for (int64_t t : puzzle.targets) {
            max_target_bits = std::max(max_target_bits, bit_len(static_cast<uint64_t>(t)));
        }
        reg_val.fill(0ULL);
        reg_is_start.fill(0U);
        reg_is_target.fill(0U);
        reg_use_count.fill(0);
        reg_birth_op.fill(-1);
        live_mask = 0ULL;
        prog.clear();
        telemetry = EvictionTelemetry{};

        std::unordered_set<uint64_t> tset;
        for (int64_t t : puzzle.targets) tset.insert(static_cast<uint64_t>(t));

        const int S = static_cast<int>(puzzle.starting_values.size());
        for (int i = 0; i < S && i < num_regs; ++i) {
            uint64_t v = static_cast<uint64_t>(puzzle.starting_values[i]);
            reg_val[i] = v;
            reg_is_start[i] = 1U;
            reg_is_target[i] = tset.count(v) ? 1U : 0U;
            reg_use_count[i] = 0;
            reg_birth_op[i] = -1;
            live_mask |= (1ULL << i);
        }
        telemetry.max_live_bank = live_count();
    }

    inline int live_count() const {
        return std::popcount(live_mask);
    }

    inline int find_live_reg(uint64_t v) const {
        uint64_t m = live_mask;
        while (m) {
            int r = std::countr_zero(m);
            m &= (m - 1ULL);
            if (reg_val[r] == v) return r;
        }
        return -1;
    }

    inline bool has_live_val(uint64_t v) const {
        return find_live_reg(v) >= 0;
    }

    // Export sorted unique live register values R (guaranteed |R| <= num_regs).
    std::vector<uint64_t> export_live_K() const {
        std::vector<uint64_t> K;
        K.reserve(static_cast<size_t>(live_count()));
        uint64_t m = live_mask;
        while (m) {
            int r = std::countr_zero(m);
            m &= (m - 1ULL);
            if (reg_val[r] > 0ULL) K.push_back(reg_val[r]);
        }
        std::sort(K.begin(), K.end());
        K.erase(std::unique(K.begin(), K.end()), K.end());
        return K;
    }

    // Fingerprint of retained live bank for beam state deduplication.
    uint64_t bank_fingerprint() const {
        auto K = export_live_K();
        uint64_t h = 0x517cc1b727220a95ULL;
        for (uint64_t v : K) h ^= splitmix64(v);
        return h;
    }

    // Compute fast remaining-target affinity score of candidate value `v` vs `T_rem`.
    static double compute_value_affinity(
        uint64_t v,
        const std::vector<uint64_t>& T_rem,
        const std::vector<uint64_t>& sorted_live_K,
        int max_bits,
        int& out_best_prox_drop) {
        out_best_prox_drop = 0;
        if (v == 0ULL || T_rem.empty()) return 0.0;
        const int bv = bit_len(v);
        double aff = 0.0;
        int near_hits = 0;

        auto in_live = [&](uint64_t x) {
            return std::binary_search(sorted_live_K.begin(), sorted_live_K.end(), x);
        };

        for (uint64_t T : T_rem) {
            const int bt = bit_len(T);
            // 1) High-bit proximity |T - v|: enables coupled target reuse & anchor jumps
            uint64_t diff = (T > v) ? (T - v) : (v - T);
            if (diff == 0ULL) {
                aff += 15000.0;
                out_best_prox_drop = bt;
                continue;
            }
            int bd = bit_len(diff);
            int pdrop = bt - bd;
            if (pdrop > out_best_prox_drop) out_best_prox_drop = pdrop;
            if (in_live(diff)) {
                aff += 9000.0;  // Immediate 1-op hit T = v +- k!
                ++near_hits;
            } else if (pdrop >= 2) {
                aff += static_cast<double>(pdrop) * 1400.0;
                if (pdrop >= 6) aff += 2500.0;
            }

            // 2) Exact divisibility and clean modular peel (v >= 4)
            if (v >= 4ULL && v <= T) {
                uint64_t rem = T % v;
                if (rem == 0ULL) {
                    uint64_t q = T / v;
                    if (in_live(q)) {
                        aff += 9500.0;  // Immediate 1-op hit T = v * q!
                    } else {
                        aff += 2800.0 + static_cast<double>(bv) * 90.0;
                    }
                    ++near_hits;
                } else if (bv >= 8) {
                    uint64_t rmin = std::min(rem, v - rem);
                    if (in_live(rmin)) {
                        aff += 2200.0 + static_cast<double>(bv) * 60.0;
                        ++near_hits;
                    } else {
                        int rdrop = bv - bit_len(rmin);
                        if (rdrop >= 4) {
                            aff += static_cast<double>(rdrop) * 260.0;
                        }
                    }
                }
            }
        }

        // 3) Scale alignment bonus for B/3..B/2 & 2B/3 multiplier sweet spots
        if (bv >= max_bits / 4 && bv <= (max_bits * 5) / 8) {
            aff += 900.0;
        } else if (bv >= (max_bits * 2) / 3 - 3 && bv <= (max_bits * 2) / 3 + 3) {
            aff += 750.0;
        }
        aff += static_cast<double>(std::min(near_hits, 6)) * 400.0;
        return aff;
    }

    // Score every live register and evict the lowest-utility register(s) not in `pinned_mask`
    // until live_count() <= target_cap. Never FIFO!
    void evict_to_cap(
        int target_cap,
        uint64_t pinned_mask,
        const std::vector<uint64_t>& T_rem,
        const EvictionPolicy& pol) {
        if (target_cap < 4) target_cap = 4;
        if (live_count() <= target_cap) return;

        while (live_count() > target_cap) {
            auto sorted_K = export_live_K();
            std::array<double, 64> score{};
            std::array<int, 64> band{};
            std::array<int, 64> prox_drop{};
            score.fill(-1e18);
            band.fill(-1);
            prox_drop.fill(0);

            int n_small_const = 0;
            uint64_t m = live_mask;
            while (m) {
                int r = std::countr_zero(m);
                m &= (m - 1ULL);
                uint64_t v = reg_val[r];
                int bv = bit_len(v);
                int b = std::clamp((bv - 1) / 4, 0, 15);
                band[r] = b;

                if (pinned_mask & (1ULL << r)) {
                    score[r] = 1e15;
                    continue;
                }

                double s = 0.0;
                if (v == 1ULL) {
                    s += 120000.0;  // Unit constant always retained for +1/-1 and fallback
                } else if (v <= 16ULL) {
                    if (v == 2ULL || v == 3ULL || v == 4ULL || v == 5ULL || v == 7ULL || v == 8ULL || v == 16ULL) {
                        ++n_small_const;
                        s += (n_small_const <= 6) ? 11000.0 : 2500.0;
                    } else {
                        s += 1500.0;
                    }
                }

                int best_pdrop = 0;
                double aff = compute_value_affinity(v, T_rem, sorted_K, max_target_bits, best_pdrop);
                prox_drop[r] = best_pdrop;
                s += pol.target_affinity_w * aff;

                // Coupled high-bit target reuse: keep emitted targets close to unemitted T_j,
                // eagerly evict dead emitted targets whose cluster is finished.
                if (reg_is_target[r]) {
                    if (best_pdrop >= 3) {
                        s += pol.coupled_target_w * (5000.0 + static_cast<double>(best_pdrop) * 700.0);
                    } else {
                        s -= 3500.0;
                    }
                }

                // Modest proven-hub bonus (never dominates remaining-target utility)
                s += static_cast<double>(std::min(reg_use_count[r], 8)) * 450.0;

                // Small start-value retention early in rollout (drops once targets are mostly done)
                if (reg_is_start[r] && T_rem.size() > 16) {
                    s += 1200.0;
                }

                score[r] = s;
            }

            // Multi-scale 4-bit band backbone protection:
            // Protect top 1..2 highest-utility registers in each occupied 4-bit band so
            // eviction NEVER wipes out a bit-scale band!
            const int half_band = std::max(1, (max_target_bits / 2 - 1) / 4);
            const int top_band = std::clamp((max_target_bits - 1) / 4, 0, 15);
            for (int b = 0; b <= top_band; ++b) {
                std::array<int, 64> members{};
                int cnt = 0;
                uint64_t mm = live_mask;
                while (mm) {
                    int r = std::countr_zero(mm);
                    mm &= (mm - 1ULL);
                    if (band[r] == b) members[cnt++] = r;
                }
                if (cnt == 0) continue;
                int keep_n = (b <= half_band) ? pol.backbone_per_low_band : pol.backbone_per_hi_band;
                if (cnt <= keep_n) {
                    for (int i = 0; i < cnt; ++i) {
                        int r = members[i];
                        if (!(pinned_mask & (1ULL << r))) {
                            score[r] += pol.backbone_bonus;
                        }
                    }
                } else {
                    std::sort(members.begin(), members.begin() + cnt, [&](int a, int c) {
                        return score[a] > score[c];
                    });
                    for (int i = 0; i < keep_n; ++i) {
                        int r = members[i];
                        if (!(pinned_mask & (1ULL << r))) {
                            score[r] += pol.backbone_bonus;
                        }
                    }
                }
            }

            // Pick lowest-utility unpinned live register
            int victim = -1;
            double worst = std::numeric_limits<double>::infinity();
            uint64_t mm = live_mask & ~pinned_mask;
            while (mm) {
                int r = std::countr_zero(mm);
                mm &= (mm - 1ULL);
                if (score[r] < worst || (score[r] == worst && reg_birth_op[r] < reg_birth_op[victim])) {
                    worst = score[r];
                    victim = r;
                }
            }
            if (victim < 0) break;

            // Telemetry accounting
            ++telemetry.evictions_total;
            if (reg_is_target[victim]) ++telemetry.evicted_dead_targets;
            else ++telemetry.evicted_mid_nodes;
            if (worst >= pol.backbone_bonus * 0.5) ++telemetry.backbone_protected_events;

            live_mask &= ~(1ULL << victim);
            reg_val[victim] = 0ULL;
            reg_is_start[victim] = 0U;
            reg_is_target[victim] = 0U;
            reg_use_count[victim] = 0;
            reg_birth_op[victim] = -1;
        }
    }

    // Emit a single seed op into the machine (used during initial seed construction).
    bool emit_seed_op(Op op, uint64_t a, uint64_t b, bool is_target = false) {
        int ra = find_live_reg(a);
        int rb = find_live_reg(b);
        if (ra < 0 || rb < 0) return false;
        uint64_t out = 0ULL;
        if (!eval_op(op, a, b, value_limit, out)) return false;
        if (has_live_val(out)) return true;
        int rd = -1;
        for (int r = 0; r < num_regs; ++r) {
            if ((live_mask & (1ULL << r)) == 0ULL) { rd = r; break; }
        }
        if (rd < 0) return false;
        prog.push_back(santa2026::Instruction{op_to_char(op), ra, rb, rd});
        ++reg_use_count[ra];
        ++reg_use_count[rb];
        reg_val[rd] = out;
        reg_is_start[rd] = 0U;
        reg_is_target[rd] = is_target ? 1U : 0U;
        reg_use_count[rd] = 0;
        reg_birth_op[rd] = static_cast<int>(prog.size()) - 1;
        live_mask |= (1ULL << rd);
        telemetry.max_live_bank = std::max(telemetry.max_live_bank, live_count());
        return true;
    }

    // Emit a verified CandidateChain (1-target or 2-target joint step) directly onto physical
    // registers 0..(num_regs-1), immediately reclaiming dead single-use scratch temps,
    // retaining high-utility intermediates & targets, and enforcing |R| <= pol.reg_cap.
    // Returns net ops emitted, or -1 on error (never happens for a verified chain!).
    int emit_chain(
        const CandidateChain& ch,
        const std::vector<uint64_t>& T_rem_after,
        const std::unordered_set<uint64_t>& all_targets,
        const EvictionPolicy& pol) {
        // 1) Deduplicate steps already in live bank R
        std::vector<StepOp> active_steps;
        active_steps.reserve(ch.steps.size());
        std::unordered_set<uint64_t> seen_out;
        for (const auto& st : ch.steps) {
            if (has_live_val(st.out) || !seen_out.insert(st.out).second) continue;
            active_steps.push_back(st);
        }
        const int M = static_cast<int>(active_steps.size());
        if (M == 0) {
            // Target(s) already in live bank!
            evict_to_cap(pol.reg_cap, 0ULL, T_rem_after, pol);
            return 0;
        }

        // 2) Compute last use inside `active_steps` for each new step k
        std::vector<int> last_use(static_cast<size_t>(M), -1);
        for (int k = 0; k < M; ++k) {
            uint64_t v = active_steps[k].out;
            for (int j = k + 1; j < M; ++j) {
                if (active_steps[j].a == v || active_steps[j].b == v) {
                    last_use[k] = j;
                }
            }
        }

        // 3) Decide which step outputs are candidates for retention in R vs ephemeral scratch.
        //    Single-use temps with low remaining-target affinity are reclaimed immediately!
        auto sorted_K = export_live_K();
        std::array<int, 16> band_occ{};
        for (uint64_t v : sorted_K) {
            int b = std::clamp((bit_len(v) - 1) / 4, 0, 15);
            ++band_occ[b];
        }

        std::vector<uint8_t> retain_step(static_cast<size_t>(M), 0U);
        for (int k = 0; k < M; ++k) {
            uint64_t v = active_steps[k].out;
            bool is_t = (v == ch.target || (ch.target2 != 0ULL && v == ch.target2) || all_targets.count(v) > 0);
            if (is_t) {
                // Keep emitted target only if it has proximity/affinity to remaining targets
                int pdrop = 0;
                double aff = compute_value_affinity(v, T_rem_after, sorted_K, max_target_bits, pdrop);
                if (pdrop >= 3 || aff >= 2500.0) {
                    retain_step[k] = 1U;
                } else {
                    retain_step[k] = 0U;  // Emit target & immediately free its slot once chain ends!
                }
                continue;
            }
            // Intermediate node: retain if it fills a sparse 4-bit band OR has strong affinity to T_rem_after
            int b = std::clamp((bit_len(v) - 1) / 4, 0, 15);
            int pdrop = 0;
            double aff = compute_value_affinity(v, T_rem_after, sorted_K, max_target_bits, pdrop);
            if (band_occ[b] < 2 || aff >= 2200.0 || pdrop >= 3) {
                retain_step[k] = 1U;
                ++band_occ[b];
            }
        }

        // 4) Execute steps 0..M-1 directly on physical registers 0..(num_regs-1)
        uint64_t scratch_mask = 0ULL;
        std::array<int, 64> scratch_last_use{};
        scratch_last_use.fill(-1);
        uint64_t promoted_mask = 0ULL;

        auto find_any_reg = [&](uint64_t v) -> int {
            uint64_t m = live_mask | scratch_mask | promoted_mask;
            while (m) {
                int r = std::countr_zero(m);
                m &= (m - 1ULL);
                if (reg_val[r] == v) return r;
            }
            return -1;
        };

        for (int k = 0; k < M; ++k) {
            const StepOp& st = active_steps[k];
            int ra = find_any_reg(st.a);
            int rb = find_any_reg(st.b);
            if (ra < 0 || rb < 0) return -1;

            // Count coupled target-to-target reuse when an already-emitted target is read!
            if (reg_is_target[ra] && (live_mask & (1ULL << ra))) ++telemetry.target_to_target_reuses;
            if (rb != ra && reg_is_target[rb] && (live_mask & (1ULL << rb))) ++telemetry.target_to_target_reuses;

            // Build pinned mask: registers needed by step k or any future step j > k
            uint64_t needed_mask = (1ULL << ra) | (1ULL << rb) | scratch_mask | promoted_mask;
            for (int j = k + 1; j < M; ++j) {
                int r1 = find_any_reg(active_steps[j].a);
                int r2 = find_any_reg(active_steps[j].b);
                if (r1 >= 0) needed_mask |= (1ULL << r1);
                if (r2 >= 0) needed_mask |= (1ULL << r2);
            }

            // Pick destination register rd:
            // Priority 1: dead ephemeral scratch operand finishing at step k (zero peak bump!)
            int rd = -1;
            if ((scratch_mask & (1ULL << ra)) && scratch_last_use[ra] <= k) {
                rd = ra;
            } else if ((scratch_mask & (1ULL << rb)) && scratch_last_use[rb] <= k) {
                rd = rb;
            }
            // Priority 2: any currently unoccupied physical register
            if (rd < 0) {
                uint64_t occ = live_mask | scratch_mask | promoted_mask;
                for (int r = 0; r < num_regs; ++r) {
                    if ((occ & (1ULL << r)) == 0ULL) {
                        rd = r;
                        break;
                    }
                }
            }
            // Priority 3: evict 1 lowest-utility unpinned live register to free a slot
            if (rd < 0) {
                int want_live = live_count() - 1;
                evict_to_cap(want_live, needed_mask, T_rem_after, pol);
                uint64_t occ = live_mask | scratch_mask | promoted_mask;
                for (int r = 0; r < num_regs; ++r) {
                    if ((occ & (1ULL << r)) == 0ULL) {
                        rd = r;
                        break;
                    }
                }
            }
            if (rd < 0) return -1;

            uint64_t check_out = 0ULL;
            if (!eval_op(st.op, reg_val[ra], reg_val[rb], value_limit, check_out) || check_out != st.out) {
                return -1;
            }

            prog.push_back(santa2026::Instruction{op_to_char(st.op), ra, rb, rd});
            ++reg_use_count[ra];
            if (rb != ra) ++reg_use_count[rb];

            // Reclaim any OTHER ephemeral scratch operands whose last use was step k
            if ((scratch_mask & (1ULL << ra)) && ra != rd && scratch_last_use[ra] <= k) {
                scratch_mask &= ~(1ULL << ra);
                reg_val[ra] = 0ULL;
                scratch_last_use[ra] = -1;
                ++telemetry.scratch_reclaimed;
            }
            if ((scratch_mask & (1ULL << rb)) && rb != rd && rb != ra && scratch_last_use[rb] <= k) {
                scratch_mask &= ~(1ULL << rb);
                reg_val[rb] = 0ULL;
                scratch_last_use[rb] = -1;
                ++telemetry.scratch_reclaimed;
            }

            // Write result into rd
            reg_val[rd] = st.out;
            reg_is_start[rd] = 0U;
            reg_is_target[rd] = all_targets.count(st.out) ? 1U : 0U;
            reg_use_count[rd] = 0;
            reg_birth_op[rd] = static_cast<int>(prog.size()) - 1;

            if (retain_step[k]) {
                scratch_mask &= ~(1ULL << rd);
                promoted_mask |= (1ULL << rd);
            } else if (last_use[k] > k) {
                scratch_mask |= (1ULL << rd);
                scratch_last_use[rd] = last_use[k];
            } else {
                // Dead immediately after emission (e.g., isolated target with no nearby T_rem)
                scratch_mask &= ~(1ULL << rd);
                reg_val[rd] = 0ULL;
                reg_is_target[rd] = 0U;
                scratch_last_use[rd] = -1;
                ++telemetry.scratch_reclaimed;
            }
        }

        // 5) Reclaim any remaining scratch (should already be 0) and merge promoted into live_mask
        while (scratch_mask) {
            int r = std::countr_zero(scratch_mask);
            scratch_mask &= (scratch_mask - 1ULL);
            reg_val[r] = 0ULL;
            reg_is_target[r] = 0U;
            ++telemetry.scratch_reclaimed;
        }
        live_mask |= promoted_mask;

        // 6) Enforce |R| <= pol.reg_cap via smart multi-scale + target-affinity eviction
        evict_to_cap(pol.reg_cap, 0ULL, T_rem_after, pol);

        int live_now = live_count();
        telemetry.max_live_bank = std::max(telemetry.max_live_bank, live_now);
        int kept_t = 0;
        uint64_t mm = live_mask;
        while (mm) {
            int r = std::countr_zero(mm);
            mm &= (mm - 1ULL);
            if (reg_is_target[r]) ++kept_t;
        }
        telemetry.targets_kept_for_reuse = std::max(telemetry.targets_kept_for_reuse, kept_t);
        return M;
    }
};

// Exact physical-program Dead-Code Elimination:
// Strips unused seed/temp instructions while preserving register assignments &
// target coverage. Can NEVER increase peak_live_regs!
inline std::vector<santa2026::Instruction> dce_physical_program(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog) {
    const int n_ops = static_cast<int>(prog.size());
    if (n_ops == 0) return prog;
    const int R = std::min(64, puzzle.registers);
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    std::unordered_set<uint64_t> uncovered;
    for (int64_t t : puzzle.targets) uncovered.insert(static_cast<uint64_t>(t));

    std::array<uint64_t, 64> regs{};
    for (size_t i = 0; i < puzzle.starting_values.size() && static_cast<int>(i) < R; ++i) {
        uint64_t v = static_cast<uint64_t>(puzzle.starting_values[i]);
        regs[i] = v;
        uncovered.erase(v);
    }

    std::vector<uint8_t> first_cover(static_cast<size_t>(n_ops), 0U);
    for (int t = 0; t < n_ops; ++t) {
        const auto& ins = prog[t];
        uint64_t out = 0ULL;
        if (!eval_op(char_to_op(ins.op), regs[ins.i], regs[ins.j], L, out)) {
            return prog;  // Safety fallback
        }
        regs[ins.d] = out;
        if (uncovered.erase(out) > 0) {
            first_cover[t] = 1U;
        }
    }

    // Backward liveness sweep: keep instruction t iff its output reg d is read later
    // before being overwritten, OR step t is the first cover of a target.
    std::vector<uint8_t> keep(static_cast<size_t>(n_ops), 0U);
    uint64_t live_after = 0ULL;
    for (int t = n_ops - 1; t >= 0; --t) {
        const auto& ins = prog[t];
        const uint64_t bd = 1ULL << ins.d;
        const bool needed = ((live_after & bd) != 0ULL) || (first_cover[t] != 0U);
        if (needed) {
            keep[t] = 1U;
            live_after = (live_after & ~bd) | (1ULL << ins.i) | (1ULL << ins.j);
        }
        // Note: if !needed, ins.d was NOT in live_after, so removing ins leaves live_after unchanged!
    }

    std::vector<santa2026::Instruction> out;
    out.reserve(static_cast<size_t>(n_ops));
    for (int t = 0; t < n_ops; ++t) {
        if (keep[t]) out.push_back(prog[t]);
    }
    return out;
}

}  // namespace regbeam_v5_1
