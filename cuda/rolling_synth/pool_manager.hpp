#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "arith.hpp"
#include "rolling_oracle.cuh"
#include "verifier.hpp"

namespace rolling_synth {

struct BucketProfile {
    std::array<int, 5> weights;  // Relative weights for buckets 0..4
};

inline constexpr BucketProfile kBucketProfiles[4] = {
    {{5, 8, 13, 12, 4}},   // 0: Balanced Half-Width (38 sub-sqrt + 4 anchors)
    {{5, 9, 14, 10, 4}},   // 1: Quarter-Heavy / D3-Dense (38 sub-sqrt + 4 anchors)
    {{5, 7, 11, 11, 8}},   // 2: Target-Delta / Mixed-Friendly (34 sub-sqrt + 8 anchors)
    {{4, 7, 12, 13, 6}},   // 3: Half-Width + 6-Anchor Bilinear (36 sub-sqrt + 6 anchors)
};

struct RolloutConfig {
    int p_cap = 42;             // Max live pool registers (<= num_regs - 5)
    int max_peak_regs = 47;     // Hard live-register ceiling (< 48 for headroom)
    int profile_id = 0;         // 0..3 bucket quota profile
    int boot_style = 0;         // 0..3 bootstrap style
    int boot_ops = 8;           // Target bootstrap length (2..12)
    int select_policy = 0;      // 0=greedy, 1=stochastic top-K, 2=bucket-builder
    uint64_t seed = 42;
};

class PoolManager {
public:
    PoolManager(const santa2026::Puzzle& puzzle, const RolloutConfig& rcfg)
        : puzzle_(puzzle),
          limit_(static_cast<uint64_t>(puzzle.value_limit)),
          num_regs_(std::min(puzzle.registers, kMaxPool)),
          rcfg_(rcfg),
          rng_(rcfg.seed) {
        p_cap_ = std::min(rcfg.p_cap, std::max(4, num_regs_ - 4));
        max_peak_ = std::min(rcfg.max_peak_regs, num_regs_);

        uint64_t max_t = 1ULL;
        for (int64_t tv : puzzle.targets) {
            if (static_cast<uint64_t>(tv) > max_t) max_t = static_cast<uint64_t>(tv);
        }
        target_bits_ = std::max(8, bit_width64(max_t));
        b1_bits_ = std::max(6, (target_bits_ * 22) / 100);
        b2_bits_ = std::max(b1_bits_ + 3, (target_bits_ * 38) / 100);
        b3_bits_ = std::max(b2_bits_ + 3, (target_bits_ * 54) / 100);

        // Scale bucket quotas to p_cap_
        const auto& prof = kBucketProfiles[rcfg.profile_id & 3];
        int wsum = 0;
        for (int w : prof.weights) wsum += w;
        int qsum = 0;
        for (int b = 0; b < 5; ++b) {
            quota_[b] = std::max(1, (prof.weights[b] * p_cap_) / std::max(1, wsum));
            qsum += quota_[b];
        }
        while (qsum < p_cap_) {
            quota_[2]++;
            qsum++;
        }
        while (qsum > p_cap_) {
            int best_b = 4;
            for (int b = 0; b < 5; ++b) {
                if (quota_[b] > quota_[best_b]) best_b = b;
            }
            if (quota_[best_b] > 1) {
                quota_[best_b]--;
                qsum--;
            } else {
                break;
            }
        }

        reg_val_.assign(static_cast<size_t>(num_regs_), 0ULL);
        reg_defined_.assign(static_cast<size_t>(num_regs_), 0U);
        in_pool_.assign(static_cast<size_t>(num_regs_), 0U);
        is_core_.assign(static_cast<size_t>(num_regs_), 0U);
        use_count_.assign(static_cast<size_t>(num_regs_), 0);
        last_used_.assign(static_cast<size_t>(num_regs_), 0);

        for (size_t i = 0; i < puzzle.starting_values.size() && i < static_cast<size_t>(num_regs_); ++i) {
            uint64_t v = static_cast<uint64_t>(puzzle.starting_values[i]);
            reg_val_[i] = v;
            reg_defined_[i] = 1U;
            if (find_pool_reg(v) < 0) {
                in_pool_[i] = 1U;
                if (v <= 16ULL) is_core_[i] = 1U;
            }
            covered_vals_.insert(v);
        }
    }

    int classify_bucket(uint64_t v) const {
        if (v <= 16ULL) return 0;
        int bw = bit_width64(v);
        if (bw <= b1_bits_) return 1;
        if (bw <= b2_bits_) return 2;
        if (bw <= b3_bits_) return 3;
        return 4;
    }

    int target_bits() const { return target_bits_; }
    int p_cap() const { return p_cap_; }
    const std::array<int, 5>& quota() const { return quota_; }
    const std::vector<santa2026::Instruction>& program() const { return program_; }
    const std::unordered_set<uint64_t>& covered_vals() const { return covered_vals_; }

    int pool_size() const {
        int c = 0;
        for (int r = 0; r < num_regs_; ++r) {
            if (in_pool_[r]) ++c;
        }
        return c;
    }

    std::array<int, 5> bucket_counts() const {
        std::array<int, 5> cnt{0, 0, 0, 0, 0};
        for (int r = 0; r < num_regs_; ++r) {
            if (in_pool_[r]) cnt[classify_bucket(reg_val_[r])]++;
        }
        return cnt;
    }

    std::vector<uint64_t> pool_values() const {
        std::vector<uint64_t> vals;
        vals.reserve(static_cast<size_t>(num_regs_));
        for (int r = 0; r < num_regs_; ++r) {
            if (in_pool_[r]) vals.push_back(reg_val_[r]);
        }
        return vals;
    }

    int find_pool_reg(uint64_t v) const {
        for (int r = 0; r < num_regs_; ++r) {
            if (in_pool_[r] && reg_val_[r] == v) return r;
        }
        return -1;
    }

    int find_defined_reg(uint64_t v) const {
        int pool_r = find_pool_reg(v);
        if (pool_r >= 0) return pool_r;
        for (int r = 0; r < num_regs_; ++r) {
            if (reg_defined_[r] && reg_val_[r] == v) return r;
        }
        return -1;
    }

    // Emit a single verified op into a register (optionally admitting to pool)
    bool emit_single_op(
        uint64_t a,
        uint64_t b,
        uint8_t op,
        uint64_t expected_res,
        uint64_t protected_mask,
        const std::vector<uint64_t>& unsolved_targets,
        int step_idx,
        bool admit_to_pool,
        int& out_rd) {
        if (int existing = find_pool_reg(expected_res); existing >= 0) {
            out_rd = existing;
            last_used_[existing] = step_idx;
            return true;
        }
        int ri = find_defined_reg(a);
        int rj = find_defined_reg(b);
        if (ri < 0 || rj < 0) return false;
        uint64_t chk = 0;
        if (!apply_op_exact(reg_val_[ri], reg_val_[rj], op, limit_, chk) || chk != expected_res) {
            return false;
        }
        uint64_t pmask = protected_mask | (1ULL << ri) | (1ULL << rj);
        int rd = alloc_scratch_reg(pmask, unsolved_targets, /*allow_evict=*/true);
        if (rd < 0) return false;

        program_.push_back(santa2026::Instruction{op_char(op), ri, rj, rd});
        use_count_[ri]++;
        use_count_[rj]++;
        last_used_[ri] = step_idx;
        last_used_[rj] = step_idx;

        reg_val_[rd] = expected_res;
        reg_defined_[rd] = 1U;
        in_pool_[rd] = 0U;
        is_core_[rd] = (expected_res <= 16ULL) ? 1U : 0U;
        use_count_[rd] = 0;
        last_used_[rd] = step_idx;
        covered_vals_.insert(expected_res);

        if (admit_to_pool && find_pool_reg(expected_res) < 0) {
            in_pool_[rd] = 1U;
            enforce_pool_cap(protected_mask | (1ULL << rd), unsolved_targets);
        }
        out_rd = rd;
        return true;
    }

    // 3-tier coprime half-width bootstrap across Buckets 0, 1, 2, 3 (strictly <= 0.56*target_bits)
    void emit_bootstrap(const std::vector<uint64_t>& unsolved_targets) {
        int rd = -1;
        // Ensure 1 exists (1 op if not already in starting_values)
        if (find_pool_reg(1ULL) < 0) {
            int r0 = -1;
            for (int r = 0; r < num_regs_; ++r) {
                if (reg_defined_[r]) { r0 = r; break; }
            }
            if (r0 >= 0) {
                emit_single_op(reg_val_[r0], reg_val_[r0], OP_DIV, 1ULL, 0ULL, unsolved_targets, 0, true, rd);
            }
        }
        if (int r1 = find_pool_reg(1ULL); r1 >= 0) is_core_[r1] = 1U;

        auto try_add = [&](uint64_t a, uint64_t b, uint8_t op) -> bool {
            if (static_cast<int>(program_.size()) >= rcfg_.boot_ops) return false;
            uint64_t res = 0;
            if (!apply_op_exact(a, b, op, limit_, res)) return false;
            if (find_pool_reg(res) >= 0) return false;
            int out_r = -1;
            return emit_single_op(a, b, op, res, 0ULL, unsolved_targets, 0, true, out_r);
        };

        // Build small core atoms (2, 3, and 5 or 7 or 9)
        if (find_pool_reg(2ULL) < 0 && find_pool_reg(1ULL) >= 0) {
            try_add(1ULL, 1ULL, OP_ADD);
        }
        if (find_pool_reg(2ULL) >= 0 && find_pool_reg(1ULL) >= 0) {
            try_add(2ULL, 1ULL, OP_ADD);  // 3
        }
        if (rcfg_.boot_ops >= 5 && find_pool_reg(3ULL) >= 0 && find_pool_reg(2ULL) >= 0) {
            if ((rng_() & 1ULL) == 0ULL) try_add(3ULL, 2ULL, OP_ADD);  // 5
            else try_add(3ULL, 3ULL, OP_MUL);  // 9
        }
        if (rcfg_.boot_ops >= 6) {
            if (find_pool_reg(5ULL) >= 0 && find_pool_reg(2ULL) >= 0) try_add(5ULL, 2ULL, OP_ADD);  // 7
            else if (find_pool_reg(3ULL) >= 0 && find_pool_reg(2ULL) >= 0) try_add(3ULL, 2ULL, OP_ADD);  // 5
        }
        if (rcfg_.boot_ops >= 10 && rcfg_.boot_style != 3) {
            if (find_pool_reg(7ULL) >= 0 && find_pool_reg(3ULL) >= 0) {
                if ((rng_() & 1ULL) == 0ULL) try_add(7ULL, 4ULL, OP_ADD);
                else try_add(7ULL, 3ULL, OP_ADD);  // 10 or 11
            }
            if (find_pool_reg(5ULL) >= 0 && find_pool_reg(3ULL) >= 0 && (rng_() & 1ULL) == 0ULL) {
                try_add(5ULL, 3ULL, OP_MUL);  // 15
            }
        }

        // Grow smoothly across Buckets 1 -> 2 -> 3 (strictly sub-sqrt(T))
        int guard = 0;
        while (static_cast<int>(program_.size()) < rcfg_.boot_ops && guard++ < 64) {
            if (!emit_scale_growth_op(unsolved_targets, 0)) break;
        }
    }

    // Emit 1 sub-sqrt(T) coprime log-spaced op targeting the most under-filled bucket in {1, 2, 3}
    bool emit_scale_growth_op(const std::vector<uint64_t>& unsolved_targets, int step_idx) {
        auto pvals = pool_values();
        if (pvals.empty()) return false;
        std::sort(pvals.begin(), pvals.end());

        // Max allowed sub-sqrt scale (~0.55 * target_bits, capped at sqrt(L)*4)
        const double max_sub_log2 = std::min(
            std::log2(static_cast<double>(std::max<uint64_t>(4ULL, limit_))) * 0.54,
            static_cast<double>(b3_bits_) + 1.0);
        const uint64_t max_sub_val = (max_sub_log2 < 62.0)
            ? std::min<uint64_t>(limit_, static_cast<uint64_t>(std::ldexp(1.0, static_cast<int>(max_sub_log2) + 1)))
            : limit_;

        // Pick target bucket among {1, 2, 3} with lowest fill ratio (respecting reachability from cur_max)
        auto bcnt = bucket_counts();
        int cur_max_bits = 1;
        for (uint64_t v : pvals) {
            if (classify_bucket(v) <= 3) {
                cur_max_bits = std::max(cur_max_bits, bit_width64(v));
            }
        }
        int reachable_max_bits = std::min(b3_bits_ + 1, cur_max_bits * 2);

        const int bk_lo[4] = {1, 5, b1_bits_ + 1, b2_bits_ + 1};
        const int bk_hi[4] = {4, b1_bits_, b2_bits_, b3_bits_};

        int target_bk = 1;
        double lowest_fill = 1e9;
        for (int b = 1; b <= 3; ++b) {
            if (bk_lo[b] > reachable_max_bits) continue;
            double fill = static_cast<double>(bcnt[b]) / static_cast<double>(std::max(1, quota_[b]));
            // Slight bias toward filling smaller buckets first so multiplication can climb smoothly
            fill += 0.04 * static_cast<double>(b);
            if (fill < lowest_fill) {
                lowest_fill = fill;
                target_bk = b;
            }
        }

        // Choose a well-spaced log2 goal inside [bk_lo[target_bk], min(bk_hi[target_bk], reachable_max_bits)]
        double lo_l = static_cast<double>(bk_lo[target_bk]);
        double hi_l = static_cast<double>(std::min(bk_hi[target_bk], reachable_max_bits));
        if (hi_l < lo_l) hi_l = lo_l;

        std::vector<double> existing_logs;
        for (uint64_t v : pvals) {
            if (classify_bucket(v) == target_bk) {
                existing_logs.push_back(std::log2(static_cast<double>(std::max<uint64_t>(2ULL, v))));
            }
        }
        double log_goal = 0.5 * (lo_l + hi_l);
        if (!existing_logs.empty() && hi_l > lo_l + 0.5) {
            // Sample 7 candidate points in [lo_l, hi_l] and pick the one farthest from existing values
            double best_gap = -1.0;
            for (int s = 0; s < 7; ++s) {
                double cand = lo_l + (hi_l - lo_l) * (static_cast<double>(s) + 0.5) / 7.0;
                double min_g = 100.0;
                for (double ex : existing_logs) min_g = std::min(min_g, std::abs(cand - ex));
                min_g += static_cast<double>(rng_() & 255ULL) / 256.0 * 0.35;
                if (min_g > best_gap) {
                    best_gap = min_g;
                    log_goal = cand;
                }
            }
        } else {
            // When climbing into a new bucket, push toward upper half of reachable range
            log_goal = lo_l + (hi_l - lo_l) * (0.55 + 0.35 * (static_cast<double>(rng_() & 255ULL) / 256.0));
        }

        uint64_t best_a = 0, best_b = 0, best_res = 0;
        uint8_t best_op = OP_MUL;
        double best_sc = 1e18;
        const uint8_t ops[3] = {OP_MUL, OP_ADD, OP_SUB};

        for (size_t i = 0; i < pvals.size(); ++i) {
            for (size_t j = i; j < pvals.size(); ++j) {
                const uint64_t a = pvals[i];
                const uint64_t b = pvals[j];
                for (uint8_t op : ops) {
                    const uint64_t lhs = (op == OP_SUB) ? b : a;
                    const uint64_t rhs = (op == OP_SUB) ? a : b;
                    uint64_t res = 0;
                    if (!apply_op_exact(lhs, rhs, op, limit_, res)) continue;
                    if (res > max_sub_val || find_pool_reg(res) >= 0) continue;
                    double lr = std::log2(static_cast<double>(std::max<uint64_t>(1ULL, res)));
                    double dist = std::abs(lr - log_goal);
                    // Prefer odd / coprime values for D1/D2/D3 diversity!
                    double parity_pen = ((res & 1ULL) == 0ULL) ? 0.35 : 0.0;
                    double div3_pen = ((res % 3ULL) == 0ULL && res > 9ULL) ? 0.15 : 0.0;
                    // Strong penalty if landing too close to an existing pool entry
                    double crowd_pen = 0.0;
                    for (double ex : existing_logs) {
                        double g = std::abs(lr - ex);
                        if (g < 0.25) crowd_pen += 1.5;
                    }
                    double noise = static_cast<double>(rng_() & 1023ULL) / 1024.0 * 0.45;
                    double sc = dist + parity_pen + div3_pen + crowd_pen + noise;
                    if (sc < best_sc) {
                        best_sc = sc;
                        best_a = lhs; best_b = rhs; best_op = op; best_res = res;
                    }
                }
            }
        }
        if (best_res == 0ULL) return false;
        int rd = -1;
        return emit_single_op(best_a, best_b, best_op, best_res, 0ULL, unsolved_targets, step_idx, true, rd);
    }

    // Dry-run exact marginal op count of a candidate step chain against current P
    int count_marginal_ops(const std::vector<OpStep>& steps) const {
        std::unordered_set<uint64_t> avail;
        for (int r = 0; r < num_regs_; ++r) {
            if (in_pool_[r]) avail.insert(reg_val_[r]);
        }
        int cnt = 0;
        for (const auto& st : steps) {
            if (avail.count(st.res)) continue;
            if (!avail.count(st.a) || !avail.count(st.b)) return 999;
            uint64_t chk = 0;
            if (!apply_op_exact(st.a, st.b, st.op, limit_, chk) || chk != st.res) return 999;
            avail.insert(st.res);
            ++cnt;
        }
        return cnt;
    }

    // Score how many under-filled log-scale buckets this chain's intermediates enrich
    double score_bucket_enrichment(const std::vector<OpStep>& steps) const {
        auto bcnt = bucket_counts();
        double bonus = 0.0;
        for (const auto& st : steps) {
            if (find_pool_reg(st.res) >= 0) continue;
            int bk = classify_bucket(st.res);
            if (bcnt[bk] < quota_[bk]) {
                // Quarter-width (2) and half-width (3) are highest value for D2/D3 density
                double w = (bk == 2 || bk == 3) ? 1.0 : 0.5;
                bonus += w;
                bcnt[bk]++;
            }
        }
        return bonus;
    }

    // Exact in-place register allocation & emission of a verified chain producing target_val.
    // Strictly protects all required pool inputs and guarantees peak_live_regs <= max_peak_.
    // hot_vals holds intermediates shared by OTHER unsolved targets' top hits (priority admission!).
    bool emit_chain(
        const std::vector<OpStep>& raw_steps,
        uint64_t target_val,
        const std::vector<uint64_t>& unsolved_targets,
        int step_idx,
        const std::unordered_set<uint64_t>* hot_vals = nullptr) {
        if (find_pool_reg(target_val) >= 0) {
            covered_vals_.insert(target_val);
            return true;
        }

        // Filter out steps whose result is already in P
        std::vector<OpStep> steps;
        steps.reserve(raw_steps.size());
        std::unordered_set<uint64_t> avail;
        for (int r = 0; r < num_regs_; ++r) {
            if (in_pool_[r]) avail.insert(reg_val_[r]);
        }
        for (const auto& st : raw_steps) {
            if (avail.count(st.res)) continue;
            if (!avail.count(st.a) || !avail.count(st.b)) return false;
            uint64_t chk = 0;
            if (!apply_op_exact(st.a, st.b, st.op, limit_, chk) || chk != st.res) return false;
            avail.insert(st.res);
            steps.push_back(st);
        }

        if (steps.empty()) {
            return find_pool_reg(target_val) >= 0;
        }

        const int m = static_cast<int>(steps.size());

        // Identify pool inputs needed by steps[] and compute exact last-use per step
        uint64_t pool_input_mask = 0ULL;
        std::unordered_map<uint64_t, int> step_prod_idx;
        for (int k = 0; k < m; ++k) step_prod_idx[steps[k].res] = k;

        std::vector<int> last_use(static_cast<size_t>(m), -1);
        for (int k = 0; k < m; ++k) {
            auto mark_op = [&](uint64_t v) {
                auto it = step_prod_idx.find(v);
                if (it != step_prod_idx.end() && it->second < k) {
                    last_use[it->second] = std::max(last_use[it->second], k);
                } else {
                    int pr = find_pool_reg(v);
                    if (pr >= 0) pool_input_mask |= (1ULL << pr);
                }
            };
            mark_op(steps[k].a);
            mark_op(steps[k].b);
        }

        // Track live registers inside this chain (mapping value -> reg)
        std::unordered_map<uint64_t, int> val_to_reg;
        for (int r = 0; r < num_regs_; ++r) {
            if (in_pool_[r]) val_to_reg[reg_val_[r]] = r;
        }
        std::vector<int> step_reg(static_cast<size_t>(m), -1);
        uint64_t chain_live_mask = 0ULL;
        std::vector<int> produced_regs;
        produced_regs.reserve(static_cast<size_t>(m));

        for (int k = 0; k < m; ++k) {
            const auto& st = steps[k];
            auto ita = val_to_reg.find(st.a);
            auto itb = val_to_reg.find(st.b);
            if (ita == val_to_reg.end() || itb == val_to_reg.end()) return false;
            const int ri = ita->second;
            const int rj = itb->second;
            if (!reg_defined_[ri] || !reg_defined_[rj] ||
                reg_val_[ri] != st.a || reg_val_[rj] != st.b) {
                return false;
            }

            // Determine remaining pool inputs needed by steps[k+1..m-1]
            uint64_t future_pool_mask = 0ULL;
            for (int f = k + 1; f < m; ++f) {
                if (step_prod_idx.find(steps[f].a) == step_prod_idx.end()) {
                    int pr = find_pool_reg(steps[f].a);
                    if (pr >= 0) future_pool_mask |= (1ULL << pr);
                }
                if (step_prod_idx.find(steps[f].b) == step_prod_idx.end()) {
                    int pr = find_pool_reg(steps[f].b);
                    if (pr >= 0) future_pool_mask |= (1ULL << pr);
                }
            }

            // Can we reuse ri or rj via legal read-before-write self-overwrite?
            auto is_dead_chain_temp = [&](int r) -> bool {
                if (in_pool_[r]) return false;
                if (((chain_live_mask >> r) & 1ULL) == 0ULL) return false;
                for (int prev = 0; prev < k; ++prev) {
                    if (step_reg[prev] == r && last_use[prev] > k) return false;
                }
                return true;
            };

            const int cur_live_total = pool_size() + __builtin_popcountll(chain_live_mask);
            const auto bcnt = bucket_counts();
            int rd = -1;

            // Check if keeping a dead chain temp alive is worth a fresh reg
            bool ri_dead = is_dead_chain_temp(ri);
            bool rj_dead = (rj != ri) && is_dead_chain_temp(rj);

            auto want_keep_temp = [&](int r) -> bool {
                uint64_t v = reg_val_[r];
                if (find_pool_reg(v) >= 0) return false;
                if (hot_vals && hot_vals->count(v) > 0) return true;
                int bk = classify_bucket(v);
                return (bk <= 3 && bcnt[bk] < quota_[bk]);
            };

            // If close to max_peak_, prefer reusing a dead chain temp immediately!
            if (cur_live_total >= max_peak_ - 1) {
                if (ri_dead) rd = ri;
                else if (rj_dead) rd = rj;
            }
            // Also reuse dead temp if we don't want to admit it into P
            if (rd < 0 && ri_dead && !want_keep_temp(ri)) rd = ri;
            if (rd < 0 && rj_dead && !want_keep_temp(rj)) rd = rj;

            // Otherwise pick a free non-pool, non-chain-live register (respecting max_peak_)
            if (rd < 0) {
                uint64_t prot = future_pool_mask | chain_live_mask | (1ULL << ri) | (1ULL << rj);
                if (cur_live_total < max_peak_) {
                    rd = alloc_scratch_reg(prot, unsolved_targets, /*allow_evict=*/false);
                }
                if (rd < 0 && ri_dead) rd = ri;
                if (rd < 0 && rj_dead) rd = rj;
                if (rd < 0) {
                    // Evict one non-protected pool register (note: ri/rj can still be read before rd is written,
                    // so we only protect future_pool_mask | chain_live_mask!)
                    uint64_t evict_prot = future_pool_mask | chain_live_mask;
                    rd = alloc_scratch_reg(evict_prot, unsolved_targets, /*allow_evict=*/true);
                }
            }
            if (rd < 0) return false;

            // Emit instruction (reads ri, rj BEFORE writing rd)
            uint64_t chk = 0;
            if (!apply_op_exact(reg_val_[ri], reg_val_[rj], st.op, limit_, chk) || chk != st.res) {
                return false;
            }
            program_.push_back(santa2026::Instruction{op_char(st.op), ri, rj, rd});
            use_count_[ri]++;
            use_count_[rj]++;
            last_used_[ri] = step_idx;
            last_used_[rj] = step_idx;

            // Clear old mapping if rd held an earlier value
            if (reg_defined_[rd]) {
                auto old_it = val_to_reg.find(reg_val_[rd]);
                if (old_it != val_to_reg.end() && old_it->second == rd) {
                    val_to_reg.erase(old_it);
                }
            }
            in_pool_[rd] = 0U;
            reg_val_[rd] = st.res;
            reg_defined_[rd] = 1U;
            is_core_[rd] = (st.res <= 16ULL) ? 1U : 0U;
            use_count_[rd] = 0;
            last_used_[rd] = step_idx;
            covered_vals_.insert(st.res);

            step_reg[k] = rd;
            val_to_reg[st.res] = rd;
            produced_regs.push_back(rd);

            // Recompute chain_live_mask for steps[0..k] still needed by steps[k+1..m-1]
            chain_live_mask = 0ULL;
            for (int p = 0; p <= k; ++p) {
                if (last_use[p] > k && step_reg[p] >= 0 && !in_pool_[step_reg[p]]) {
                    chain_live_mask |= (1ULL << step_reg[p]);
                }
            }
        }

        // Post-emission admission:
        //  1. Priority-admit ALL surviving hot intermediates (shared by other unsolved targets!)
        //  2. Admit surviving sub-sqrt intermediates (Buckets 0..3) if under quota / pool < p_cap_,
        //     OR roll 1 fresh intermediate into a full bucket by replacing a stale (low-use) entry!
        //  3. Strictly cap Bucket 4 (target-scale anchors) at quota_[4].
        uint64_t new_prot = 0ULL;
        int target_reg = -1;
        for (int r : produced_regs) {
            if (reg_defined_[r] && reg_val_[r] == target_val) {
                target_reg = r;
                break;
            }
        }

        auto bcnt = bucket_counts();
        int rolled_fresh = 0;

        for (int r : produced_regs) {
            if (r == target_reg || in_pool_[r] || !reg_defined_[r]) continue;
            uint64_t v = reg_val_[r];
            if (find_pool_reg(v) >= 0) continue;
            int bk = classify_bucket(v);
            if (bk > 3) continue;

            const bool is_hot = (hot_vals != nullptr && hot_vals->count(v) > 0);
            if (is_hot || bcnt[bk] < quota_[bk] || pool_size() < p_cap_) {
                in_pool_[r] = 1U;
                bcnt[bk]++;
                new_prot |= (1ULL << r);
                if (is_hot) {
                    // Boost use_count so hot shared intermediates stay pinned for upcoming targets!
                    use_count_[r] += 3;
                }
            } else if (rolled_fresh < 1 && (bk == 2 || bk == 3)) {
                // Continuous Rolling Pool: replace 1 stale low-use entry in the same bucket!
                int stale = pick_stale_victim_in_bucket(bk, new_prot, step_idx);
                if (stale >= 0) {
                    in_pool_[stale] = 0U;
                    in_pool_[r] = 1U;
                    new_prot |= (1ULL << r);
                    ++rolled_fresh;
                }
            }
        }

        // Admit target_val: always if in Buckets 0..3; if Bucket 4, enforce strict bcnt[4] <= quota_[4]!
        if (target_reg >= 0 && find_pool_reg(target_val) < 0) {
            int tbk = classify_bucket(target_val);
            if (tbk <= 3) {
                in_pool_[target_reg] = 1U;
                bcnt[tbk]++;
                new_prot |= (1ULL << target_reg);
            } else {
                in_pool_[target_reg] = 1U;
                bcnt[4]++;
                new_prot |= (1ULL << target_reg);
                while (bcnt[4] > quota_[4]) {
                    int ev4 = pick_eviction_victim_in_bucket(4, 0ULL, unsolved_targets);
                    if (ev4 < 0) break;
                    in_pool_[ev4] = 0U;
                    bcnt[4]--;
                }
            }
        }

        enforce_pool_cap(new_prot, unsolved_targets);
        return covered_vals_.count(target_val) > 0;
    }

    // 100%-guaranteed ceiling-safe constructive fallback (binary/quotient chain, <= 3 scratch regs)
    bool emit_guaranteed_fallback(
        uint64_t target_val,
        const std::vector<uint64_t>& unsolved_targets,
        int step_idx) {
        if (find_pool_reg(target_val) >= 0) {
            covered_vals_.insert(target_val);
            return true;
        }
        // Ensure 1 is in a live register
        int r1 = find_defined_reg(1ULL);
        if (r1 < 0) {
            int r0 = -1;
            for (int r = 0; r < num_regs_; ++r) {
                if (reg_defined_[r]) { r0 = r; break; }
            }
            if (r0 < 0) return false;
            if (!emit_single_op(reg_val_[r0], reg_val_[r0], OP_DIV, 1ULL, 0ULL, unsolved_targets, step_idx, true, r1)) {
                return false;
            }
        }
        if (target_val == 1ULL) {
            covered_vals_.insert(1ULL);
            return true;
        }

        // Helper: build any val >= 1 into a scratch reg via exact binary double-and-add (never overflows val <= L!)
        auto build_binary = [&](uint64_t val, uint64_t prot_mask, int& out_r) -> bool {
            if (int ex = find_defined_reg(val); ex >= 0) {
                out_r = ex;
                return true;
            }
            int bw = bit_width64(val);
            // Initialize acc from r1 (MSB is always 1)
            int acc = alloc_scratch_reg(prot_mask | (1ULL << r1), unsolved_targets, true);
            if (acc < 0) return false;
            // Start with bit bw-2
            bool acc_init = false;
            uint64_t cur = 1ULL;
            for (int b = bw - 2; b >= 0; --b) {
                int src = acc_init ? acc : r1;
                program_.push_back(santa2026::Instruction{'+', src, src, acc});
                cur = cur + cur;
                reg_val_[acc] = cur;
                reg_defined_[acc] = 1U;
                in_pool_[acc] = 0U;
                covered_vals_.insert(cur);
                acc_init = true;

                if (((val >> b) & 1ULL) != 0ULL) {
                    program_.push_back(santa2026::Instruction{'+', acc, r1, acc});
                    cur = cur + 1ULL;
                    reg_val_[acc] = cur;
                    covered_vals_.insert(cur);
                }
            }
            out_r = acc;
            return cur == val;
        };

        // Try 1-level quotient split using best pool entry p near sqrt(target_val) to cut op count in half!
        int best_p_reg = -1;
        uint64_t half_t = isqrt64(target_val);
        double best_dist = 1e18;
        for (int r = 0; r < num_regs_; ++r) {
            if (!in_pool_[r]) continue;
            uint64_t pv = reg_val_[r];
            if (pv < 4ULL || pv >= target_val) continue;
            double d = std::abs(std::log2(static_cast<double>(pv)) -
                                std::log2(static_cast<double>(std::max<uint64_t>(2ULL, half_t))));
            if (d < best_dist) {
                best_dist = d;
                best_p_reg = r;
            }
        }

        if (best_p_reg >= 0 && best_dist < 12.0) {
            uint64_t pv = reg_val_[best_p_reg];
            uint64_t q = target_val / pv;
            uint64_t rem = target_val - q * pv;
            uint64_t prot = (1ULL << r1) | (1ULL << best_p_reg);
            int rq = -1;
            if (build_binary(q, prot, rq)) {
                int rprod = (in_pool_[rq] || rq == r1 || rq == best_p_reg)
                    ? alloc_scratch_reg(prot | (1ULL << rq), unsolved_targets, true)
                    : rq;
                if (rprod >= 0) {
                    uint64_t prod = q * pv;
                    program_.push_back(santa2026::Instruction{'*', rq, best_p_reg, rprod});
                    reg_val_[rprod] = prod;
                    reg_defined_[rprod] = 1U;
                    in_pool_[rprod] = 0U;
                    covered_vals_.insert(prod);

                    if (rem == 0ULL) {
                        if (find_pool_reg(target_val) < 0) {
                            in_pool_[rprod] = 1U;
                            enforce_pool_cap(1ULL << rprod, unsolved_targets);
                        }
                        return true;
                    }
                    int rrem = -1;
                    if (build_binary(rem, (1ULL << r1) | (1ULL << rprod), rrem)) {
                        program_.push_back(santa2026::Instruction{'+', rprod, rrem, rprod});
                        reg_val_[rprod] = target_val;
                        covered_vals_.insert(target_val);
                        if (find_pool_reg(target_val) < 0) {
                            in_pool_[rprod] = 1U;
                            enforce_pool_cap(1ULL << rprod, unsolved_targets);
                        }
                        return true;
                    }
                }
            }
        }

        // Pure binary fallback (100% safe!)
        int r_out = -1;
        if (!build_binary(target_val, 0ULL, r_out)) return false;
        if (find_pool_reg(target_val) < 0) {
            in_pool_[r_out] = 1U;
            enforce_pool_cap(1ULL << r_out, unsolved_targets);
        }
        return true;
    }

    // Exact backward-liveness dead-instruction pruner
    static std::vector<santa2026::Instruction> prune_dead_instructions(
        const santa2026::Puzzle& puzzle,
        std::vector<santa2026::Instruction> prog) {
        const int num_regs = std::min(puzzle.registers, kMaxPool);
        std::unordered_set<int64_t> target_set(puzzle.targets.begin(), puzzle.targets.end());

        for (int pass = 0; pass < 4; ++pass) {
            const int n = static_cast<int>(prog.size());
            if (n == 0) break;

            // Forward replay to mark which steps first cover a target
            std::vector<int64_t> rv(static_cast<size_t>(num_regs), 0);
            std::unordered_set<int64_t> seen;
            for (size_t i = 0; i < puzzle.starting_values.size() && i < static_cast<size_t>(num_regs); ++i) {
                rv[i] = puzzle.starting_values[i];
                seen.insert(rv[i]);
            }
            std::vector<uint8_t> covers_new_target(static_cast<size_t>(n), 0U);
            for (int t = 0; t < n; ++t) {
                const auto& ins = prog[t];
                uint64_t res = 0;
                uint8_t op = (ins.op == '+') ? OP_ADD : (ins.op == '-') ? OP_SUB : (ins.op == '*') ? OP_MUL : OP_DIV;
                if (!apply_op_exact(static_cast<uint64_t>(rv[ins.i]),
                                    static_cast<uint64_t>(rv[ins.j]),
                                    op, static_cast<uint64_t>(puzzle.value_limit), res)) {
                    return prog;
                }
                rv[ins.d] = static_cast<int64_t>(res);
                if (target_set.count(rv[ins.d]) && !seen.count(rv[ins.d])) {
                    covers_new_target[t] = 1U;
                    seen.insert(rv[ins.d]);
                }
            }

            // Backward liveness pass
            uint64_t live = 0ULL;
            std::vector<uint8_t> keep(static_cast<size_t>(n), 0U);
            int dropped = 0;
            for (int t = n - 1; t >= 0; --t) {
                const auto& ins = prog[t];
                const uint64_t bd = 1ULL << ins.d;
                if (covers_new_target[t] || ((live & bd) != 0ULL)) {
                    keep[t] = 1U;
                    live &= ~bd;
                    live |= (1ULL << ins.i) | (1ULL << ins.j);
                } else {
                    ++dropped;
                }
            }
            if (dropped == 0) break;

            std::vector<santa2026::Instruction> next;
            next.reserve(static_cast<size_t>(n - dropped));
            for (int t = 0; t < n; ++t) {
                if (keep[t]) next.push_back(prog[t]);
            }
            prog = std::move(next);
        }
        return prog;
    }

private:
    int alloc_scratch_reg(
        uint64_t protected_mask,
        const std::vector<uint64_t>& unsolved_targets,
        bool allow_evict) {
        // 1. Prefer never-defined or non-pool free register
        for (int r = 0; r < num_regs_; ++r) {
            if (!in_pool_[r] && !reg_defined_[r] && ((protected_mask >> r) & 1ULL) == 0ULL) {
                return r;
            }
        }
        for (int r = 0; r < num_regs_; ++r) {
            if (!in_pool_[r] && ((protected_mask >> r) & 1ULL) == 0ULL) {
                return r;
            }
        }
        if (!allow_evict) return -1;
        // 2. Evict lowest-priority non-protected pool register
        int ev = pick_eviction_victim(protected_mask, unsolved_targets);
        if (ev >= 0) in_pool_[ev] = 0U;
        return ev;
    }

    int pick_stale_victim_in_bucket(int bk, uint64_t protected_mask, int step_idx) const {
        int best_r = -1;
        double lowest_score = 1e18;
        for (int r = 0; r < num_regs_; ++r) {
            if (!in_pool_[r] || is_core_[r]) continue;
            if (((protected_mask >> r) & 1ULL) != 0ULL) continue;
            if (classify_bucket(reg_val_[r]) != bk) continue;
            // Only roll out genuinely stale entries (not used in recent 3 steps and low use count)
            if (step_idx - last_used_[r] < 3) continue;
            double sc = 8.0 * static_cast<double>(use_count_[r]) + 1.2 * static_cast<double>(last_used_[r]);
            if (sc < lowest_score) {
                lowest_score = sc;
                best_r = r;
            }
        }
        return best_r;
    }

    int pick_eviction_victim_in_bucket(
        int only_bucket,
        uint64_t protected_mask,
        const std::vector<uint64_t>& unsolved_targets) const {
        int best_r = -1;
        double lowest_keep_score = 1e18;
        for (int r = 0; r < num_regs_; ++r) {
            if (!in_pool_[r]) continue;
            if (((protected_mask >> r) & 1ULL) != 0ULL) continue;
            if (classify_bucket(reg_val_[r]) != only_bucket) continue;
            uint64_t v = reg_val_[r];
            double score = 0.0;
            if (only_bucket == 4 && !unsolved_targets.empty()) {
                uint64_t min_diff = ~0ULL;
                for (uint64_t ut : unsolved_targets) {
                    uint64_t d = (ut > v) ? (ut - v) : (v - ut);
                    if (d < min_diff) min_diff = d;
                }
                int dbits = bit_width64(std::max<uint64_t>(1ULL, min_diff));
                score += 3.0 * static_cast<double>(std::max(0, target_bits_ - dbits));
                // Also reward spacing from other Bucket-4 anchors so anchors cover the whole target span
                uint64_t min_peer = ~0ULL;
                for (int r2 = 0; r2 < num_regs_; ++r2) {
                    if (r2 == r || !in_pool_[r2] || classify_bucket(reg_val_[r2]) != 4) continue;
                    uint64_t d = (reg_val_[r2] > v) ? (reg_val_[r2] - v) : (v - reg_val_[r2]);
                    if (d < min_peer) min_peer = d;
                }
                if (min_peer != ~0ULL) {
                    score += 0.5 * static_cast<double>(bit_width64(std::max<uint64_t>(1ULL, min_peer)));
                }
            }
            score += 0.5 * static_cast<double>(last_used_[r]);
            if (score < lowest_keep_score) {
                lowest_keep_score = score;
                best_r = r;
            }
        }
        return best_r;
    }

    int pick_eviction_victim(
        uint64_t protected_mask,
        const std::vector<uint64_t>& unsolved_targets) const {
        auto bcnt = bucket_counts();
        bool any_overflow = false;
        for (int b = 0; b < 5; ++b) {
            if (bcnt[b] > quota_[b]) any_overflow = true;
        }

        // Precompute log2 values of pool entries per bucket for spacing score
        std::array<std::vector<double>, 5> bk_logs;
        for (int r = 0; r < num_regs_; ++r) {
            if (in_pool_[r]) {
                int bk = classify_bucket(reg_val_[r]);
                bk_logs[bk].push_back(std::log2(static_cast<double>(std::max<uint64_t>(1ULL, reg_val_[r]))));
            }
        }

        int best_r = -1;
        double lowest_keep_score = 1e18;

        for (int r = 0; r < num_regs_; ++r) {
            if (!in_pool_[r]) continue;
            if (((protected_mask >> r) & 1ULL) != 0ULL) continue;
            int bk = classify_bucket(reg_val_[r]);
            if (any_overflow && bcnt[bk] <= quota_[bk]) continue;

            double score = 0.0;
            uint64_t v = reg_val_[r];

            // Strongly prefer keeping 1 and small core primes
            if (v == 1ULL) score += 200.0;
            else if (v == 2ULL || v == 3ULL) score += 80.0;
            else if (is_core_[r]) score += 30.0;

            // Usage and recency
            score += 6.0 * static_cast<double>(std::min(use_count_[r], 10));
            score += 0.8 * static_cast<double>(last_used_[r]);

            // Bucket-specific value
            if (bk == 4 && !unsolved_targets.empty()) {
                // Keep target-scale values that are closest to STILL-UNSOLVED targets!
                uint64_t min_diff = ~0ULL;
                for (uint64_t ut : unsolved_targets) {
                    uint64_t d = (ut > v) ? (ut - v) : (v - ut);
                    if (d < min_diff) min_diff = d;
                }
                int dbits = bit_width64(std::max<uint64_t>(1ULL, min_diff));
                // Closer (fewer diff bits) => higher keep score
                score += 2.5 * static_cast<double>(std::max(0, target_bits_ - dbits));
            } else {
                // Spacing bonus: evict crowded values that sit right next to another value in the same bucket
                double lv = std::log2(static_cast<double>(std::max<uint64_t>(1ULL, v)));
                double min_gap = 10.0;
                int same_cnt = 0;
                for (double other : bk_logs[bk]) {
                    double g = std::abs(lv - other);
                    if (g < 1e-9 && same_cnt == 0) { same_cnt = 1; continue; }
                    if (g < min_gap) min_gap = g;
                }
                score += 12.0 * std::min(min_gap, 2.0);
            }

            // Overflow pressure
            if (bcnt[bk] > quota_[bk]) {
                score -= 15.0 * static_cast<double>(bcnt[bk] - quota_[bk]);
            }

            if (score < lowest_keep_score) {
                lowest_keep_score = score;
                best_r = r;
            }
        }

        // Fallback if all overflowing regs were protected
        if (best_r < 0 && any_overflow) {
            for (int r = 0; r < num_regs_; ++r) {
                if (!in_pool_[r]) continue;
                if (((protected_mask >> r) & 1ULL) != 0ULL) continue;
                return r;
            }
        }
        return best_r;
    }

    void enforce_pool_cap(uint64_t protected_mask, const std::vector<uint64_t>& unsolved_targets) {
        while (pool_size() > p_cap_) {
            int ev = pick_eviction_victim(protected_mask, unsolved_targets);
            if (ev < 0) ev = pick_eviction_victim(0ULL, unsolved_targets);
            if (ev < 0) break;
            in_pool_[ev] = 0U;
        }
    }

    santa2026::Puzzle puzzle_;
    uint64_t limit_;
    int num_regs_;
    RolloutConfig rcfg_;
    std::mt19937_64 rng_;

    int p_cap_ = 42;
    int max_peak_ = 47;
    int target_bits_ = 60;
    int b1_bits_ = 10;
    int b2_bits_ = 20;
    int b3_bits_ = 33;
    std::array<int, 5> quota_{6, 7, 12, 10, 7};

    std::vector<uint64_t> reg_val_;
    std::vector<uint8_t> reg_defined_;
    std::vector<uint8_t> in_pool_;
    std::vector<uint8_t> is_core_;
    std::vector<int> use_count_;
    std::vector<int> last_used_;

    std::vector<santa2026::Instruction> program_;
    std::unordered_set<uint64_t> covered_vals_;
};

}  // namespace rolling_synth
