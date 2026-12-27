#include "basis_solver.hpp"
#include "exact_c3_table.hpp"
#include "target_synth.hpp"
#include "verifier.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_tests_passed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

int64_t replay_ops(const std::vector<int64_t>& init_vals,
                   const std::vector<int>& init_regs,
                   int64_t limit,
                   const std::vector<santa2026::Instruction>& ops,
                   int out_reg) {
    std::array<int64_t, santa2026::kMaxRegisters> regs{};
    uint64_t mask = 0;
    for (std::size_t i = 0; i < init_vals.size(); ++i) {
        regs[static_cast<std::size_t>(init_regs[i])] = init_vals[i];
        mask |= (uint64_t{1} << init_regs[i]);
    }
    for (const auto& ins : ops) {
        check((mask & (uint64_t{1} << ins.i)) != 0, "replay: reg i undefined");
        check((mask & (uint64_t{1} << ins.j)) != 0, "replay: reg j undefined");
        const int64_t a = regs[static_cast<std::size_t>(ins.i)];
        const int64_t b = regs[static_cast<std::size_t>(ins.j)];
        int64_t v = 0;
        if (ins.op == '+') check(dense_pool::safe_add(a, b, limit, v), "replay: add overflow");
        else if (ins.op == '-') check(dense_pool::safe_sub(a, b, v), "replay: sub underflow");
        else if (ins.op == '*') check(dense_pool::safe_mul(a, b, limit, v), "replay: mul overflow");
        else if (ins.op == '/') {
            check(b > 0 && (a % b) == 0, "replay: non-exact div");
            v = a / b;
        } else {
            check(false, "replay: invalid op");
        }
        check(v >= 1 && v <= limit, "replay: out of bounds");
        regs[static_cast<std::size_t>(ins.d)] = v;
        mask |= (uint64_t{1} << ins.d);
    }
    check((mask & (uint64_t{1} << out_reg)) != 0, "replay: out_reg undefined");
    return regs[static_cast<std::size_t>(out_reg)];
}

void test_int128_overflow_safety() {
    const int64_t lim = (int64_t{1} << 60) - 1;
    int64_t out = 0;
    check(!dense_pool::safe_add(lim, 1, lim, out), "add overflow above limit");
    check(dense_pool::safe_add(lim - 5, 5, lim, out) && out == lim, "add exact limit");
    check(!dense_pool::safe_mul(int64_t{1} << 35, int64_t{1} << 35, lim, out), "mul 128-bit overflow");
    check(dense_pool::safe_mul(int64_t{1} << 30, (int64_t{1} << 30) - 1, lim, out), "mul inside limit");
    check(!dense_pool::safe_sub(10, 10, out), "sub zero rejected");
    check(!dense_pool::safe_sub(9, 10, out), "sub negative rejected");
    check(!dense_pool::safe_div_nontrivial(10, 3, out), "non-exact div rejected");
    check(!dense_pool::safe_div_nontrivial(10, 1, out), "div by 1 rejected");
    check(dense_pool::safe_div_nontrivial(35, 7, out) && out == 5, "exact div ok");
    std::printf("[PASS] 1. test_int128_overflow_safety\n");
    ++g_tests_passed;
}

void test_c3_table_exact_reconstruction() {
    const std::vector<int64_t> pvals = {2, 3, 5, 11, 29, 97, 313, 1009};
    const std::vector<int> pregs = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<int> scratch = {8, 9, 10, 11};
    const int64_t lim = (int64_t{1} << 50);

    dense_pool::ExactC3Table tbl;
    tbl.build(pvals, pregs, lim, 21, true, true);
    check(tbl.c1_end > tbl.c1_begin, "C1 populated");
    check(tbl.c2_end > tbl.c2_begin, "C2 populated");
    check(tbl.c3_entries > 1000, "C3 populated");

    int checked_c0 = 0, checked_c1 = 0, checked_c2 = 0, checked_chain = 0, checked_tree = 0;
    for (std::size_t slot = 0; slot < tbl.table_cap; ++slot) {
        if (tbl.keys[slot] == 0ULL) continue;
        const int64_t v = static_cast<int64_t>(tbl.keys[slot]);
        const uint32_t m = tbl.meta[slot];
        const uint32_t tag = m & dense_pool::kMetaTagMask;
        bool sample = false;
        if (tag == dense_pool::kMetaTagSmall) {
            const uint8_t c = tbl.cost_of_meta(m);
            if (c == 0 && checked_c0 < 20) { ++checked_c0; sample = true; }
            else if (c == 1 && checked_c1 < 50) { ++checked_c1; sample = true; }
            else if (c == 2 && checked_c2 < 100) { ++checked_c2; sample = true; }
        } else if (tag == dense_pool::kMetaTagC3Chain && checked_chain < 150) {
            ++checked_chain; sample = true;
        } else if (tag == dense_pool::kMetaTagC3Tree && checked_tree < 150) {
            ++checked_tree; sample = true;
        }
        if (sample) {
            std::vector<santa2026::Instruction> ops;
            const int r = tbl.emit_meta(m, scratch, 0, -1, ops);
            check(static_cast<int>(ops.size()) == static_cast<int>(tbl.cost_of_meta(m)),
                  "emitted op count matches cost");
            const int64_t got = replay_ops(pvals, pregs, lim, ops, r);
            check(got == v, "emitted meta replays to exact stored value");
        }
    }
    check(checked_c0 == 8 && checked_c1 > 20 && checked_c2 > 50 &&
          checked_chain > 100 && checked_tree > 100, "all meta kinds tested");
    std::printf("[PASS] 2. test_c3_table_exact_reconstruction (c0=%d c1=%d c2=%d chain=%d tree=%d)\n",
                checked_c0, checked_c1, checked_c2, checked_chain, checked_tree);
    ++g_tests_passed;
}

void test_qr_mitm_and_dedup() {
    const std::vector<int64_t> pvals = {3, 7, 13, 31, 101, 1009, 10007, 100003};
    const std::vector<int> pregs = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<int> scratch = {8, 9, 10};  // ONLY 3 scratch regs!
    const int64_t lim = (int64_t{1} << 55);

    dense_pool::ExactC3Table tbl;
    tbl.build(pvals, pregs, lim, 21, true, true);
    dense_pool::TargetSynthesizer synth(tbl, 3);

    // u = 100003 + 10007 = 110010 (C1), T = u*u + u (triple dedup: u == q == r!)
    const int64_t u = 100003 + 10007;
    const int64_t T_dedup = u * u + u;
    auto rec = synth.synthesize(T_dedup, true);
    check(rec.valid(), "dedup QR valid");
    check(rec.cost <= 3, "triple dedup QR uses <= 3 ops");
    std::vector<santa2026::Instruction> ops;
    const int out_r = dense_pool::compile_recipe(tbl, rec, scratch, 0, -1, ops);
    check(static_cast<int>(ops.size()) == rec.cost, "dedup compiled op count matches");
    check(replay_ops(pvals, pregs, lim, ops, out_r) == T_dedup, "dedup replays exact");

    // General QR: (100003*1009 + 10007) * 31 + (101*13 + 7)
    const int64_t T_gen = (100003LL * 1009LL + 10007LL) * 31LL + (101LL * 13LL + 7LL);
    auto rec2 = synth.synthesize(T_gen, true);
    check(rec2.valid(), "general QR valid");
    std::vector<santa2026::Instruction> ops2;
    const int out_r2 = dense_pool::compile_recipe(tbl, rec2, scratch, 0, -1, ops2);
    check(replay_ops(pvals, pregs, lim, ops2, out_r2) == T_gen, "general QR replays exact");
    std::printf("[PASS] 3. test_qr_mitm_and_dedup (dedup_ops=%d, gen_ops=%d)\n", rec.cost, rec2.cost);
    ++g_tests_passed;
}

void test_overshoot_div_lift() {
    const std::vector<int64_t> pvals = {2, 3, 5, 7, 100003, 1000003};
    const std::vector<int> pregs = {0, 1, 2, 3, 4, 5};
    const std::vector<int> scratch = {6, 7, 8, 9};
    // Construct T such that 3*T = 1000003 * 100003 + 2 (easy 2-op C2 value!), while T itself is ugly
    const int64_t prod3 = 1000003LL * 100003LL + 2LL;  // 100003300011 -> divisible by 3!
    check((prod3 % 3) == 0, "test value divisible by 3");
    const int64_t T = prod3 / 3;
    const int64_t lim = prod3 + 1000;  // ~3x headroom -> overshoot by 3 legal!

    dense_pool::ExactC3Table tbl;
    tbl.build(pvals, pregs, lim, 20, true, true);
    dense_pool::TargetSynthesizer synth(tbl, 4);
    dense_pool::SynthTelemetry telem;
    auto rec = synth.synthesize(T, true, &telem);
    check(rec.valid() && rec.cost <= 3, "overshoot finds <= 3-op solution (C2 / 3)");
    std::vector<santa2026::Instruction> ops;
    const int out_r = dense_pool::compile_recipe(tbl, rec, scratch, 0, -1, ops);
    check(replay_ops(pvals, pregs, lim, ops, out_r) == T, "overshoot replays exact and <= limit");
    std::printf("[PASS] 4. test_overshoot_div_lift (cost=%d)\n", rec.cost);
    ++g_tests_passed;
}

void test_factor_down_lift() {
    const std::vector<int64_t> pvals = {2, 3, 5, 7, 100003, 1000003, 999983};
    const std::vector<int> pregs = {0, 1, 2, 3, 4, 5, 6};
    const std::vector<int> scratch = {7, 8, 9, 10};
    // T = 7 * (1000003 * 999983 + 100003), tight L = T + 5 (L/T = 1.000000000001x!)
    const int64_t T = 7LL * (1000003LL * 999983LL + 100003LL);
    const int64_t lim = T + 5;

    dense_pool::ExactC3Table tbl;
    tbl.build(pvals, pregs, lim, 20, true, true);
    dense_pool::TargetSynthesizer synth(tbl, 4);
    auto rec = synth.synthesize(T, true);
    check(rec.valid() && rec.cost <= 3, "factor-down finds <= 3-op recipe under tight L/T");
    std::vector<santa2026::Instruction> ops;
    const int out_r = dense_pool::compile_recipe(tbl, rec, scratch, 0, -1, ops);
    check(replay_ops(pvals, pregs, lim, ops, out_r) == T, "factor-down replays exact");
    std::printf("[PASS] 5. test_factor_down_lift (cost=%d)\n", rec.cost);
    ++g_tests_passed;
}

void test_near_shift_and_overshoot_on_delta() {
    // Tight L/T = 1.0001x (ind60 regime), anchor p_hi is close to T, Delta = T - p_hi has 3*Delta in C2!
    const int64_t p_hi = 100000000000000000LL;  // 1e17 (~57 bits)
    const int64_t prod3 = 1000003LL * 100003LL + 2LL;  // divisible by 3
    const int64_t delta = prod3 / 3;
    const int64_t T = p_hi + delta;
    const int64_t lim = T + 1000;  // tight L/T ~ 1.00000000000001x!

    const std::vector<int64_t> pvals = {2, 3, 5, 7, 100003, 1000003, p_hi};
    const std::vector<int> pregs = {0, 1, 2, 3, 4, 5, 6};
    const std::vector<int> scratch = {7, 8, 9, 10};

    dense_pool::ExactC3Table tbl;
    tbl.build(pvals, pregs, lim, 20, true, true);
    dense_pool::TargetSynthesizer synth(tbl, 4);
    auto rec = synth.synthesize(T, true);
    check(rec.valid() && rec.cost <= 4, "shift + overshoot on delta finds <= 4-op recipe on tight ind60");
    std::vector<santa2026::Instruction> ops;
    const int out_r = dense_pool::compile_recipe(tbl, rec, scratch, 0, -1, ops);
    check(replay_ops(pvals, pregs, lim, ops, out_r) == T, "shift+overshoot replays exact <= limit");
    std::printf("[PASS] 6. test_near_shift_and_overshoot_on_delta (cost=%d)\n", rec.cost);
    ++g_tests_passed;
}

void test_two_stage_cascaded_qr_scratch_bound() {
    const std::vector<int64_t> pvals = {2, 3, 5, 7, 13, 37, 101, 1009, 10007, 100003, 1000003};
    const std::vector<int> pregs = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const std::vector<int> scratch = {11, 12, 13, 14};  // 4 scratch regs
    const int64_t lim = (int64_t{1} << 60);

    dense_pool::ExactC3Table tbl;
    tbl.build(pvals, pregs, lim, 22, true, true);
    dense_pool::TargetSynthesizer synth(tbl, 4);

    // 59-bit pseudorandom target requiring cascaded QR or deep QR
    const int64_t T = 412345678901234567LL;
    auto rec = synth.synthesize(T, true);
    check(rec.valid(), "cascaded/deep QR solves 59-bit target");
    check(dense_pool::recipe_scratch_needed(tbl, rec) <= 4, "scratch needed <= 4");
    std::vector<santa2026::Instruction> ops;
    const int out_r = dense_pool::compile_recipe(tbl, rec, scratch, 0, -1, ops);
    check(replay_ops(pvals, pregs, lim, ops, out_r) == T, "cascaded QR replays exact");
    std::printf("[PASS] 7. test_two_stage_cascaded_qr_scratch_bound (cost=%d)\n", rec.cost);
    ++g_tests_passed;
}

void test_leaf_replacement_and_dead_op_pruning() {
    santa2026::Puzzle pz;
    pz.id = "unit_leaf";
    pz.starting_values = {17, 29};
    pz.targets = {46, 29 * 17 + 17};
    pz.value_limit = 1000000;
    pz.registers = 48;

    auto spec = dense_pool::build_universal_basis(pz, 12, 0, 12345ULL);
    check(spec.size() == 12, "basis built to size 12");
    auto leaves = dense_pool::find_basis_leaves(spec);
    check(!leaves.empty(), "basis has leaves");
    const int leaf = leaves[0];
    const int sa = (leaf == 0) ? 1 : 0;
    const int sb = (leaf == 1) ? 2 : 1;
    const int64_t nv = spec.vals[static_cast<std::size_t>(sa)] + spec.vals[static_cast<std::size_t>(sb)];
    check(dense_pool::replace_leaf_in_basis(spec, leaf, '+', sa, sb, nv), "leaf swap succeeded");
    check(spec.size() == 12, "basis size preserved after leaf swap");

    // Append actual target ops + 2 dead ops, verify dead_op_pruning strips dead ops & preserves validity
    std::vector<santa2026::Instruction> prog = spec.ops;
    prog.push_back(santa2026::Instruction{'+', 0, 1, 20});       // 46 (target 1)
    prog.push_back(santa2026::Instruction{'*', 0, 1, 21});       // 493
    prog.push_back(santa2026::Instruction{'+', 21, 0, 22});      // 510 (target 2)
    prog.push_back(santa2026::Instruction{'+', 20, 22, 23});     // DEAD op
    const auto pruned = dense_pool::prune_dead_ops(pz, prog);
    check(pruned.size() < prog.size(), "dead ops pruned");
    const auto vr = santa2026::verify_program(pz, pruned, true);
    check(vr.valid && vr.dead_non_target_ops == 0, "pruned program valid with 0 dead ops");
    std::printf("[PASS] 8. test_leaf_replacement_and_dead_op_pruning (orig=%zu -> pruned=%zu)\n",
                prog.size(), pruned.size());
    ++g_tests_passed;
}

void test_single_start_puzzle_cold() {
    santa2026::Puzzle pz;
    pz.id = "unit_single_start";
    pz.starting_values = {1569};
    pz.value_limit = (int64_t{1} << 51) - 1;
    pz.registers = 48;
    std::mt19937_64 rng(20261224ULL);
    for (int i = 0; i < 10; ++i) {
        const int64_t t = (int64_t{1} << 48) + static_cast<int64_t>(rng() % (int64_t{1} << 48));
        pz.targets.push_back(t);
    }

    dense_pool::SolveConfig cfg;
    cfg.time_budget_sec = 8.0;
    cfg.threads = 4;
    cfg.table_bits = 23;
    cfg.verbose = false;
    const auto sum = dense_pool::solve_puzzle_cold(pz, cfg);
    const auto vr = santa2026::verify_program(pz, sum.best_program, true);
    check(vr.valid, "single-start cold solution valid");
    check(vr.peak_live_regs <= 48, "peak_live_regs <= 48");
    std::printf("[PASS] 9. test_single_start_puzzle_cold (ops=%d, %.2f/T, pk=%d)\n",
                vr.length, static_cast<double>(vr.length) / 10.0, vr.peak_live_regs);
    ++g_tests_passed;
}

void test_synthetic_30_target_60bit_cold() {
    santa2026::Puzzle pz;
    pz.id = "unit_synth30_60b";
    pz.starting_values = {243, 339, 525, 1327};
    pz.registers = 48;
    std::mt19937_64 rng(430181ULL);
    int64_t max_t = 0;
    for (int i = 0; i < 30; ++i) {
        const int64_t t = (int64_t{1} << 57) + static_cast<int64_t>(rng() % (int64_t{7} << 56));
        pz.targets.push_back(t);
        if (t > max_t) max_t = t;
    }
    pz.value_limit = max_t + (max_t / 50);  // 1.02x tight ind60 headroom!

    dense_pool::SolveConfig cfg;
    cfg.time_budget_sec = 55.0;
    cfg.threads = 4;
    cfg.table_bits = 27;  // 134M slots (1.5 GiB) matching production
    cfg.verbose = false;
    const auto sum = dense_pool::solve_puzzle_cold(pz, cfg);
    const auto vr = santa2026::verify_program(pz, sum.best_program, true);
    check(vr.valid, "synthetic 30-target 60-bit cold solution valid");
    check(vr.peak_live_regs <= 48, "peak_live_regs <= 48");
    const double ops_per_t = static_cast<double>(vr.length) / 30.0;
    const auto& bt = (sum.best_arm == sum.arm_c.arm_name) ? sum.arm_c.synth_telem :
                     (sum.best_arm == sum.arm_b.arm_name) ? sum.arm_b.synth_telem :
                                                            sum.arm_a.synth_telem;
    std::printf("[PASS] 10. test_synthetic_30_target_60bit_cold (best=%s ops=%d = %.3f ops/T, pk=%d, A=%d B=%d C=%d | dir=%d bin=%d qr=%d fd=%d ov=%d sh=%d sho=%d casc=%d fb=%d)\n",
                sum.best_arm.c_str(), vr.length, ops_per_t, vr.peak_live_regs,
                sum.arm_a.total_ops, sum.arm_b.total_ops, sum.arm_c.total_ops,
                bt.direct_hits, bt.binary_hits, bt.qr_hits, bt.factor_down_hits, bt.overshoot_hits,
                bt.shift_hits, bt.shift_overshoot_hits, bt.cascaded_hits, bt.fallback_hits);
    check(ops_per_t < 12.0, "synthetic 30-target 60-bit cold must achieve < 12.0 ops/target");
    ++g_tests_passed;
}

}  // namespace

int main() {
    test_int128_overflow_safety();
    test_c3_table_exact_reconstruction();
    test_qr_mitm_and_dedup();
    test_overshoot_div_lift();
    test_factor_down_lift();
    test_near_shift_and_overshoot_on_delta();
    test_two_stage_cascaded_qr_scratch_bound();
    test_leaf_replacement_and_dead_op_pruning();
    test_single_start_puzzle_cold();
    test_synthetic_30_target_60bit_cold();
    std::printf("\nALL %d/10 UNIT TESTS PASSED!\n", g_tests_passed);
    return 0;
}
