#include "dag.hpp"
#include "liveness.hpp"
#include "optimizer.hpp"
#include "portfolio.hpp"
#include "types.hpp"

#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

using namespace mps;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "TEST FAILED: " << msg << "\n";
        std::exit(1);
    }
}

// Test 1: Exact 60-bit arithmetic bounds and edge cases
static void test_arithmetic() {
    const uint64_t lim60 = (1ULL << 60);
    uint64_t out = 0;
    check(eval_op(Op::Add, lim60 - 1, 1, lim60, out) && out == lim60, "add exact limit");
    check(!eval_op(Op::Add, lim60, 1, lim60, out), "add over limit");
    check(eval_op(Op::Sub, 10, 9, lim60, out) && out == 1, "sub valid");
    check(!eval_op(Op::Sub, 10, 10, lim60, out), "sub zero invalid");
    check(!eval_op(Op::Sub, 9, 10, lim60, out), "sub negative invalid");
    check(eval_op(Op::Mul, 1ULL << 30, 1ULL << 30, lim60, out) && out == lim60, "mul exact 60b");
    check(!eval_op(Op::Mul, (1ULL << 31), (1ULL << 30), lim60, out), "mul overflow 60b");
    check(!eval_op(Op::Mul, 1ULL << 50, 1ULL << 50, lim60, out), "mul u128 overflow guard");
    check(eval_op(Op::Div, 42, 7, lim60, out) && out == 6, "div exact");
    check(!eval_op(Op::Div, 43, 7, lim60, out), "div inexact");
    std::printf("[PASS] test_arithmetic\n");
}

// Test 2: DAG extraction (dedup, DCE, duplicate starting values, unit_zero_dep)
static void test_dag_extraction() {
    Puzzle p;
    p.id = "t_extract";
    p.starting_values = {7, 7, 11};
    p.targets = {1, 29, 121};
    p.value_limit = 1000000;
    p.registers = 16;

    // Program with duplicate value (18 computed twice), dead node (77), and unit 1 via 11/11
    Program prog = {
        {Op::Add, 0, 2, 3},  // r3 = 7 + 11 = 18
        {Op::Add, 1, 2, 4},  // r4 = 7 + 11 = 18 (duplicate!)
        {Op::Mul, 0, 2, 5},  // r5 = 7 * 11 = 77 (dead!)
        {Op::Div, 2, 2, 6},  // r6 = 11 / 11 = 1 (target + unit_zero_dep!)
        {Op::Add, 4, 2, 7},  // r7 = 18 + 11 = 29 (target!)
        {Op::Mul, 2, 2, 8},  // r8 = 11 * 11 = 121 (target!)
    };
    auto r0 = verify_program_exact(p, prog);
    check(r0.valid && r0.length == 6 && r0.dead_non_target_ops == 2, "init prog valid & dead count");

    auto ex_dedup = extract_value_dag(p, prog, true);
    check(ex_dedup.dag.num_ops == 4, "dedup+DCE shrinks 6 -> 4 ops");
    check(ex_dedup.duplicates_merged == 1, "merged 1 duplicate");
    check(ex_dedup.dead_nodes_pruned == 1, "pruned 1 dead node");

    Program out_prog;
    check(allocate_registers(ex_dedup.dag, ex_dedup.init_ord, out_prog), "regalloc dedup ok");
    auto r1 = verify_program_exact(p, out_prog);
    check(r1.valid && r1.length == 4, "dedup replay exact valid");

    // Check ScheduleState peak matches exact backward-liveness verifier peak
    ScheduleState st;
    st.ord = ex_dedup.init_ord;
    st.evaluate(ex_dedup.dag);
    check(st.score.peak == r1.peak_live_regs, "peak matches exact verifier");
    std::printf("[PASS] test_dag_extraction\n");
}

// Test 3: Exhaustive oracle verification of O(N) evaluate_all_shifts vs brute-force O(N) evaluate!
static void test_shift_oracle() {
    // Construct a rich synthetic DAG with starts, unit_zero_dep, unary p1==p2, shared hubs, leaf targets
    Puzzle p;
    p.id = "t_oracle";
    p.starting_values = {3, 5, 13};
    p.value_limit = 1000000000000ULL;
    p.registers = 48;

    Rng rng(424242);
    Program prog;
    std::vector<uint64_t> regs(48, 0);
    int n_def = 3;
    regs[0] = 3; regs[1] = 5; regs[2] = 13;
    // Step 0: compute unit 1
    prog.push_back({Op::Div, 0, 0, 3});
    regs[3] = 1;
    n_def = 4;
    // Generate 30 valid instructions using adds, subs, muls, and unary doubles
    for (int t = 0; t < 30; ++t) {
        int a = rng.next_int(n_def);
        int b = (t % 5 == 0) ? a : rng.next_int(n_def);
        Op op = Op::Add;
        uint64_t val = 0;
        if (t % 7 == 0 && regs[static_cast<size_t>(a)] != regs[static_cast<size_t>(b)]) {
            if (regs[static_cast<size_t>(a)] < regs[static_cast<size_t>(b)]) std::swap(a, b);
            op = Op::Sub;
            check(eval_op(op, regs[static_cast<size_t>(a)], regs[static_cast<size_t>(b)], p.value_limit, val), "sub");
        } else if (t % 6 == 0 && eval_op(Op::Mul, regs[static_cast<size_t>(a)], regs[static_cast<size_t>(b)], p.value_limit, val)) {
            op = Op::Mul;
        } else {
            op = Op::Add;
            check(eval_op(op, regs[static_cast<size_t>(a)], regs[static_cast<size_t>(b)], p.value_limit, val), "add");
        }
        int d = n_def++;
        prog.push_back({op, a, b, d});
        regs[static_cast<size_t>(d)] = val;
    }
    // Mark last 8 values + unit 1 as targets
    p.targets.push_back(1);
    for (int k = n_def - 8; k < n_def; ++k) p.targets.push_back(regs[static_cast<size_t>(k)]);

    auto ex = extract_value_dag(p, prog, false);
    ScheduleState st;
    st.ord = ex.init_ord;
    st.evaluate(ex.dag);

    ShiftScratch sc;
    int total_slots_checked = 0;
    for (int u = ex.dag.num_starts; u < ex.dag.num_nodes; ++u) {
        int old_p = st.pos[static_cast<size_t>(u)];
        auto res = evaluate_all_shifts(ex.dag, st, u, sc, true);
        check(res.lo <= old_p && old_p <= res.hi, "old_pos inside [lo, hi]");

        for (int s = res.lo; s <= res.hi; ++s) {
            ScheduleState brute = st;
            apply_single_node_shift(brute.ord, old_p, s);
            check(is_valid_topo_order(ex.dag, brute.ord), "shifted slot is valid topo order");
            brute.evaluate(ex.dag);

            const Score& fast_sc = sc.slot_scores[static_cast<size_t>(s - res.lo)];
            const double fast_en = sc.slot_energies[static_cast<size_t>(s - res.lo)];
            if (fast_sc != brute.score) {
                std::cerr << "MISMATCH u=" << u << " old_p=" << old_p << " s=" << s
                          << " fast=(" << fast_sc.peak << "," << fast_sc.steps_at_peak << "," << fast_sc.sum_live << ")"
                          << " brute=(" << brute.score.peak << "," << brute.score.steps_at_peak << "," << brute.score.sum_live << ")\n";
                check(false, "O(N) shift oracle mismatch");
            }
            check(std::abs(fast_en - brute.energy) < 1e-6, "O(N) shift smooth energy match");

            // Also verify exact register allocator + backward liveness matches brute.score.peak!
            if (s == res.lo || s == res.hi || s == res.best_slot) {
                Program ap;
                check(allocate_registers(ex.dag, brute.ord, ap), "alloc ok");
                auto vr = verify_program_exact(p, ap);
                check(vr.valid, "replay valid");
                check(vr.peak_live_regs == brute.score.peak, "allocator backward peak == ScheduleState peak");
            }
            ++total_slots_checked;
        }
    }
    std::printf("[PASS] test_shift_oracle (%d slots checked 100%% exact)\n", total_slots_checked);
}

// Test 4: High-peak interleaved cones -> verify Stage A + Stage B drastically collapses peak_live!
static void test_interleaved_cones_collapse() {
    Puzzle p;
    p.id = "t_cones";
    p.starting_values = {2, 3};
    p.value_limit = 1000000000000000ULL;
    p.registers = 48;

    // Build 12 independent 3-op target cones interleaved layer-by-layer (terrible peak ~26!),
    // whereas sequential Sethi-Ullman order needs peak <= 5!
    Program bad_prog;
    std::vector<uint64_t> regs(48, 0);
    regs[0] = 2; regs[1] = 3;
    int next_r = 2;
    std::vector<int> a_reg(12), b_reg(12), c_reg(12);
    // Layer 0: create 12 distinct base values
    for (int i = 0; i < 12; ++i) {
        int r = next_r++;
        int src = (i == 0) ? 0 : a_reg[static_cast<size_t>(i - 1)];
        bad_prog.push_back({Op::Add, src, 1, r});
        regs[static_cast<size_t>(r)] = regs[static_cast<size_t>(src)] + 3;
        a_reg[static_cast<size_t>(i)] = r;
    }
    // Layer 1: square all 12 BEFORE finishing any cone (keeps all 24 alive!)
    for (int i = 0; i < 12; ++i) {
        int r = next_r++;
        bad_prog.push_back({Op::Mul, a_reg[static_cast<size_t>(i)], a_reg[static_cast<size_t>(i)], r});
        regs[static_cast<size_t>(r)] = regs[static_cast<size_t>(a_reg[static_cast<size_t>(i)])] *
                                       regs[static_cast<size_t>(a_reg[static_cast<size_t>(i)])];
        b_reg[static_cast<size_t>(i)] = r;
    }
    // Layer 2: finish all 12 targets: b_i + a_i
    for (int i = 0; i < 12; ++i) {
        int r = next_r++;
        bad_prog.push_back({Op::Add, b_reg[static_cast<size_t>(i)], a_reg[static_cast<size_t>(i)], r});
        regs[static_cast<size_t>(r)] = regs[static_cast<size_t>(b_reg[static_cast<size_t>(i)])] +
                                       regs[static_cast<size_t>(a_reg[static_cast<size_t>(i)])];
        c_reg[static_cast<size_t>(i)] = r;
        p.targets.push_back(regs[static_cast<size_t>(r)]);
    }

    auto init_rep = verify_program_exact(p, bad_prog);
    check(init_rep.valid && init_rep.peak_live_regs >= 20, "bad interleaved order has high peak");

    auto ex = extract_value_dag(p, bad_prog, false);
    SolverOptions opt;
    opt.seconds_budget = 0.6;
    opt.threads = 2;
    opt.seed = 777;
    opt.stage_a_fwd_prio = 80;
    opt.stage_a_rev_prio = 80;
    opt.stage_a_dfs = 20;
    auto res = optimize_dag(ex.dag, ex.init_ord, opt);

    Program opt_prog;
    check(allocate_registers(res.best_dag, res.best_ord, opt_prog), "alloc opt cones ok");
    auto opt_rep = verify_program_exact(p, opt_prog);
    check(opt_rep.valid, "opt cones replay valid");
    check(opt_rep.length <= init_rep.length, "no op increase");
    check(opt_rep.peak_live_regs <= 6, "interleaved cones collapsed from >=20 to <=6");
    std::printf("[PASS] test_interleaved_cones_collapse (peak %d -> %d, ops %d -> %d)\n",
                init_rep.peak_live_regs, opt_rep.peak_live_regs, init_rep.length, opt_rep.length);
}

// Test 5: Cross-recipe rewiring + DCE op win
static void test_cross_recipe_dce() {
    Puzzle p;
    p.id = "t_rewire";
    p.starting_values = {4, 6};
    p.targets = {20, 14};
    p.value_limit = 1000000;
    p.registers = 16;

    // r2 = 4 + 6 = 10
    // r3 = 10 + 4 = 14 (target)
    // r4 = 4 * 4 = 16 (ONLY used to compute r5 = 16 + 4 = 20!)
    // r5 = 16 + 4 = 20 (target) -> can be rewired to r2 + r2 = 10 + 10 = 20, making r4 DEAD -> 4 ops -> 3 ops!
    Program prog = {
        {Op::Add, 0, 1, 2},  // 10
        {Op::Add, 2, 0, 3},  // 14 (target)
        {Op::Mul, 0, 0, 4},  // 16 (orphanable!)
        {Op::Add, 4, 0, 5},  // 20 (target)
    };
    auto r0 = verify_program_exact(p, prog);
    check(r0.valid && r0.length == 4, "rewire init valid");

    auto ex = extract_value_dag(p, prog, false);
    SolverOptions opt;
    opt.seconds_budget = 0.5;
    opt.pure_topo_fraction = 0.2;
    opt.threads = 2;
    opt.seed = 999;
    opt.enable_cross_recipes = true;
    opt.stage_a_fwd_prio = 20;
    opt.stage_a_rev_prio = 20;
    opt.stage_a_dfs = 8;
    auto res = optimize_dag(ex.dag, ex.init_ord, opt);

    Program out_prog;
    check(allocate_registers(res.best_dag, res.best_ord, out_prog), "alloc rewired ok");
    auto r1 = verify_program_exact(p, out_prog);
    check(r1.valid && r1.length == 3, "cross-recipe + DCE saved 1 op (4 -> 3)");
    std::printf("[PASS] test_cross_recipe_dce (ops %d -> %d)\n", r0.length, r1.length);
}

// Test 6: Stress all Stage B moves (block shift, pair swap, LNS, ILS kick) under ASan+UBSan
static void test_all_moves_stress() {
    Puzzle p;
    p.id = "t_stress";
    p.starting_values = {2, 5, 7};
    p.value_limit = (1ULL << 58);
    p.registers = 48;

    Rng rng(1337);
    Program prog;
    std::vector<uint64_t> regs(48, 0);
    regs[0] = 2; regs[1] = 5; regs[2] = 7;
    int n_def = 3;
    for (int t = 0; t < 44; ++t) {
        int a = rng.next_int(n_def);
        int b = rng.next_int(n_def);
        uint64_t v = 0;
        Op op = Op::Add;
        if (t % 4 == 0 && eval_op(Op::Mul, regs[static_cast<size_t>(a)], regs[static_cast<size_t>(b)], p.value_limit, v)) {
            op = Op::Mul;
        } else {
            check(eval_op(Op::Add, regs[static_cast<size_t>(a)], regs[static_cast<size_t>(b)], p.value_limit, v), "add");
        }
        int d = n_def++;
        prog.push_back({op, a, b, d});
        regs[static_cast<size_t>(d)] = v;
    }
    for (int k = n_def - 10; k < n_def; ++k) p.targets.push_back(regs[static_cast<size_t>(k)]);

    auto ex = extract_value_dag(p, prog, false);
    ScheduleState st;
    st.ord = ex.init_ord;
    st.evaluate(ex.dag);

    MoveStats ms;
    std::vector<int> pk_steps;
    std::vector<uint64_t> ztab(static_cast<size_t>(ex.dag.num_nodes));
    for (int v = 0; v < ex.dag.num_nodes; ++v) ztab[static_cast<size_t>(v)] = rng.next_u64();

    for (int it = 0; it < 200; ++it) {
        try_subcone_block_shift(ex.dag, st, 500.0, rng, pk_steps, ms);
        check(is_valid_topo_order(ex.dag, st.ord), "block shift valid");
        try_pair_swap(ex.dag, st, 500.0, rng, pk_steps, ms);
        check(is_valid_topo_order(ex.dag, st.ord), "pair swap valid");
        if (it % 10 == 0 && ex.dag.num_ops >= 10) {
            int W = std::min(ex.dag.num_ops, 14);
            int L = rng.next_int(ex.dag.num_ops - W + 1);
            std::vector<int> wo;
            if (lns_reschedule_window(ex.dag, st, L, L + W - 1, 16, 6, ztab, rng, wo)) {
                for (int i = 0; i < W; ++i) st.ord[static_cast<size_t>(L + i)] = wo[static_cast<size_t>(i)];
                st.evaluate(ex.dag);
            }
            check(is_valid_topo_order(ex.dag, st.ord), "LNS window valid");
        }
        if (it % 50 == 49) {
            apply_ils_kick(ex.dag, st, ztab, rng);
            check(is_valid_topo_order(ex.dag, st.ord), "ILS kick valid");
        }
    }

    Program ap;
    check(allocate_registers(ex.dag, st.ord, ap), "stress alloc ok");
    auto vr = verify_program_exact(p, ap);
    check(vr.valid && vr.peak_live_regs == st.score.peak, "stress replay exact");
    std::printf("[PASS] test_all_moves_stress (blocks=%llu swaps=%llu)\n",
                static_cast<unsigned long long>(ms.block_accepts),
                static_cast<unsigned long long>(ms.swap_accepts));
}

int main() {
    test_arithmetic();
    test_dag_extraction();
    test_shift_oracle();
    test_interleaved_cones_collapse();
    test_cross_recipe_dce();
    test_all_moves_stress();
    std::printf("ALL MIN_PEAK_SCHED ASAN+UBSAN TESTS PASSED!\n");
    return 0;
}
