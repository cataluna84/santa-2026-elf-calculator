// Built-in unit tests for cpp/lab_constructive/ (designed to pass under -Werror AND ASan/UBSan).

#include "beam_whole_slp.hpp"
#include "common.hpp"
#include "heuristics.hpp"
#include "sa_trunk_slp.hpp"

#include <cassert>
#include <iostream>
#include <vector>

using namespace lab_c;

static void test_arithmetic_and_factorization() {
    uint64_t out = 0;
    assert(eval_op(Op::Add, 10, 20, 100, out) && out == 30);
    assert(!eval_op(Op::Add, 60, 50, 100, out));
    assert(eval_op(Op::Sub, 20, 10, 100, out) && out == 10);
    assert(!eval_op(Op::Sub, 10, 10, 100, out));
    assert(!eval_op(Op::Sub, 5, 10, 100, out));
    assert(eval_op(Op::Mul, 1000000ULL, 1000000ULL, 2000000000000ULL, out) && out == 1000000000000ULL);
    assert(!eval_op(Op::Mul, 10000000000ULL, 10000000000ULL, 1000000000000ULL, out));
    assert(eval_op(Op::Div, 42, 6, 100, out) && out == 7);
    assert(!eval_op(Op::Div, 42, 5, 100, out));

    // Primes and composites at 20b-34b
    assert(is_prime_u64(104729ULL));
    assert(is_prime_u64(1000000007ULL));
    assert(!is_prime_u64(1000000007ULL * 17ULL));

    auto d1 = enumerate_divisors(557600ULL, 256);
    assert(std::find(d1.begin(), d1.end(), 27880ULL) != d1.end());
    assert(std::find(d1.begin(), d1.end(), 20ULL) != d1.end());

    auto d2 = enumerate_divisors(561593140ULL, 256);  // 10565 * 53156
    assert(std::find(d2.begin(), d2.end(), 10565ULL) != d2.end());
    assert(std::find(d2.begin(), d2.end(), 53156ULL) != d2.end());
    std::cout << "[PASS] test_arithmetic_and_factorization\n";
}

static void test_exact_1_2_3_op_chains() {
    std::vector<uint64_t> live = {10, 20, 35, 100};
    uint64_t vlim = 10000000ULL;
    GenU64Map lmap(64);
    for (size_t i = 0; i < live.size(); ++i) lmap.insert_if_absent(live[i], static_cast<int32_t>(i));
    D1Table d1;
    d1.build(live, vlim, &lmap);

    // 1-op: 35 * 100 = 3500
    TargetChain ch1;
    assert(find_chain_1op(3500, d1, ch1) && ch1.length == 1 && ch1.steps[0].val == 3500);

    // 2-op: (35 * 100) + 20 = 3520
    std::vector<TargetChain> c2;
    find_chains_2op(3520, live, d1, vlim, c2, 4);
    assert(!c2.empty() && c2[0].length == 2 && c2[0].steps[1].val == 3520);

    // 3-op bilinear: (35 * 100) + (20 * 10) = 3700
    std::vector<TargetChain> c3a;
    find_chains_3op(3700, live, d1, vlim, c3a, 4);
    assert(!c3a.empty() && c3a[0].steps[c3a[0].length - 1].val == 3700);

    // 3-op sequential B2: ((35 + 10) * 100) - 20 = 4480
    std::vector<TargetChain> c3b;
    find_chains_3op(4480, live, d1, vlim, c3b, 4);
    assert(!c3b.empty() && c3b[0].steps[c3b[0].length - 1].val == 4480);

    // 3-op multiplicative bilinear: (35 + 10) * (100 - 20) = 45 * 80 = 3600
    std::vector<TargetChain> c3c;
    find_chains_3op(3600, live, d1, vlim, c3c, 4);
    assert(!c3c.empty() && c3c[0].steps[c3c[0].length - 1].val == 3600);

    std::cout << "[PASS] test_exact_1_2_3_op_chains\n";
}

static void test_heuristics_and_beam_paradigm_a() {
    // Synthetic 20b puzzle with a genuine shared trunk (27880 = 340 * 82 -> 557509, 529539, plus 2 more targets)
    PuzzleData pz;
    pz.id = "unit_synth_20b";
    pz.starting_values = {66, 111, 181, 340, 350, 422};
    pz.targets = {170601, 529539, 557509, 700584};
    pz.value_limit = 2000000ULL;
    pz.registers = 48;

    PuzzleHeurCtx ctx;
    ctx.init(pz);
    assert(ctx.K == 4);
    assert(ctx.initial_tmask == 0xFULL);

    HeurScratch sc;
    for (HeurKind hk : {HeurKind::H_CONE, HeurKind::H_RESID, HeurKind::H_HCUB_COLD}) {
        double h0 = eval_state(ctx, hk, ctx.start_sorted, ctx.initial_tmask, sc);
        assert(h0 > 0.0);

        BeamConfig bcfg;
        bcfg.heur = hk;
        bcfg.time_limit_sec = 1.2;
        bcfg.beam_width = 64;
        bcfg.seed = 1001 + static_cast<uint64_t>(hk);
        BeamResult br = run_beam_whole_slp(ctx, bcfg);
        assert(br.valid);
        auto vpz = pz.to_verifier_puzzle();
        auto vr = santa2026::verify_program_json(vpz, br.best_json, true);
        std::cout << "  [Beam " << heur_name(hk) << "] ops=" << br.best_ops
                  << " pk=" << vr.peak_live_regs << " expanded=" << br.states_expanded << "\n" << std::flush;
        assert(vr.valid && vr.length == br.best_ops && vr.peak_live_regs <= 48);
        assert(br.best_ops <= 32);
    }
    std::cout << "[PASS] test_heuristics_and_beam_paradigm_a\n";
}

static void test_sa_paradigm_b_cold_and_warm() {
    PuzzleData pz;
    pz.id = "unit_sa_20b";
    pz.starting_values = {66, 111, 181, 238, 340, 350, 422};
    pz.targets = {170601, 529539, 557509, 573128, 700584};
    pz.value_limit = 2000000ULL;
    pz.registers = 48;

    PuzzleHeurCtx ctx;
    ctx.init(pz);

    // Cold SA (Arm B1)
    SaConfig scfg_cold;
    scfg_cold.warm_start = false;
    scfg_cold.time_limit_sec = 1.5;
    scfg_cold.seed = 4242;
    SaResult sr_cold = run_sa_trunk_slp(ctx, scfg_cold);
    assert(sr_cold.valid);
    assert(sr_cold.best_ops <= sr_cold.init_ops);
    std::cout << "  [SA Cold check] init=" << sr_cold.init_ops << " best=" << sr_cold.best_ops
              << " steps=" << sr_cold.total_steps << "\n" << std::flush;
    assert(sr_cold.total_steps >= 5);
    auto vpz = pz.to_verifier_puzzle();
    auto vr_cold = santa2026::verify_program_json(vpz, sr_cold.best_json, true);
    assert(vr_cold.valid && vr_cold.length == sr_cold.best_ops && vr_cold.peak_live_regs <= 48);
    std::cout << "  [SA Cold] init=" << sr_cold.init_ops << " best=" << sr_cold.best_ops
              << " steps=" << sr_cold.total_steps
              << " trunk_acc=" << sr_cold.moves[0].accepted
              << " pair_acc=" << sr_cold.moves[1].accepted
              << " rip_acc=" << sr_cold.moves[2].accepted << "\n";

    // Warm SA (Arm B2) starting from Cold SA result
    SaConfig scfg_warm;
    scfg_warm.warm_start = true;
    scfg_warm.init_program_json = sr_cold.best_json;
    scfg_warm.time_limit_sec = 1.0;
    scfg_warm.seed = 9999;
    SaResult sr_warm = run_sa_trunk_slp(ctx, scfg_warm);
    assert(sr_warm.valid);
    assert(sr_warm.best_ops <= sr_cold.best_ops);
    auto vr_warm = santa2026::verify_program_json(vpz, sr_warm.best_json, true);
    assert(vr_warm.valid && vr_warm.length == sr_warm.best_ops);
    std::cout << "  [SA Warm] init=" << sr_warm.init_ops << " best=" << sr_warm.best_ops
              << " steps=" << sr_warm.total_steps << "\n";

    // Test 2-for-1 compaction move explicitly on a synthetic redundant DAG:
    // S0={3, 5}, redundant: 8=3+5, 15=3*5, 16=8+8, 17=15+2? Let's make 23=8+15 and 18=3+15 ->
    // Wait: if targets={15, 23, 30}, redundant node 6=3+3, 9=6+3, 15=9+6 (3 ops) vs 15=3*5 (1 op)!
    {
        PuzzleData pz2;
        pz2.id = "unit_compact";
        pz2.starting_values = {3, 5};
        pz2.targets = {15, 20};
        pz2.value_limit = 1000;
        pz2.registers = 48;
        SsaDag d;
        d.nodes.push_back(DagNode{3, -1, -1, Op::Add, true, false});   // 0
        d.nodes.push_back(DagNode{5, -1, -1, Op::Add, true, false});   // 1
        d.nodes.push_back(DagNode{6, 0, 0, Op::Add, false, false});    // 2: 6
        d.nodes.push_back(DagNode{9, 2, 0, Op::Add, false, false});    // 3: 9
        d.nodes.push_back(DagNode{15, 3, 2, Op::Add, false, true});    // 4: 15 (can be 3*5!)
        d.nodes.push_back(DagNode{20, 4, 1, Op::Add, false, true});    // 5: 20
        assert(d.num_ops() == 4);
        assert(compact_ssa_dag_cross_recipes(pz2, d));
        assert(d.num_ops() == 2);
        auto sp = schedule_and_verify_dag(pz2, d, false, 1);
        assert(sp.valid && sp.ops == 2);
    }
    std::cout << "[PASS] test_sa_paradigm_b_cold_and_warm\n";
}

static void test_30b_cold_synthesis() {
    PuzzleData pz;
    pz.id = "unit_30b_cold";
    pz.starting_values = {8, 80, 123, 246, 312, 431};
    pz.targets = {217031852ULL, 276894056ULL, 561593140ULL, 969681617ULL};
    pz.value_limit = 2151866427ULL;
    pz.registers = 48;

    PuzzleHeurCtx ctx;
    ctx.init(pz);
    HeurScratch sc;
    Rng rng(303030ULL);
    std::vector<ChainStep> steps;
    bool ok = fast_greedy_complete(ctx, HeurKind::H_CONE, ctx.start_sorted, ctx.initial_tmask,
                                   120, sc, rng, steps, 0.0);
    assert(ok && !steps.empty());

    BeamConfig bcfg;
    bcfg.heur = HeurKind::H_RESID;
    bcfg.time_limit_sec = 1.5;
    bcfg.beam_width = 64;
    bcfg.seed = 303031ULL;
    BeamResult br = run_beam_whole_slp(ctx, bcfg);
    assert(br.valid);
    auto vpz = pz.to_verifier_puzzle();
    auto vr = santa2026::verify_program_json(vpz, br.best_json, true);
    assert(vr.valid && vr.length == br.best_ops && vr.peak_live_regs <= 48);
    std::cout << "  [30b Cold Beam] init=" << br.init_greedy_ops << " best=" << br.best_ops
              << " pk=" << vr.peak_live_regs << "\n";
    // Also verify high-K 34-bit puzzle (scored_0078 shape: K=31, 34b, registers=48) never stalls or exceeds 48 regs!
    {
        PuzzleData pz34;
        pz34.id = "unit_34b_k31";
        pz34.starting_values = {4, 15, 16, 26, 32};
        pz34.targets = {
            50393ULL, 68514ULL, 80188ULL, 98892ULL, 137788ULL, 298156ULL, 312529ULL, 339792ULL,
            564038ULL, 684986ULL, 865528ULL, 1201916ULL, 1430768ULL, 6010350ULL, 10174592ULL,
            12343008ULL, 30582891ULL, 35762668ULL, 38106158ULL, 46881900ULL, 60512505ULL,
            137016058ULL, 178694894ULL, 696024576ULL, 732447598ULL, 965645701ULL, 1388167092ULL,
            2969205860ULL, 3573896036ULL, 7059045938ULL, 9373094040ULL
        };
        pz34.value_limit = 29567448898ULL;
        pz34.registers = 48;
        PuzzleHeurCtx ctx34;
        ctx34.init(pz34);
        BeamConfig bcfg34;
        bcfg34.heur = HeurKind::H_CONE;
        bcfg34.time_limit_sec = 1.0;
        bcfg34.beam_width = 32;
        bcfg34.seed = 343434ULL;
        BeamResult br34 = run_beam_whole_slp(ctx34, bcfg34);
        assert(br34.valid);
        auto vr34 = santa2026::verify_program_json(pz34.to_verifier_puzzle(), br34.best_json, true);
        assert(vr34.valid && vr34.length == br34.best_ops && vr34.peak_live_regs <= 48);
        std::cout << "  [34b K=31 Cold Beam] init=" << br34.init_greedy_ops << " best=" << br34.best_ops
                  << " pk=" << vr34.peak_live_regs << "\n";
    }
    std::cout << "[PASS] test_30b_cold_synthesis\n";
}

int main() {
    test_arithmetic_and_factorization();
    test_exact_1_2_3_op_chains();
    test_heuristics_and_beam_paradigm_a();
    test_sa_paradigm_b_cold_and_warm();
    test_30b_cold_synthesis();
    std::cout << "ALL LAB_CONSTRUCTIVE UNIT TESTS PASSED!\n";
    return 0;
}
