// Unit & integration test suite for cpp/dag_sa_lns (built with -fsanitize=address,undefined -Werror).

#include "dag.hpp"
#include "io.hpp"
#include "moves.hpp"
#include "sa_engine.hpp"
#include "scheduler.hpp"
#include "synth.hpp"
#include "types.hpp"

#include <cassert>
#include <iostream>
#include <random>
#include <vector>

using namespace dag_sa;

namespace {

void test_fast_div64() {
    std::vector<uint64_t> divs = {
        1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 7ULL, 8ULL, 15ULL, 16ULL, 257ULL,
        65535ULL, 65536ULL, 1000000007ULL, (1ULL << 32), (1ULL << 40) + 13ULL,
        (1ULL << 59) + 7ULL
    };
    FastRng rng(12345ULL);
    for (uint64_t d : divs) {
        FastDiv64 fd = FastDiv64::make(d);
        for (int k = 0; k < 200; ++k) {
            uint64_t q = rng.next_u64() % (std::numeric_limits<uint64_t>::max() / d);
            if (q == 0ULL) q = 1ULL;
            uint64_t prod = q * d;
            uint64_t out = 0ULL;
            assert(fd.divides(prod, out));
            assert(out == q);
            if (d > 1ULL && prod < std::numeric_limits<uint64_t>::max()) {
                uint64_t out2 = 0ULL;
                assert(!fd.divides(prod + 1ULL, out2));
            }
        }
    }
    std::cout << "[PASS] test_fast_div64\n";
}

void test_dag_reach_and_ruin() {
    // Puzzle: starts=[3, 5], targets=[8, 16, 21, 35]
    PuzzleData pz = make_puzzle_data("test_dag", {3, 5}, {8, 16, 21, 35}, 1000000ULL, 48);
    // Program:
    // r2 = 3+5 = 8 (target 0)
    // r3 = 8+8 = 16 (target 1)
    // r4 = 16+5 = 21 (target 2)
    // r5 = 3*5 = 15 (private to 35? wait: 15+15=30, 30+5=35)
    // r6 = 15+15 = 30
    // r7 = 30+5 = 35 (target 3)
    // r8 = 3+3 = 6 (dead!)
    std::vector<santa2026::Instruction> prog = {
        {'+', 0, 1, 2},
        {'+', 2, 2, 3},
        {'+', 3, 1, 4},
        {'*', 0, 1, 5},
        {'+', 5, 5, 6},
        {'+', 6, 1, 7},
        {'+', 0, 0, 8},
    };
    DagState dag;
    std::string err;
    assert(DagState::from_program(pz, prog, dag, &err));
    assert(dag.check_invariants(pz, &err));
    assert(dag.all_targets_covered(pz));
    // Dead node 6 was pruned, so 6 ops remain!
    assert(dag.num_ops() == 6);

    // Node with value 8 reaches targets {8, 16, 21} -> reach_count == 3
    int node8 = -1;
    for (int u = dag.num_starts; u < dag.num_nodes(); ++u) {
        if (dag.nodes[static_cast<std::size_t>(u)].val == 8ULL) node8 = u;
    }
    assert(node8 >= dag.num_starts);
    assert(dag.reach_count[static_cast<std::size_t>(node8)] == 3);

    // Descendants of node8 = {8, 16, 21}; removing them keeps {3, 5, 15, 30, 35}
    auto desc = dag.get_descendants_mask(node8);
    DagState kept = dag.extract_kept_subgraph(pz, desc, true);
    assert(kept.check_invariants(pz, &err));
    assert(kept.num_ops() == 3);  // 15, 30, 35

    // Cluster ruin of target 35 (index 3) removes {15, 30, 35}, keeping {8, 16, 21}
    TargetMask cm;
    cm.set(pz.target_index(35ULL));
    DagState kept2 = dag.ruin_cluster(pz, cm);
    assert(kept2.check_invariants(pz, &err));
    assert(kept2.num_ops() == 3);

    // Verify scheduler peak matches verifier.hpp exactly!
    FastRng rng(77ULL);
    LiveEval ev = fast_schedule(dag, 48, rng, true);
    std::vector<santa2026::Instruction> emitted;
    assert(emit_program_from_topo(pz, dag, ev.topo_order, emitted, 48));
    VerifiedProgram vp = dual_verify(pz, emitted);
    assert(vp.valid);
    assert(vp.ops == dag.num_ops());
    assert(vp.peak_live == ev.peak);

    std::cout << "[PASS] test_dag_reach_and_ruin (peak=" << vp.peak_live << ")\n";
}

void test_pool_exact_oracles() {
    PuzzleData pz = make_puzzle_data("test_pool", {7, 11}, {1000}, (1ULL << 50), 48);
    DagState dag;
    dag.init_starts_only(pz);
    Pool pool;
    pool.build_from_dag(pz, dag);
    // V = {7, 11}. D1 includes 1, 4, 14, 18, 22, 49, 77, 121.
    assert(pool.in_d1(1ULL));
    assert(pool.in_d1(77ULL));
    assert(pool.in_d1(4ULL));

    // Cost 2: 77 + 7 = 84 (D1 + V), 18 + 18 = 36 (D1 + D1 self), 18 * 18 = 324 (D1 * D1 self)
    std::vector<ValueStep> s;
    assert(pool.synth_cost2(84ULL, s) && s.size() == 2);
    s.clear();
    assert(pool.synth_cost2(36ULL, s) && s.size() == 2);
    s.clear();
    assert(pool.synth_cost2(324ULL, s) && s.size() == 2);

    // Cost 3: bilinear T = 77 * 11 + 4 = 851 (q=77 in D1, m=11 in V, r=4 in D1 -> 3 ops: wait 77, 847, 851 uses 4? No! 77*11=847 is D2, 4 is D1 -> 4 ops; T = 77*11 + 7 = 854 is 3 ops!)
    s.clear();
    assert(pool.synth_cost3(854ULL, s) && s.size() == 3);
    DagState chk = dag;
    assert(chk.append_steps(pz, s, 0, false) == 3);
    std::string err;
    assert(chk.check_invariants(pz, &err));

    // Exact-division scaling: T = 30, b = 7 => X = 210? Better: b = 11, T = 40 -> X = 440?
    // Choose X = 77 + 11 = 88 (Cost 2: 77=7*11, 88=77+11), b = 11 => T = 8 (already 11-3? No, 8 = 88/11 is Cost 3!)
    // Actually 8 = (7+7)-(11-7)? Let's verify synth_target(8) works and produces valid DAG!
    auto st8 = pool.synth_target(8ULL, 8, 0);
    assert(!st8.empty() && st8.size() <= 3);
    DagState chk2 = dag;
    assert(chk2.append_steps(pz, st8, 0, false) >= 1);
    assert(chk2.check_invariants(pz, &err));

    // Ceiling-safe high-ratio test: target = value_limit - 3 (ratio 0.999999999999)
    uint64_t big_t = pz.value_limit - 3ULL;
    auto st_big = pool.synth_target(big_t, 128, 0);
    assert(!st_big.empty());
    DagState chk3 = dag;
    assert(chk3.append_steps(pz, st_big, 0, false) >= 1);
    assert(chk3.check_invariants(pz, &err));

    std::cout << "[PASS] test_pool_exact_oracles (big_t ops=" << st_big.size() << ")\n";
}

void test_moves_and_sa_end_to_end() {
    // Realistic synthetic 45-bit 12-target puzzle with shared structure + high ceiling ratio
    const uint64_t vlim = (1ULL << 45);
    const std::vector<uint64_t> starts = {3ULL, 11ULL, 29ULL};
    std::vector<uint64_t> targets = {
        (1ULL << 38) + 1234567ULL,
        (1ULL << 38) + 1234999ULL,
        (1ULL << 39) + 5555555ULL,
        (1ULL << 40) + 987654321ULL,
        (1ULL << 41) + 111111111ULL,
        (1ULL << 42) + 222222222ULL,
        (1ULL << 43) + 333333333ULL,
        (1ULL << 44) + 444444444ULL,
        (1ULL << 44) + 444444999ULL,
        (1ULL << 45) - 77777ULL,
        (1ULL << 36) * 7ULL + 13ULL,
        (1ULL << 36) * 7ULL + 42ULL,
    };
    PuzzleData pz = make_puzzle_data("synth_45b", starts, targets, vlim, 48);

    // 1. Cold seed + SA for 2.0s
    SaConfig cold_cfg;
    cold_cfg.cold_start = true;
    cold_cfg.monotone = false;
    cold_cfg.seconds = 2.0;
    cold_cfg.threads = 2;
    cold_cfg.seed = 42ULL;

    RunResult cold_res = run_dag_sa_lns(pz, "", cold_cfg);
    assert(cold_res.best_verified.valid);
    assert(cold_res.best_ops <= cold_res.init_ops);
    assert(cold_res.best_peak <= 48);
    assert(cold_res.total_steps > 50);

    // 2. Warm Non-Monotone SA vs Monotone Control for 1.5s starting from cold_res
    SaConfig sa_cfg;
    sa_cfg.monotone = false;
    sa_cfg.cold_start = false;
    sa_cfg.seconds = 1.5;
    sa_cfg.threads = 2;
    sa_cfg.seed = 777ULL;
    RunResult sa_res = run_dag_sa_lns(pz, cold_res.best_verified.canonical_json, sa_cfg);
    assert(sa_res.best_verified.valid);
    assert(sa_res.best_ops <= cold_res.best_ops);
    assert(sa_res.total_uphill > 0);  // Must genuinely take uphill SA moves!

    SaConfig mono_cfg = sa_cfg;
    mono_cfg.monotone = true;
    RunResult mono_res = run_dag_sa_lns(pz, cold_res.best_verified.canonical_json, mono_cfg);
    assert(mono_res.best_verified.valid);
    assert(mono_res.best_ops <= cold_res.best_ops);
    assert(mono_res.total_uphill == 0);  // Strictly monotone control MUST have 0 uphill moves!
    assert(mono_res.soft_cap_excursions == 0);  // Strictly monotone control MUST have 0 over-cap excursions!

    // Verify all 4 moves produced valid candidates
    for (int m = 0; m < 4; ++m) {
        assert(sa_res.move_stats[static_cast<std::size_t>(m)].proposals > 0);
        assert(sa_res.move_stats[static_cast<std::size_t>(m)].valid_cands > 0);
    }

    std::cout << "[PASS] test_moves_and_sa_end_to_end"
              << " cold=" << cold_res.init_ops << "->" << cold_res.best_ops
              << " sa=" << sa_res.best_ops << "(uphill=" << sa_res.total_uphill << ")"
              << " mono=" << mono_res.best_ops << "(uphill=" << mono_res.total_uphill << ")\n";
}

}  // namespace

static void test_regressions_fullrange_and_cold_32targets() {
    // 1. Full-range exact 3-op bilinear T = d1 * m + v where v > m!
    const uint64_t vlim = (1ULL << 52) - 1ULL;
    const std::vector<uint64_t> starts = {17ULL, 100003ULL, 9999991ULL, 1000000007ULL};
    // d1 = 100003 + 17 = 100020; m = 9999991; v = 1000000007 > m!
    const uint64_t T_bilin = 100020ULL * 9999991ULL + 1000000007ULL;
    PuzzleData pz1 = make_puzzle_data("bilin_reg", starts, {T_bilin}, vlim, 48);
    DagState dag1;
    dag1.init_starts_only(pz1);
    Pool pool;
    pool.build_from_dag(pz1, dag1);
    std::vector<ValueStep> steps;
    assert(pool.synth_cost3(T_bilin, steps, true));
    assert(steps.size() == 3);
    assert(dag1.append_steps(pz1, steps, 0, false) >= 0);
    assert(dag1.all_targets_covered(pz1));

    // 2. 32-target 50-bit cold seed must pack strictly <= 48 registers without failing!
    FastRng rng(123456789ULL);
    std::vector<uint64_t> t32;
    for (int i = 0; i < 32; ++i) {
        t32.push_back((1ULL << 46) + (rng.next_u64() & ((1ULL << 45) - 1ULL)));
    }
    PuzzleData pz32 = make_puzzle_data("cold_32t_50b", {1ULL, 19ULL, 37ULL, 101ULL}, t32, vlim, 48);
    DagState cold = build_cold_seed_dag(pz32, rng);
    assert(cold.all_targets_covered(pz32));
    LiveEval ev = fast_schedule(cold, 48, rng, true);
    assert(static_cast<int>(ev.topo_order.size()) == cold.num_ops());
    assert(ev.peak <= 48);
    RescueOutcome ro = rescue_to_reg_cap(pz32, cold, ev, 4096, rng);
    assert(ro.rescued && ro.verified.valid && ro.verified.peak_live <= 48);

    std::cout << "[PASS] test_regressions_fullrange_and_cold_32targets (32t cold ops="
              << ro.verified.ops << " peak=" << ro.verified.peak_live << ")\n";
}

int main() {
    test_fast_div64();
    test_dag_reach_and_ruin();
    test_pool_exact_oracles();
    test_moves_and_sa_end_to_end();
    test_regressions_fullrange_and_cold_32targets();
    std::cout << "ALL_TESTS_PASSED\n";
    return 0;
}
