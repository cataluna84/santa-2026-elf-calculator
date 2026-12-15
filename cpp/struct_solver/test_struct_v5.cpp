#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include "../include/verifier.hpp"
#include "portfolio.hpp"

using namespace struct_solver;

static void check_strict_verify(const santa2026::Puzzle& p, const CompiledProgram& cp, const char* label) {
    if (!cp.valid) {
        std::cerr << "[FAIL] " << label << ": invalid program: " << cp.error << "\n";
        std::exit(1);
    }
    auto vr = santa2026::verify_program(p, cp.program, true);
    if (!vr.valid) {
        std::cerr << "[FAIL] " << label << ": verifier rejected: " << vr.error << "\n";
        std::exit(1);
    }
    if (vr.peak_live_regs > p.registers) {
        std::cerr << "[FAIL] " << label << ": peak_live_regs=" << vr.peak_live_regs
                  << " > " << p.registers << "\n";
        std::exit(1);
    }
}

// 1. Multi-scale 12-14 bit bilinear atom recovery (scored_0079 pattern that bilinear_v4 rejected!)
static void test_multiscale_atoms_0079_pattern() {
    const u64 a1 = 4594ULL, a2 = 5992ULL, a3 = 6221ULL, a4 = 9074ULL;
    const u64 limit = 826569365759621183ULL;
    santa2026::Puzzle p;
    p.id = "syn_0079_atoms";
    p.starting_values = {15, 19};
    p.value_limit = static_cast<int64_t>(limit);
    p.registers = 48;

    std::vector<u64> targets = {
        a2 * a2 + 52ULL,
        a2 * a2 + 138ULL,
        a2 * a3 + 239ULL,         // bits = 3.64 < 3.8 (rejected by bilinear_v4!)
        a2 * a3 + 245ULL,
        a3 * a3 - 969ULL,         // bits = 1.68 (rejected by bilinear_v4!)
        a3 * a3 - 255ULL,
        a2 * a4 + 63ULL,
        2ULL * a1 * a2 - 7ULL,
        4ULL * a1 * a1 + 1964ULL,
        121ULL * a4 * a4 - 472ULL,
        1944ULL * a1 * a1 + 9ULL,
        15600ULL * a1 * a1 + 3ULL,
        a2 * a3 * 9828000ULL,     // huge smooth multiplier > 524288!
        a1 * a4 * 17556142500ULL - 12ULL,
    };
    for (u64 t : targets) p.targets.push_back(static_cast<int64_t>(t));

    SmallCostTable tbl;
    tbl.build({15, 19}, limit);

    auto hubs = discover_mdl_hubs(targets, limit, 10.0, 24);
    auto atoms_found = discover_atoms_v5(targets, hubs, {}, 12);

    // Must recover at least 3 of {4594, 5992, 6221, 9074} (or their exact factors/multiples)!
    int matched = 0;
    for (u64 true_a : {a1, a2, a3, a4}) {
        for (const auto& af : atoms_found) {
            if (af.val == true_a ||
                (af.val % true_a == 0 && af.val / true_a <= 4ULL) ||
                (true_a % af.val == 0 && true_a / af.val <= 4ULL)) {
                ++matched;
                break;
            }
        }
    }
    if (matched < 3) {
        std::cerr << "atoms_found (" << atoms_found.size() << "):";
        for (const auto& af : atoms_found) {
            std::cerr << " [" << af.val << " s=" << af.score << " h=" << af.hits << " q=" << af.quad_hits << "]";
        }
        std::cerr << "\n";
    }
    assert(matched >= 3);

    ValuePool pool({15, 19}, limit);
    auto atoms_v3 = recover_shared_atoms(targets, hubs, limit);
    bool ok = solve_atom_dag_v5(pool, tbl, targets, hubs, atoms_v3, 12, 20, 48, false);
    assert(ok);
    for (u64 t : targets) assert(pool.has(t));

    auto cp = compile_and_verify(p, pool.vals, "atom_dag_v5", 100.0, 42, true);
    check_strict_verify(p, cp, "test_multiscale_atoms_0079_pattern");
    std::cout << "[PASS] test_multiscale_atoms_0079_pattern (matched=" << matched
              << "/4, ops=" << cp.ops << ", peak=" << cp.peak_regs << ")\n";
    assert(cp.ops <= 120);
}

// 2. Degree-3 monomial synthesis (a_i * a_j * a_k + r)
static void test_degree3_monomial_atom_dag() {
    const u64 a1 = 3137ULL, a2 = 4219ULL, a3 = 5003ULL;
    const u64 limit = 50000000000000000ULL;
    santa2026::Puzzle p;
    p.id = "syn_deg3";
    p.starting_values = {7, 11};
    p.value_limit = static_cast<int64_t>(limit);
    p.registers = 48;

    std::vector<u64> targets = {
        a1 * a1 + 11ULL,
        a2 * a2 - 7ULL,
        a1 * a2 + 4ULL,
        a2 * a3 - 18ULL,
        a1 * a3 + 22ULL,
        a1 * a2 * a3 + 7ULL,
        a1 * a1 * a2 - 11ULL,
        a2 * a2 * a3 + 14ULL,
        2ULL * a1 * a2 * a3 - 4ULL,
        a1 * a3 * a3 + 18ULL,
    };
    for (u64 t : targets) p.targets.push_back(static_cast<int64_t>(t));

    SmallCostTable tbl;
    tbl.build({7, 11}, limit);
    ValuePool pool({7, 11}, limit);
    auto hubs = discover_mdl_hubs(targets, limit, 10.0, 20);
    auto atoms_v3 = recover_shared_atoms(targets, hubs, limit);
    bool ok = solve_atom_dag_v5(pool, tbl, targets, hubs, atoms_v3, 10, 20, 48, false);
    assert(ok);
    for (u64 t : targets) assert(pool.has(t));

    auto cp = compile_and_verify(p, pool.vals, "atom_dag_v5_deg3", 100.0, 42, true);
    check_strict_verify(p, cp, "test_degree3_monomial_atom_dag");
    assert(cp.ops <= 65);
    std::cout << "[PASS] test_degree3_monomial_atom_dag (ops=" << cp.ops
              << ", peak=" << cp.peak_regs << ")\n";
}

// 3. Recursive target-to-target & rational-ratio DAG (T_j = p*((T_i + d_pre)/q) + d_post, T_i*T_j + r)
static void test_target_rational_ratio_dag_v5() {
    const u64 H = 946350ULL;
    const u64 limit = 10000000000000000ULL;
    santa2026::Puzzle p;
    p.id = "syn_rat_dag";
    p.starting_values = {5, 10, 30};
    p.value_limit = static_cast<int64_t>(limit);
    p.registers = 48;

    u64 t0 = 7ULL * H - 23ULL;
    u64 t1 = 27ULL * H + 4ULL;
    u64 t2 = 165ULL * H - 15ULL;
    u64 t3 = 12ULL * (t0 + 3ULL) + 5ULL;
    u64 t4 = 240ULL * (t1 - 4ULL) - 10ULL;
    // Exact rational ratio from t0+23 = 7*H -> (t0+23)/7 * 55 = 55*H
    u64 t5 = 55ULL * H + 30ULL;
    // Target product!
    u64 t6 = t0 * t1 + 10ULL;

    std::vector<u64> targets = {t0, t1, t2, t3, t4, t5, t6};
    for (u64 t : targets) p.targets.push_back(static_cast<int64_t>(t));

    SmallCostTable tbl;
    tbl.build({5, 10, 30}, limit);
    ValuePool pool({5, 10, 30}, limit);
    auto hubs = discover_mdl_hubs(targets, limit, 10.0, 20);
    solve_target_dag_v5(pool, tbl, targets, hubs, 10, 20, 48, false);
    for (u64 t : targets) assert(pool.has(t));

    auto cp = compile_and_verify(p, pool.vals, "target_dag_v5", 100.0, 42, true);
    check_strict_verify(p, cp, "test_target_rational_ratio_dag_v5");
    assert(cp.ops <= 42);
    std::cout << "[PASS] test_target_rational_ratio_dag_v5 (ops=" << cp.ops
              << ", peak=" << cp.peak_regs << ")\n";
}

// 4. Warm-start mixed-family recombiner (--init-csv path)
static void test_warm_start_mixed_recombiner_v5() {
    const u64 limit = 1000000000000000ULL;
    santa2026::Puzzle p;
    p.id = "syn_mixed_warm";
    p.starting_values = {4, 7, 13};
    p.value_limit = static_cast<int64_t>(limit);
    p.registers = 48;

    // 6 dominant-decade "independent" targets around 10^11
    std::vector<u64> c_dom = {
        118347291403ULL, 241982374119ULL, 379102938471ULL,
        512837461923ULL, 684719283745ULL, 892347192837ULL
    };
    // 6 structured complement targets at lower decade sharing bilinear atoms {3457, 4129}
    const u64 a1 = 3457ULL, a2 = 4129ULL;
    std::vector<u64> s_out = {
        a1 * a1 + 4ULL,
        a1 * a2 + 7ULL,
        a2 * a2 - 13ULL,
        2ULL * a1 * a2 + 13ULL,
        7ULL * a1 * a1 - 4ULL,
        13ULL * a2 * a2 + 7ULL
    };
    for (u64 t : c_dom) p.targets.push_back(static_cast<int64_t>(t));
    for (u64 t : s_out) p.targets.push_back(static_cast<int64_t>(t));

    // Build a deliberately suboptimal warm-start program (independent binary chains for S_out + bank beam for C_dom)
    SmallCostTable tbl;
    tbl.build({4, 7, 13}, limit);
    ValuePool warm_pool({4, 7, 13}, limit);
    solve_targets_bank_beam(warm_pool, tbl, c_dom, 2, 16, 2, 0, 16, {}, 48, 0, false);
    for (u64 t : s_out) warm_pool.ensure_binary_chain(t);
    auto init_cp = compile_and_verify(p, warm_pool.vals, "naive_warm", 80.0, 42, true);
    check_strict_verify(p, init_cp, "test_warm_start_mixed_recombiner_v5:init");

    // Run StructSolver v5 warm-start portfolio!
    auto recomb_cp = solve_puzzle_portfolio(p, 800.0, 42, false, &init_cp.program);
    check_strict_verify(p, recomb_cp, "test_warm_start_mixed_recombiner_v5:recomb");
    // Must strictly beat naive warm program by a wide margin!
    assert(recomb_cp.ops + 15 < init_cp.ops);
    std::cout << "[PASS] test_warm_start_mixed_recombiner_v5 (init=" << init_cp.ops
              << " -> recomb=" << recomb_cp.ops << " [" << recomb_cp.strategy
              << "], peak=" << recomb_cp.peak_regs << ")\n";
}

// 5. End-to-end portfolio cold strict verify
static void test_end_to_end_v5_portfolio() {
    const u64 limit = 500000000000000ULL;
    santa2026::Puzzle p;
    p.id = "syn_e2e_v5";
    p.starting_values = {6, 11};
    p.value_limit = static_cast<int64_t>(limit);
    p.registers = 48;

    const u64 b1 = 2749ULL, b2 = 3851ULL;
    std::vector<u64> targets = {
        b1 * b1 + 6ULL,
        b1 * b2 - 11ULL,
        b2 * b2 + 17ULL,
        6ULL * b1 * b2 + 5ULL,
        11ULL * b1 * b1 - 6ULL,
        b1 * b1 * b2 + 11ULL,
        b1 * b2 * b2 - 6ULL,
    };
    for (u64 t : targets) p.targets.push_back(static_cast<int64_t>(t));

    auto cp = solve_puzzle_portfolio(p, 800.0, 42, false);
    check_strict_verify(p, cp, "test_end_to_end_v5_portfolio");
    assert(cp.ops <= 55);
    std::cout << "[PASS] test_end_to_end_v5_portfolio (ops=" << cp.ops
              << ", strat=" << cp.strategy << ", peak=" << cp.peak_regs << ")\n";
}

int main() {
    test_multiscale_atoms_0079_pattern();
    test_degree3_monomial_atom_dag();
    test_target_rational_ratio_dag_v5();
    test_warm_start_mixed_recombiner_v5();
    test_end_to_end_v5_portfolio();
    std::cout << "ALL 5 STRUCT_SOLVER V5 UNIT TESTS PASSED!\n";
    return 0;
}
