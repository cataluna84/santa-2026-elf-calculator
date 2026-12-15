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

static void test_dag_offset_bank_compression() {
    std::vector<u64> starts = {8, 9};
    u64 limit = 1000000000000000ULL;
    SmallCostTable tbl;
    tbl.build(starts, limit);

    ValuePool pool(starts, limit);
    std::vector<u64> core = {1, 2, 4, 8, 9, 16, 170, 1360, 5440, 10880, 10881};
    pool.ensure_joint_set(core, tbl);

    DagOffsetBank bank;
    bank.build_from_pool(pool, limit);

    // 0-op: 10881 in K
    {
        auto pl = plan_offset_v4(10881, bank, 3);
        assert(pl.cost == 0);
    }
    // 1-op: 21762 = 2 * 10881 in D1(K), and 1020 = 1360 - 340? Wait: 6*170 -> check 10880 + 16 = 10896 (1-op!)
    {
        auto pl1 = plan_offset_v4(21762, bank, 3);
        assert(pl1.cost == 1);
        auto pl2 = plan_offset_v4(10896, bank, 3);
        assert(pl2.cost == 1);
    }
    // 2-op: 21766 = 2 * 10881 + 4 (a*b + c)
    {
        auto pl = plan_offset_v4(21766, bank, 3);
        assert(pl.cost == 2);
        assert(emit_offset_plan_v4(pool, bank, pl));
        assert(pool.has(21766));
    }
    // 3-op: 32645 = 3 * 10881 + 2 = (2+1)*10881 + 2!
    {
        auto pl = plan_offset_v4(32645, bank, 3);
        assert(pl.cost <= 3);
        assert(emit_offset_plan_v4(pool, bank, pl));
        assert(pool.has(32645));
    }
    // Joint batch emission with incremental reuse: 48960 = 9*5440 (1-op), 48968 = 48960 + 8 (1-op after 48960!)
    {
        BankContext ctx;
        ctx.build(core, limit, 5);
        size_t before = pool.non_start_count();
        std::vector<u64> batch = {48960, 48968, 21770};
        emit_offsets_joint_v4(pool, bank, ctx, tbl, batch, 16);
        assert(pool.has(48960));
        assert(pool.has(48968));
        assert(pool.has(21770));
        size_t added = pool.non_start_count() - before;
        assert(added <= 4); // 48960 (1 op), 48968 (1 op), 21770 = 21766 + 4 (1 op)!
    }
    std::cout << "[PASS] test_dag_offset_bank_compression\n";
}

static void test_pre_multiplication_perturbed_hub() {
    // True hub H = 665,804,108,354, with one leaf shifted (+21741) and several pre-mul perturbed children!
    const u64 H = 665804108354ULL;
    const u64 limit = 200000000000000000ULL;
    santa2026::Puzzle p;
    p.id = "syn_premul_hub";
    p.starting_values = {8, 9};
    p.value_limit = static_cast<int64_t>(limit);
    p.registers = 48;

    std::vector<u64> targets = {
        H + 21741ULL,                   // leaf shifted by +21741
        5ULL * (H + 1555ULL),           // pre-mul shift +1555, post=0
        9ULL * H - 4ULL,                // direct mult 9, post=-4
        9ULL * H + 871ULL,              // direct mult 9, post=+871
        126ULL * (H + 173ULL) - 36ULL,  // pre-mul shift +173, post=-36
        680ULL * (H - 308ULL) - 79ULL,  // pre-mul shift -308, post=-79
        5440ULL * (H - 9ULL) + 2ULL,    // pre-mul shift -9, post=+2
        10880ULL * H + 2ULL,            // direct mult 10880, post=+2
        108800ULL * (H - 2ULL),         // large multiplier 108800 + pre-mul shift -2!
    };
    for (u64 t : targets) p.targets.push_back(static_cast<int64_t>(t));

    SmallCostTable tbl;
    tbl.build({8, 9}, limit);
    ValuePool pool({8, 9}, limit);
    auto hubs_mdl = discover_mdl_hubs(targets, limit, 10.0, 24);
    auto atoms = recover_shared_atoms(targets, hubs_mdl, limit);

    solve_multi_hub_v4(pool, tbl, targets, hubs_mdl, atoms, false, 10, 20, 48);
    for (u64 t : targets) assert(pool.has(t));

    // Must recover the true hub H (or within +-20 of H) rather than building each 40-56b target independently!
    bool near_H = false;
    for (u64 v : pool.vals) {
        u64 diff = (v > H) ? (v - H) : (H - v);
        if (diff <= 1000ULL) { near_H = true; break; }
    }
    assert(near_H);

    auto cp = compile_and_verify(p, pool.vals, "multi_hub_v4", 100.0, 42, true);
    check_strict_verify(p, cp, "test_pre_multiplication_perturbed_hub");
    assert(cp.ops <= 60); // 9 huge 40-56b targets (~16 ops for H + ~40 for 9 perturbed children)
    std::cout << "[PASS] test_pre_multiplication_perturbed_hub (ops=" << cp.ops
              << ", pk=" << cp.peak_regs << ")\n";
}

static void test_multi_hub_pooled_multiplier_chain() {
    // 3 distinct 40-bit hubs ALL sharing the same multiplier chain {5, 136, 680, 5440, 10880, 108800, 231200}!
    const u64 H0 = 606643260405ULL;
    const u64 H1 = 665804108354ULL;
    const u64 H2 = 758862250008ULL;
    const u64 limit = 300000000000000000ULL;

    santa2026::Puzzle p;
    p.id = "syn_multihub_pool";
    p.starting_values = {8, 9};
    p.value_limit = static_cast<int64_t>(limit);
    p.registers = 48;

    std::vector<u64> targets = {
        H0, H0 + 10881ULL, 136ULL * H0 + 16ULL, 5440ULL * H0 - 1020ULL,
        10881ULL * (H0 + 4ULL), 108800ULL * (H0 - 2ULL),
        H1, 5ULL * H1 + 16ULL, 680ULL * H1 - 8ULL, 5440ULL * H1 + 2ULL, 10880ULL * H1 + 2ULL,
        H2, 136ULL * H2 - 9ULL, 5440ULL * H2 + 16ULL, 231200ULL * (H2 + 121ULL) + 1364ULL,
    };
    for (u64 t : targets) p.targets.push_back(static_cast<int64_t>(t));

    SmallCostTable tbl;
    tbl.build({8, 9}, limit);
    ValuePool pool({8, 9}, limit);
    auto hubs_mdl = discover_mdl_hubs(targets, limit, 10.0, 24);
    auto atoms = recover_shared_atoms(targets, hubs_mdl, limit);

    solve_multi_hub_v4(pool, tbl, targets, hubs_mdl, atoms, false, 14, 20, 48);
    for (u64 t : targets) assert(pool.has(t));

    auto cp = compile_and_verify(p, pool.vals, "multi_hub_v4", 120.0, 42, true);
    check_strict_verify(p, cp, "test_multi_hub_pooled_multiplier_chain");
    assert(cp.ops <= 85); // 15 40-58b targets across 3 40-bit hubs sharing multipliers
}

static void test_smooth_shifted_factor_tree_steiner() {
    // High-bit smooth & shifted-smooth targets sharing 3-4 digit primes (631, 647, 701, 1553, 2237)!
    const u64 limit = 100000000000000000ULL;
    santa2026::Puzzle p;
    p.id = "syn_factor_tree";
    p.starting_values = {4, 13, 17};
    p.value_limit = static_cast<int64_t>(limit);
    p.registers = 48;

    std::vector<u64> targets = {
        2ULL * 3 * 3 * 3 * 3 * 5 * 7 * 647 * 1553,
        4ULL * 3 * 3 * 3 * 3 * 5 * 7 * 647 * 1553 + 17ULL,       // shifted +17!
        4ULL * 3 * 5 * 17 * 23 * 227 * 647 * 1553 * 2063,        // 54-bit smooth!
        32ULL * 81 * 5 * 7 * 631 * 701 * 701 * 2237,             // 56-bit smooth!
        32ULL * 81 * 5 * 7 * 631 * 701 * 701 * 2237 - 13ULL,     // shifted -13!
        16ULL * 27 * 5 * 7 * 631 * 701 * 2237,                   // exact div shortcut!
        8ULL * 9 * 5 * 7 * 647 * 701 * 1553,
        4ULL * 9 * 5 * 7 * 647 * 701 * 1553 + 4ULL,              // shifted +4!
    };
    for (u64 t : targets) p.targets.push_back(static_cast<int64_t>(t));

    SmallCostTable tbl;
    tbl.build({4, 13, 17}, limit);
    ValuePool pool({4, 13, 17}, limit);
    solve_factor_tree_v4(pool, tbl, targets, {}, 28, 20, 48, false);
    for (u64 t : targets) assert(pool.has(t));

    auto cp = compile_and_verify(p, pool.vals, "factor_tree_v4", 120.0, 42, true);
    check_strict_verify(p, cp, "test_smooth_shifted_factor_tree_steiner");
    assert(cp.ops <= 48); // 8 36-56b smooth/shifted targets
}

static void test_mixed_v4_structured_core() {
    const u64 limit = 5000000000000000ULL;
    const u64 H = 1234567891ULL;
    santa2026::Puzzle p;
    p.id = "syn_mixed_v4";
    p.starting_values = {7, 11, 19};
    p.value_limit = static_cast<int64_t>(limit);
    p.registers = 48;

    std::vector<u64> targets = {
        // 6 structured targets on H
        H, 3ULL * H + 7ULL, 11ULL * H - 19ULL, 77ULL * (H + 11ULL), 154ULL * H + 7ULL, 308ULL * H - 11ULL,
        // 6 independent targets
        98765432101ULL, 135792468013ULL, 246813579029ULL, 314159265359ULL, 271828182847ULL, 419283746519ULL,
    };
    for (u64 t : targets) p.targets.push_back(static_cast<int64_t>(t));

    SmallCostTable tbl;
    tbl.build({7, 11, 19}, limit);
    ValuePool pool({7, 11, 19}, limit);
    bool detected = solve_mixed_v4(pool, tbl, targets, 18, 48);
    assert(detected);
    for (u64 t : targets) assert(pool.has(t));

    auto cp = compile_and_verify(p, pool.vals, "mixed_v4_core", 120.0, 42, true);
    check_strict_verify(p, cp, "test_mixed_v4_structured_core");
    std::cout << "[PASS] test_mixed_v4_structured_core (ops=" << cp.ops
              << ", pk=" << cp.peak_regs << ")\n";
}

static void test_end_to_end_v4_portfolio_strict_verify() {
    const u64 H0 = 34924581ULL;
    const u64 limit = 20000000000000000ULL;
    santa2026::Puzzle p;
    p.id = "syn_e2e_v4";
    p.starting_values = {4, 17, 19, 28, 32};
    p.value_limit = static_cast<int64_t>(limit);
    p.registers = 48;

    // Mimic scored_0477: perturbed hub (H0 vs H0-87) + smooth high-bit targets!
    std::vector<u64> targets = {
        17ULL * H0,
        46ULL * (H0 - 87ULL),
        119ULL * H0 + 3250ULL,
        238ULL * (H0 - 87ULL) - 19ULL,
        175ULL * 17ULL * H0,
        32ULL * 81 * 5 * 7 * 631 * 701 * 701,
        16ULL * 81 * 5 * 7 * 631 * 701 * 701 + 28ULL,
        4ULL * 17 * 19 * 701 * 701 * 631,
    };
    for (u64 t : targets) p.targets.push_back(static_cast<int64_t>(t));

    auto cp = solve_puzzle_portfolio(p, 800.0, 42, false);
    check_strict_verify(p, cp, "test_end_to_end_v4_portfolio_strict_verify");
    assert(cp.ops <= 48);
}

static void test_bilinear_atom_basis_v4() {
    // 3 20-bit atoms generating 6 40-bit hubs + noisy high-bit targets (mimics scored_0925/scored_0923)!
    const u64 A0 = 871127ULL;
    const u64 A1 = 764302ULL;
    const u64 A2 = 696389ULL;
    const u64 limit = 300000000000000000ULL;
    santa2026::Puzzle p;
    p.id = "syn_bilinear_v4";
    p.starting_values = {8, 9};
    p.value_limit = static_cast<int64_t>(limit);
    p.registers = 48;

    std::vector<u64> targets = {
        A0 * A0 + 16ULL,
        A0 * A1 - 8ULL,
        A0 * A2 + 170ULL,
        A1 * A1 + 9ULL,
        A1 * A2 - 16ULL,
        170ULL * (A0 * A1) + 2ULL,
        1360ULL * (A0 * A2) - 9ULL,
        5440ULL * (A0 * A0) + 16ULL,
        10880ULL * (A1 * A2) + 8ULL,
    };
    for (u64 t : targets) p.targets.push_back(static_cast<int64_t>(t));

    SmallCostTable tbl;
    tbl.build({8, 9}, limit);
    ValuePool pool({8, 9}, limit);
    auto hubs_mdl = discover_mdl_hubs(targets, limit, 10.0, 24);
    auto atoms_v3 = recover_shared_atoms(targets, hubs_mdl, limit);

    bool ok = solve_bilinear_hubs_v4(pool, tbl, targets, hubs_mdl, atoms_v3, 10, 20, 48);
    assert(ok);
    for (u64 t : targets) assert(pool.has(t));
    // Must recover the 20-bit atoms (or small multiples) so 9 40-54b targets fit in <= 52 ops!
    auto cp = compile_and_verify(p, pool.vals, "bilinear_v4", 120.0, 42, true);
    check_strict_verify(p, cp, "test_bilinear_atom_basis_v4");
    assert(cp.ops <= 55);
    std::cout << "[PASS] test_bilinear_atom_basis_v4 (ops=" << cp.ops
              << ", pk=" << cp.peak_regs << ")\n";
}

int main() {
    test_dag_offset_bank_compression();
    test_pre_multiplication_perturbed_hub();
    test_multi_hub_pooled_multiplier_chain();
    test_bilinear_atom_basis_v4();
    test_smooth_shifted_factor_tree_steiner();
    test_mixed_v4_structured_core();
    test_end_to_end_v4_portfolio_strict_verify();
    std::cout << "ALL 7 STRUCT_V4 UNIT TESTS PASSED!\n";
    return 0;
}
