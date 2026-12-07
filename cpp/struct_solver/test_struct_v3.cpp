#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include "verifier.hpp"
#include "portfolio.hpp"

using namespace struct_solver;

static void test_cf_semiconvergents() {
    // 100*H + 3 vs 37*H - 2 with H = 1234567891ULL
    const u64 H = 1234567891ULL;
    const u64 ti = 37ULL * H - 2ULL;
    const u64 tj = 100ULL * H + 3ULL;
    std::vector<RationalFrac> fracs;
    collect_cf_rationals(tj, ti, 128, 4096, fracs);
    bool found = false;
    for (const auto& f : fracs) {
        if (f.p == 100 && f.q == 37) { found = true; break; }
    }
    assert(found && "collect_cf_rationals must recover 100/37");

    // Semiconvergent check: 7/3 where ratio is slightly off (7*H + 5 vs 3*H - 4)
    const u64 ti2 = 3ULL * H - 4ULL;
    const u64 tj2 = 7ULL * H + 5ULL;
    collect_cf_rationals(tj2, ti2, 128, 4096, fracs);
    bool found2 = false;
    for (const auto& f : fracs) {
        if (f.p == 7 && f.q == 3) { found2 = true; break; }
    }
    assert(found2 && "collect_cf_rationals must recover 7/3");
    std::cout << "[PASS] test_cf_semiconvergents\n";
}

static void test_rational_hub_recovery_and_refine() {
    // Synthetic q >= 2 cluster: 3*H+2, 5*H-1, 11*H+4, 19*H-3 (H itself is NOT a target!)
    const u64 H = 9876543211ULL;
    const u64 limit = 1000000000000000ULL;
    std::vector<u64> T = {
        3ULL * H + 2ULL,
        5ULL * H - 1ULL,
        11ULL * H + 4ULL,
        19ULL * H - 3ULL,
    };
    std::vector<u64> starts = {1};
    SmallCostTable tbl;
    tbl.build(starts, limit);
    ValuePool pool(starts, limit);
    BankContext ctx;
    ctx.build({1, 2, 3, 4, 5, 8, 16}, limit, 6);

    auto hubs = discover_rational_latent_hubs(T, limit, pool, ctx, tbl);
    bool found_H = false;
    for (u64 h : hubs) {
        if (h == H) { found_H = true; break; }
    }
    assert(found_H && "discover_rational_latent_hubs must recover exact latent H for q>=2 cluster");
    std::cout << "[PASS] test_rational_hub_recovery_and_refine\n";
}

static void test_exact_div_with_premultiply_shift() {
    // Pattern seen in scored_0007: u = 3*H + 2, t = 655 * (H + 159) + 1
    const u64 H = 200000000000ULL;
    const u64 u = 3ULL * H + 2ULL;
    const u64 t = 655ULL * (H + 159ULL) + 1ULL;
    const u64 limit = 1000000000000000000ULL;

    std::vector<u64> starts = {1};
    SmallCostTable tbl;
    tbl.build(starts, limit);
    ValuePool pool(starts, limit);
    pool.ensure_binary_chain(u);
    BankContext ctx;
    ctx.build({1, 2, 3, 4, 5, 8, 16}, limit, 6);

    auto ed = eval_exact_div_between(u, t, limit, pool, ctx, tbl);
    assert(ed.valid && "eval_exact_div_between must find valid exact-div edge with pre-multiply shift");
    assert(ed.div_k == 3 && ed.mul_k == 655);
    size_t before_ops = pool.non_start_count();
    bool ok = emit_exact_div_edge(pool, ctx, tbl, ed, t, 16);
    size_t added_ops = pool.non_start_count() - before_ops;
    assert(ok && pool.has(t) && "emit_exact_div_edge must build exact target t");
    assert(added_ops <= 20 && "exact-div with pre-multiply shift must beat direct binary synthesis (~45 ops)");
    std::cout << "[PASS] test_exact_div_with_premultiply_shift (mode=" << ed.mode
              << ", d_H=" << ed.d_H << ", added_ops=" << added_ops << ")\n";
}

static void test_bilinear_atom_recovery() {
    // 4 latent 17-bit atoms whose pairwise products generate targets
    const u64 A = 100003ULL, B = 131071ULL, C = 150001ULL, D = 180007ULL;
    const u64 limit = 1000000000000000000ULL;
    std::vector<u64> T = {
        A * A + 3ULL,
        2ULL * A * A - 5ULL,
        A * B + 7ULL,
        3ULL * A * B - 2ULL,
        B * B + 1ULL,
        A * C + 4ULL,
        B * C - 3ULL,
        2ULL * C * D + 5ULL,
        A * D - 1ULL,
        B * D + 9ULL,
    };
    std::sort(T.begin(), T.end());
    std::vector<u64> starts = {1};
    SmallCostTable tbl;
    tbl.build(starts, limit);
    ValuePool pool(starts, limit);
    BankContext ctx;
    ctx.build({1, 2, 3, 4, 5, 8, 16}, limit, 6);

    auto rat_hubs = discover_rational_latent_hubs(T, limit, pool, ctx, tbl);
    auto plan = recover_bilinear_atoms_v3(T, rat_hubs, limit, pool, ctx, tbl);
    assert(plan.atoms.size() >= 3 && "recover_bilinear_atoms_v3 must recover >= 3 of 4 latent atoms");
    assert(plan.deg2_covered >= 6 && "recovered atoms must cover >= 6 degree-2 targets");
    std::cout << "[PASS] test_bilinear_atom_recovery (atoms=" << plan.atoms.size()
              << ", deg2_cov=" << plan.deg2_covered << ")\n";
}

static void test_shifted_factorization_and_square() {
    // Target X = 27 * 40009^2 - 17 (near-square) AND smooth shifted product 513 * 1021 * 2053 + 13
    const u64 limit = 1000000000000000000ULL;
    std::vector<u64> starts = {1};
    SmallCostTable tbl;
    tbl.build(starts, limit);
    ValuePool pool(starts, limit);
    BankContext ctx;
    ctx.build({1, 2, 3, 4, 5, 8, 16}, limit, 6);

    const u64 X1 = 27ULL * 40009ULL * 40009ULL - 17ULL;
    auto fp1 = find_best_factored_plan(X1, pool, ctx, tbl, 2048, nullptr);
    assert(fp1.valid && fp1.sq_base > 1 && fp1.shift == 17);
    assert(run_factored_plan(pool, ctx, tbl, fp1, 16, false) == 1 && pool.has(X1));

    const u64 X2 = 513ULL * 1021ULL * 2053ULL + 13ULL;
    auto fp2 = find_best_factored_plan(X2, pool, ctx, tbl, 2048, nullptr);
    assert(fp2.valid);
    assert(run_factored_plan(pool, ctx, tbl, fp2, 16, false) == 1 && pool.has(X2));
    std::cout << "[PASS] test_shifted_factorization_and_square\n";
}

static void test_linear3_rescue() {
    const u64 limit = 1000000000000000000ULL;
    const u64 u = 12345678901ULL;
    const u64 v = 54321098765ULL;
    const u64 t = 3ULL * u + 2ULL * v - 7ULL;
    std::vector<u64> starts = {1};
    SmallCostTable tbl;
    tbl.build(starts, limit);
    ValuePool pool(starts, limit);
    pool.ensure_binary_chain(u);
    pool.ensure_binary_chain(v);
    BankContext ctx;
    ctx.build({1, 2, 3, 4, 5, 8, 16}, limit, 6);

    std::vector<u64> anchors = {u, v};
    auto le = find_best_linear3_edge(t, anchors, limit, pool, ctx, tbl);
    assert(le.valid && !le.is_diff_interp && le.a == 3 && le.b == 2 && le.e == -7);
    assert(emit_linear3_edge(pool, ctx, tbl, le, t, 16) && pool.has(t));
    std::cout << "[PASS] test_linear3_rescue\n";
}

static void test_end_to_end_portfolio_verify() {
    santa2026::Puzzle p;
    p.id = "unit_rat_v3";
    p.starting_values = {1};
    p.registers = 48;
    p.value_limit = 1000000000000000000LL;
    const i64 H = 3141592653LL;
    p.targets = {
        3 * H + 1, 5 * H - 2, 7 * H + 4, 11 * H - 3,
        13 * H + 2, 19 * H - 5, 29 * H + 3, 41 * H - 1
    };
    auto res = solve_puzzle_portfolio_topk(p, 500.0, 42, 1, false);
    assert(!res.empty() && res[0].valid);
    auto vr = santa2026::verify_program(p, res[0].program);
    assert(vr.valid && vr.peak_live_regs <= p.registers);
    std::cout << "[PASS] test_end_to_end_portfolio_verify (ops=" << res[0].ops
              << ", pk=" << res[0].peak_regs << ", strat=" << res[0].strategy << ")\n";
}

int main() {
    test_cf_semiconvergents();
    test_rational_hub_recovery_and_refine();
    test_exact_div_with_premultiply_shift();
    test_bilinear_atom_recovery();
    test_shifted_factorization_and_square();
    test_linear3_rescue();
    test_end_to_end_portfolio_verify();
    std::cout << "ALL STRUCT_SOLVER V3 UNIT TESTS PASSED!\n";
    return 0;
}
