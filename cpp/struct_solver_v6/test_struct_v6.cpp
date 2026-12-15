// Clean-room C++20 Unit Tests for StructSolver v6.
// Tests:
//   1) Exact 64-bit Miller-Rabin, Pollard-Rho factorization, and ceiling-safe guards
//   2) Module A: Signed VAC Beam+ILS with EXACT DIVISION (v_a - v_b) + ceiling guard + GCD shortcuts
//   3) Module B: Clean-room LLL recovering exact division relation d*T_k = a*T_i +/- b*T_j,
//      3-target linear relation, rank-2 hidden generators, and Edmonds/Beam acyclic DAG ordering
//   4) Module C: SDA-LLL Euclidean hub recovery with non-zero remainders + high-ceiling guard (T > 0.9*L)
//   5) Module D: Warm-start sub-DAG grafting (--init-csv) strictly improving a suboptimal warm program
//   6) End-to-end portfolio strict verification (santa2026::verify_program, 0 invalid, peak <= 48)

#include <cassert>
#include <iostream>
#include <vector>

#include "../include/verifier.hpp"
#include "portfolio_v6.hpp"

using namespace struct_v6;

static void test_math_and_ceiling_guards() {
    std::cout << "[TEST 1] 64-bit primality, Pollard-Rho, and ceiling guards... ";
    assert(is_prime(2));
    assert(is_prime(1000000007ULL));
    assert(is_prime(1000000000039ULL));
    assert(!is_prime(1000000007ULL * 1000000009ULL));

    u64 semiprime = 104729ULL * 1299709ULL;
    auto facs = factorize_full(semiprime, 20000);
    assert(facs.size() == 2);
    assert(facs[0].first == 104729ULL && facs[0].second == 1);
    assert(facs[1].first == 1299709ULL && facs[1].second == 1);

    // High-ceiling signed_divmod_safe must NEVER overshoot limit!
    u64 lim = 100000ULL;
    u64 T = 99990ULL;
    u64 H = 33334ULL; // 3 * H = 100002 > lim, so q must stay floor = 2!
    u64 q = 0;
    i64 r = 0;
    signed_divmod_safe(T, H, lim, q, r);
    assert(q == 2ULL);
    assert(static_cast<u128>(q) * H <= lim);
    assert(static_cast<i128>(q) * H + r == static_cast<i128>(T));

    u64 out = 0;
    assert(!safe_mul(lim, 2ULL, lim, out));
    assert(!safe_div(100ULL, 3ULL, lim, out));
    assert(safe_div(99ULL, 3ULL, lim, out) && out == 33ULL);
    std::cout << "PASS\n";
}

static void test_module_a_vac_exact_div_and_ceiling() {
    std::cout << "[TEST 2] Module A: Signed VAC with exact division + ceiling guard + GCD shortcut... ";
    // Synthetic exponent lattice where building LCM (2,2,2) and dividing by p0, p1, p2 beats mul-only!
    // Basis: {3, 5, 7}
    // Targets: (2,2,1), (2,1,2), (1,2,2), (2,2,2) -> values 3^2*5^2*7=1575, 3^2*5*7^2=2205, 3*5^2*7^2=3675, 11025
    std::vector<u64> basis{3ULL, 5ULL, 7ULL};
    auto mk = [](uint8_t a, uint8_t b, uint8_t c) {
        ExpVec v;
        v.dim = 3;
        v.e[0] = a; v.e[1] = b; v.e[2] = c;
        return v;
    };
    std::vector<ExpVec> tvecs{mk(2, 2, 1), mk(2, 1, 2), mk(1, 2, 2), mk(2, 2, 2)};
    u64 lim_high = 1000000ULL;
    VacChain ch = optimize_signed_vac(basis, tvecs, {}, lim_high, 16, 20, 200.0, 42);
    assert(ch.all_covered);
    assert(verify_vac_chain(ch, basis, tvecs, lim_high));
    // Building (2,2,2) takes 3 ops (e.g. 3*5=15, 15*7=105, 105*105=11025), then 3 exact divs = 6 ops total!
    assert(ch.ops <= 7);
    assert(ch.div_ops >= 1);

    // Ceiling guard test: when value_limit = 5000 (< LCM 11025), VAC MUST still succeed without overflowing 5000!
    std::vector<ExpVec> tvecs_low{mk(2, 2, 1), mk(2, 1, 2), mk(1, 2, 2)};
    VacChain ch_low = optimize_signed_vac(basis, tvecs_low, {}, 5000ULL, 16, 20, 200.0, 42);
    assert(ch_low.all_covered);
    assert(verify_vac_chain(ch_low, basis, tvecs_low, 5000ULL));
    for (const auto& nd : ch_low.nodes) {
        assert(nd.val >= 1ULL && nd.val <= 5000ULL);
    }

    // End-to-end puzzle with exact GCD & smooth structure
    santa2026::Puzzle pz;
    pz.id = "unit_vac";
    pz.starting_values = {3, 5, 7};
    pz.targets = {1575, 2205, 3675, 11025, 11025 + 1575 * 4}; // last target = T + g*k!
    pz.value_limit = 500000;
    pz.registers = 48;
    auto so = solve_puzzle_v6(pz, 1500.0, 42, false, nullptr);
    assert(so.best.valid);
    auto vr = santa2026::verify_program(pz, so.best.program, true);
    assert(vr.valid);
    assert(vr.length <= 12);
    std::cout << "PASS (vac_ops=" << ch.ops << ", div_ops=" << ch.div_ops
              << ", puzzle_ops=" << vr.length << ")\n";
}

static void test_module_b_lll_relations_and_edmonds() {
    std::cout << "[TEST 3] Module B: Clean-room LLL exact-div relations, hidden generators, Edmonds/Beam DAG... ";
    // Synthetic targets with exact small-coefficient division relation:
    //   T0 = 100003, T1 = 150011
    //   3 * T2 = 2 * T0 + 5 * T1  -> T2 = (200006 + 750055) / 3 = 950061 / 3 = 316687!
    //   T3 = 2 * T0 + T1 - T2 = 200006 + 150011 - 316687 = 33330 (ternary LLL relation!)
    //   T4 = 4 * T2 + 7 = 1266755
    u64 T0 = 100003ULL;
    u64 T1 = 150011ULL;
    assert((2ULL * T0 + 5ULL * T1) % 3ULL == 0ULL);
    u64 T2 = (2ULL * T0 + 5ULL * T1) / 3ULL; // 316687
    u64 T3 = 2ULL * T0 + T1 - T2;            // 33330
    u64 T4 = 4ULL * T2 + 7ULL;               // 1266755

    std::vector<u64> starts{2ULL, 3ULL, 5ULL};
    std::vector<u64> targets{T0, T1, T2, T3, T4};
    u64 lim = 100000000ULL;
    SmallCostTable tbl;
    tbl.build(starts, lim);
    ValuePool pool(starts, lim);

    auto edges = discover_target_hyperedges_lll(targets, lim, tbl, pool, 64, 300.0);
    bool found_div_rel = false;
    for (const auto& e : edges) {
        if (e.kind == HyperEdgeKind::BinaryLLL && e.dst == 2 && e.d == 3) {
            found_div_rel = true;
            break;
        }
    }
    assert(found_div_rel);

    // Check Edmonds Arborescence produces valid acyclic permutation of all 5 targets
    auto [topo, eidx] = solve_edmonds_arborescence(5, edges);
    assert(topo.size() == 5);
    assert(eidx.size() == 5);
    std::unordered_set<int> seen(topo.begin(), topo.end());
    assert(seen.size() == 5);

    // Full Module B solve
    auto lr = solve_lll_target_dag(pool, tbl, targets, 64, 16, 300.0);
    assert(lr.ok);
    for (u64 t : targets) assert(pool.has(t));

    // Rank-2 Hidden-Generator Recovery test: H1 = 7919, H2 = 104729
    u64 H1 = 7919ULL, H2 = 104729ULL;
    std::vector<u64> g_targets{
        3 * H1 + 2 * H2 + 5,
        5 * H1 + H2 - 3,
        H1 + 4 * H2 + 11,
        7 * H1 + 3 * H2,
        2 * H1 + 6 * H2 - 7,
        4 * H1 + 5 * H2 + 2
    };
    ValuePool gpool(starts, lim);
    auto hgr = solve_hidden_generators_lll(gpool, tbl, g_targets, {H1, H2, 12345ULL}, 2, 300.0);
    assert(hgr.found);
    assert(hgr.explained_targets >= 5);
    std::cout << "PASS (lll_bin=" << lr.binary_lll_used << ", lll_div=" << lr.exact_div_edges_used
              << ", hgen_explained=" << hgr.explained_targets << "/6)\n";
}

static void test_module_c_euclidean_sda_and_high_ceiling() {
    std::cout << "[TEST 4] Module C: SDA-LLL hub recovery with non-zero remainders + high-ceiling guard... ";
    // Hidden hub H = 412319 with NON-ZERO remainders on EVERY target (so pairwise GCD == 1!)
    u64 H = 412319ULL;
    std::vector<u64> targets{
        7 * H + 13,
        11 * H - 19,
        19 * H + 37,
        23 * H - 11,
        31 * H + 29,
        47 * H - 5
    };
    // High ceiling: max target = 47*412319 - 5 = 19378988, set limit = 19500000 (T > 0.99 * limit!)
    u64 lim = 19500000ULL;
    std::vector<u64> starts{2ULL, 5ULL, 7ULL};
    SmallCostTable tbl;
    tbl.build(starts, lim);
    ValuePool pool(starts, lim);

    auto hubs = discover_euclidean_hubs_v6(targets, lim, tbl, pool, 8.0, 12, 300.0);
    bool recovered = false;
    for (const auto& eh : hubs) {
        if (eh.H == H) { recovered = true; break; }
    }
    assert(recovered);

    auto er = solve_euclidean_hubs_v6(pool, tbl, targets, hubs, 4, 300.0);
    assert(er.ok);

    santa2026::Puzzle pz;
    pz.id = "unit_euc_high_ceil";
    pz.starting_values = {2, 5, 7};
    for (u64 t : targets) pz.targets.push_back(static_cast<int64_t>(t));
    pz.value_limit = static_cast<int64_t>(lim);
    pz.registers = 48;

    auto cp = compile_and_verify(pz, pool.vals, "euc_test", "euclidean_hub", 150.0, 42, true);
    assert(cp.valid);
    auto vr = santa2026::verify_program(pz, cp.program, true);
    assert(vr.valid);
    assert(vr.peak_live_regs <= 48);
    std::cout << "PASS (recovered H=" << H << ", ops=" << vr.length
              << ", peak=" << vr.peak_live_regs << ")\n";
}

static void test_module_d_warm_graft_and_portfolio() {
    std::cout << "[TEST 5] Module D: Warm-start sub-DAG grafting strictly beats suboptimal warm program... ";
    // Build a puzzle with 8 targets sharing a hidden hub H = 54321 and smooth multiples,
    // plus a deliberately bloated binary warm-start program.
    santa2026::Puzzle pz;
    pz.id = "unit_warm_graft";
    pz.starting_values = {3, 7};
    u64 H = 54321ULL;
    pz.targets = {
        static_cast<int64_t>(2 * H + 3),
        static_cast<int64_t>(3 * H + 7),
        static_cast<int64_t>(5 * H - 3),
        static_cast<int64_t>(7 * H + 1),
        static_cast<int64_t>(11 * H - 7),
        static_cast<int64_t>(13 * H + 4),
        static_cast<int64_t>(17 * H - 2),
        static_cast<int64_t>(21 * H + 7)
    };
    pz.value_limit = 50000000LL;
    pz.registers = 48;

    // Build naive binary warm program
    ValuePool warm_pool({3ULL, 7ULL}, static_cast<u64>(pz.value_limit));
    for (int64_t t : pz.targets) warm_pool.ensure_binary_chain(static_cast<u64>(t));
    auto warm_cp = compile_and_verify(pz, warm_pool.vals, "naive_warm", "warm_init", 120.0, 1, true);
    assert(warm_cp.valid);

    auto so = solve_puzzle_v6(pz, 2000.0, 42, false, &warm_cp.program);
    assert(so.best.valid);
    auto vr = santa2026::verify_program(pz, so.best.program, true);
    assert(vr.valid);
    assert(vr.peak_live_regs <= 48);
    assert(vr.length < warm_cp.ops);
    std::cout << "PASS (warm=" << warm_cp.ops << " -> v6=" << vr.length
              << " via " << so.best.strategy << " [" << so.best.module << "])\n";
}

static void test_v61_mitm3_anchored_lll_and_hub_drop() {
    std::cout << "[TEST 6] v6.1: 3-op MITM (Off1 x Off1), Free-Pool-Anchored LLL, and DropHub cluster finder... ";
    const u64 lim = 10000000000ULL;
    const std::vector<u64> starts = {5ULL, 11ULL};
    SmallCostTable tbl;
    tbl.build(starts, lim);

    // 6a. Test 3-op Parallel MITM (Off1 x Off1):
    // base has {5, 11, 100, 300}. Off1 has (100+11)=111 and (300-5)=295.
    // Target T = 111 * 295 = 32745 is 3 ops from base via Off1 x Off1!
    std::vector<u64> base = {5ULL, 11ULL, 100ULL, 300ULL};
    auto off1 = build_off1_table(base, lim, 60000);
    ValuePool rep;
    bool ok3 = try_lll_or_off1_replace_target(32745ULL, 4, base, starts, lim, tbl, off1, rep, false);
    assert(ok3 && rep.has(32745ULL));
    assert(rep.vals.size() - base.size() <= 3);

    // 6b. Test Free-Pool-Anchored LLL:
    // Free anchors include A0=100003 and A1=200009; targets T0 = (3*A0 + 2*A1)/5 = 140005? wait check exact div:
    // 3*100003 = 300009, 2*200009 = 400018 -> sum = 700027 (not /5). Let's make exact:
    // A0 = 100005, A1 = 200010 -> T0 = (3*A0 + 2*A1) / 5 = 140007, T1 = 2*A0 + A1 = 400020!
    std::vector<u64> anchors = {5ULL, 11ULL, 100005ULL, 200010ULL};
    std::vector<u64> sub_t = {140007ULL, 400020ULL, 540027ULL};
    ValuePool ap = make_seeded_pool(starts, lim, anchors);
    auto anc_res = solve_lll_target_dag_with_anchors(ap, tbl, sub_t, anchors, 32, 12, 150.0);
    assert(anc_res.ok);
    assert(ap.has(140007ULL) && ap.has(400020ULL) && ap.has(540027ULL));
    assert(ap.vals.size() - anchors.size() <= 9);

    // 6c. Test DropHub cluster finder on a real multi-target program with shared internal hub
    santa2026::Puzzle pz;
    pz.id = "unit_drophub";
    pz.starting_values = {3, 7};
    u64 H1 = 7777ULL;
    u64 H2 = 12345ULL;
    pz.targets = {
        static_cast<int64_t>(2 * H1 + 3),
        static_cast<int64_t>(3 * H1 + 7),
        static_cast<int64_t>(5 * H1 - 3),
        static_cast<int64_t>(2 * H2 + 7),
        static_cast<int64_t>(3 * H2 - 3),
        static_cast<int64_t>(5 * H2 + 3)
    };
    pz.value_limit = 50000000LL;
    pz.registers = 48;
    ValuePool vp({3ULL, 7ULL}, static_cast<u64>(pz.value_limit));
    vp.ensure_value(H1, tbl);
    vp.ensure_value(H2, tbl);
    for (int64_t t : pz.targets) {
        u64 tv = static_cast<u64>(t);
        if (!vp.try_build_in_1(tv)) vp.ensure_value(tv, tbl);
    }
    auto cp = compile_and_verify(pz, vp.vals, "hub_test", "warm_init", 120.0, 1, true);
    assert(cp.valid);
    ExecutedDag dag = trace_program_dag(pz, cp.program);
    auto clusters = find_hub_drop_and_pair_clusters(dag, {
        static_cast<u64>(pz.targets[0]), static_cast<u64>(pz.targets[1]),
        static_cast<u64>(pz.targets[2]), static_cast<u64>(pz.targets[3]),
        static_cast<u64>(pz.targets[4]), static_cast<u64>(pz.targets[5])
    });
    assert(!clusters.empty());
    std::cout << "PASS (mitm3_added=" << (rep.vals.size() - base.size())
              << ", anc_bin=" << anc_res.binary_lll_used << ", anc_div=" << anc_res.exact_div_edges_used
              << ", anc_added=" << (ap.vals.size() - anchors.size())
              << ", drop_clusters=" << clusters.size()
              << ", top_freed=" << clusters[0].freed_ops << ")\n";
}
int main() {
    std::cout << std::unitbuf;
    test_math_and_ceiling_guards();
    test_module_a_vac_exact_div_and_ceiling();
    test_module_b_lll_relations_and_edmonds();
    test_module_c_euclidean_sda_and_high_ceiling();
    test_module_d_warm_graft_and_portfolio();
    test_v61_mitm3_anchored_lll_and_hub_drop();
    std::cout << "ALL 6/6 STRUCT_SOLVER_V6 UNIT TESTS PASSED!\n";
    return 0;
}
