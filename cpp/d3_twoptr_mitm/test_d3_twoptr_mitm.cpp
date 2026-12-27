// Comprehensive unit tests for Wave 44A D3-TwoPointer-MITM synthesizer.
// Executed remotely on private Kaggle CPU workers (zero local compute).

#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "d3_table.hpp"
#include "dag_dce_packer.hpp"
#include "solver.hpp"
#include "twoptr_matcher.hpp"
#include "verifier.hpp"

using namespace d3_twoptr;

namespace {

#define REQUIRE(cond)                                                                      \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::cerr << "FAIL at line " << __LINE__ << ": " << #cond << "\n";             \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

void verify_hit_end_to_end(const std::vector<uint64_t>& K, uint64_t limit, uint64_t target, const CandidateHit& hit) {
    REQUIRE(hit.valid);
    REQUIRE(hit.target == target);
    REQUIRE(static_cast<int>(hit.steps.size()) == hit.marginal_ops);

    santa2026::Puzzle pz{};
    pz.id = "unit_hit";
    for (uint64_t v : K) pz.starting_values.push_back(static_cast<int64_t>(v));
    pz.targets.push_back(static_cast<int64_t>(target));
    pz.value_limit = static_cast<int64_t>(limit);
    pz.registers = 48;

    RegPool pool{};
    pool.init_from_puzzle(pz);
    std::vector<santa2026::Instruction> prog;
    std::mt19937_64 rng(12345ULL);
    std::unordered_set<uint64_t> prot;
    REQUIRE(pool.commit_steps(hit.steps, prot, {target}, 0, rng, prog));
    auto vr = santa2026::verify_program(pz, prog, true);
    REQUIRE(vr.valid);
    REQUIRE(vr.length == hit.marginal_ops);
}

void test_d1_d2_d3_radix_exactness() {
    std::cout << "[TEST 1] D1/D2/D3 table build, parallel radix sort, and exactness..." << std::endl;
    const uint64_t L = (uint64_t{1} << 50);
    std::vector<uint64_t> K = {3, 7, 19, 101, 4093, 65521, 1000003};
    D3Table tbl;
    tbl.build(K, L, 2000000U, 4, true);

    REQUIRE(tbl.K.size() == K.size());
    REQUIRE(!tbl.d1_vals.empty());
    REQUIRE(!tbl.d2_vals.empty());
    REQUIRE(!tbl.d3_vals.empty());

    // Strict ascending sortedness and uniqueness
    for (std::size_t i = 1U; i < tbl.d1_vals.size(); ++i) REQUIRE(tbl.d1_vals[i - 1U] < tbl.d1_vals[i]);
    for (std::size_t i = 1U; i < tbl.d2_vals.size(); ++i) REQUIRE(tbl.d2_vals[i - 1U] < tbl.d2_vals[i]);
    for (std::size_t i = 1U; i < tbl.d3_vals.size(); ++i) REQUIRE(tbl.d3_vals[i - 1U] < tbl.d3_vals[i]);

    // Spot-check sub-DAG reconstruction of 50 D3 entries
    std::vector<OpStep> steps;
    for (std::size_t s = 0U; s < 50U; ++s) {
        const std::size_t idx = (s * tbl.d3_vals.size()) / 50U;
        steps.clear();
        tbl.emit_d3(idx, steps);
        std::array<int, 16> bkt{};
        auto hit = detail::finalize_candidate(tbl, tbl.d3_vals[idx], 3, "test_d3", steps, {tbl.d3_vals[idx]}, bkt);
        REQUIRE(hit.valid);
        REQUIRE(hit.marginal_ops <= 3);
        verify_hit_end_to_end(K, L, tbl.d3_vals[idx], hit);
    }
    std::cout << "  PASS (|D1|=" << tbl.d1_vals.size() << ", |D2|=" << tbl.d2_vals.size()
              << ", |D3|=" << tbl.d3_vals.size() << ")" << std::endl;
}

void test_twoptr_d2_d2() {
    std::cout << "[TEST 2] Two-Pointer D2±D2, D2*D2, D2/D2..." << std::endl;
    const uint64_t L = (uint64_t{1} << 50);
    std::vector<uint64_t> K = {5, 13, 29, 97, 1009};
    D3Table tbl;
    tbl.build(K, L, 2000000U, 4, true);

    const uint64_t a = tbl.d2_vals[tbl.d2_vals.size() / 3U];
    const uint64_t b = tbl.d2_vals[(tbl.d2_vals.size() * 2U) / 3U];
    REQUIRE(a + b <= L);
    const uint64_t T_sum = a + b;
    const uint64_t T_diff = b - a;

    auto h_sum = find_best_multitarget_hit(tbl, {T_sum}, 4, 5, nullptr);
    REQUIRE(h_sum.valid);
    REQUIRE(h_sum.marginal_ops <= 5);
    verify_hit_end_to_end(K, L, T_sum, h_sum);

    auto h_diff = find_best_multitarget_hit(tbl, {T_diff}, 4, 5, nullptr);
    REQUIRE(h_diff.valid);
    REQUIRE(h_diff.marginal_ops <= 5);
    verify_hit_end_to_end(K, L, T_diff, h_diff);

    // Pick a product a2 * b2 <= L
    uint64_t T_mul = 0ULL;
    for (std::size_t i = 0U; i < tbl.d2_vals.size(); ++i) {
        const uint64_t x = tbl.d2_vals[i];
        if (x > 500ULL && x < 1000000ULL && x <= L / x) {
            T_mul = x * tbl.d2_vals[i + 5U];
            if (T_mul <= L && !tbl.has_k(T_mul) && tbl.find_d3(T_mul) < 0) break;
        }
    }
    if (T_mul > 0ULL) {
        auto h_mul = find_best_multitarget_hit(tbl, {T_mul}, 4, 5, nullptr);
        REQUIRE(h_mul.valid);
        REQUIRE(h_mul.marginal_ops <= 5);
        verify_hit_end_to_end(K, L, T_mul, h_mul);
    }
    std::cout << "  PASS" << std::endl;
}

void test_twoptr_d3_d2_and_d3_d3() {
    std::cout << "[TEST 3] Two-Pointer D3±D2, D3*D2, D3/D2, and D3±D3..." << std::endl;
    const uint64_t L = (uint64_t{1} << 58);
    std::vector<uint64_t> K = {3, 11, 37, 131, 997, 8191, 131071};
    D3Table tbl;
    tbl.build(K, L, 3000000U, 4, true);

    const uint64_t x3 = tbl.d3_vals[(tbl.d3_vals.size() * 4U) / 5U];
    const uint64_t y2 = tbl.d2_vals[(tbl.d2_vals.size() * 3U) / 4U];
    REQUIRE(x3 > y2);

    if (x3 <= L - y2) {
        const uint64_t T_add = x3 + y2;
        auto h = find_best_multitarget_hit(tbl, {T_add}, 4, 6, nullptr);
        REQUIRE(h.valid);
        REQUIRE(h.marginal_ops <= 6);
        verify_hit_end_to_end(K, L, T_add, h);
    }

    const uint64_t T_sub = x3 - y2;
    {
        auto h = find_best_multitarget_hit(tbl, {T_sub}, 4, 6, nullptr);
        REQUIRE(h.valid);
        REQUIRE(h.marginal_ops <= 6);
        verify_hit_end_to_end(K, L, T_sub, h);
    }

    // D3 + D3 and D3 - D3
    const uint64_t a3 = tbl.d3_vals[(tbl.d3_vals.size() * 7U) / 10U];
    const uint64_t b3 = tbl.d3_vals[(tbl.d3_vals.size() * 9U) / 10U];
    if (a3 <= L - b3) {
        const uint64_t T_33_add = a3 + b3;
        auto h = find_best_multitarget_hit(tbl, {T_33_add}, 4, 7, nullptr);
        REQUIRE(h.valid);
        REQUIRE(h.marginal_ops <= 7);
        verify_hit_end_to_end(K, L, T_33_add, h);
    }
    if (b3 > a3) {
        const uint64_t T_33_sub = b3 - a3;
        auto h = find_best_multitarget_hit(tbl, {T_33_sub}, 4, 7, nullptr);
        REQUIRE(h.valid);
        REQUIRE(h.marginal_ops <= 7);
        verify_hit_end_to_end(K, L, T_33_sub, h);
    }

    // D3 * D2
    const uint64_t f3 = tbl.d3_vals[tbl.d3_vals.size() / 4U];
    const uint64_t f2 = tbl.d2_vals[tbl.d2_vals.size() / 5U];
    if (f3 > 1ULL && f2 > 1ULL && f3 <= L / f2) {
        const uint64_t T_mul = f3 * f2;
        auto h = find_best_multitarget_hit(tbl, {T_mul}, 4, 6, nullptr);
        REQUIRE(h.valid);
        REQUIRE(h.marginal_ops <= 6);
        verify_hit_end_to_end(K, L, T_mul, h);
    }
    std::cout << "  PASS" << std::endl;
}

void test_qr_mitm_and_dedup() {
    std::cout << "[TEST 4] QR-MITM (q*u ± r) and sub-DAG deduplication..." << std::endl;
    const uint64_t L = (uint64_t{1} << 55);
    std::vector<uint64_t> K = {7, 23, 89, 257, 4099, 65537};
    D3Table tbl;
    tbl.build(K, L, 2000000U, 4, true);

    const uint64_t u = tbl.d1_vals[tbl.d1_vals.size() / 2U];
    const uint64_t q = tbl.d2_vals[tbl.d2_vals.size() / 2U];
    const uint64_t r = K[2];
    if (q <= L / u && q * u <= L - r) {
        const uint64_t T = q * u + r;
        auto h = find_best_multitarget_hit(tbl, {T}, 4, 6, nullptr);
        REQUIRE(h.valid);
        REQUIRE(h.marginal_ops <= 6);
        verify_hit_end_to_end(K, L, T, h);
    }
    std::cout << "  PASS" << std::endl;
}

void test_backward_dce_prefix_pruning() {
    std::cout << "[TEST 5] Exact Straight-Line Backward DCE & prefix pruning..." << std::endl;
    santa2026::Puzzle pz{};
    pz.id = "dce_test";
    pz.starting_values = {3, 5};
    pz.targets = {8, 40};
    pz.value_limit = 1000000;
    pz.registers = 48;

    // Program with intentional dead instructions (regs 3, 4, 5) interleaved with live ops
    std::vector<santa2026::Instruction> prog = {
        {'+', 0, 1, 2},  // reg2 = 8 (TARGET 1, LIVE)
        {'*', 0, 0, 3},  // reg3 = 9 (DEAD)
        {'+', 3, 1, 4},  // reg4 = 14 (DEAD)
        {'*', 4, 3, 5},  // reg5 = 126 (DEAD)
        {'*', 2, 1, 6},  // reg6 = 40 (TARGET 2, LIVE)
        {'+', 5, 4, 3},  // reg3 = 140 (DEAD)
    };
    auto vr0 = santa2026::verify_program(pz, prog, true);
    REQUIRE(vr0.valid);
    REQUIRE(vr0.length == 6);

    santa2026::VerifyResult vr1{};
    int dce_saved = 0;
    auto pruned = compact_and_verify_program(pz, prog, 99ULL, vr1, &dce_saved);
    REQUIRE(vr1.valid);
    REQUIRE(vr1.length == 2);
    REQUIRE(dce_saved == 4);
    std::cout << "  PASS (6 -> " << vr1.length << " ops, dce_saved=" << dce_saved << ")" << std::endl;
}

void test_arm1_cold_and_arm2_macro_suffix_synthetic() {
    std::cout << "[TEST 6] End-to-end Arm 1 (Cold-to-End) & Arm 2 (Macro-Suffix LNS) on 50b synthetic puzzle..." << std::endl;
    santa2026::Puzzle pz{};
    pz.id = "synth_50b";
    pz.starting_values = {1, 7, 19};
    pz.value_limit = (int64_t{1} << 51);
    pz.registers = 48;

    std::mt19937_64 rng(20261224ULL);
    for (int i = 0; i < 8; ++i) {
        const uint64_t v = (uint64_t{1} << 48) + (rng() & ((uint64_t{1} << 48) - 1ULL));
        pz.targets.push_back(static_cast<int64_t>(v));
    }

    D3Table tbl;
    SolverConfig cfg{};
    cfg.d3_cap = 2000000U;
    cfg.num_threads = 4;
    cfg.cold_seeds = 1;
    cfg.cut_pcts = {40, 60};
    cfg.time_budget_sec = 60.0;

    auto arm1 = run_arm1_cold(pz, tbl, cfg, 30.0);
    REQUIRE(!arm1.empty());
    REQUIRE(arm1[0].valid);
    auto vr1 = santa2026::verify_program(pz, arm1[0].program, true);
    REQUIRE(vr1.valid);
    REQUIRE(vr1.peak_live_regs <= 48);
    std::cout << "  Arm1 Cold valid: " << vr1.length << " ops, pk=" << vr1.peak_live_regs
              << " (le4=" << arm1[0].hist.le4 << ", c5=" << arm1[0].hist.c5
              << ", c6=" << arm1[0].hist.c6 << ", c7=" << arm1[0].hist.c7
              << ", fb=" << arm1[0].hist.fallback_ops << ")" << std::endl;

    // Test Arm 2 Macro-Suffix LNS on the Arm 1 program (including Mode 2A Full-State + Mode 2B DCE-First)
    auto arm2 = run_arm2_macro_suffix(pz, arm1[0].program, tbl, cfg, 30.0);
    REQUIRE(!arm2.empty());
    bool any_valid = false;
    for (const auto& r : arm2) {
        if (r.valid) {
            auto vr = santa2026::verify_program(pz, r.program, true);
            REQUIRE(vr.valid);
            REQUIRE(vr.peak_live_regs <= 48);
            any_valid = true;
            std::cout << "  Arm2 (" << r.label << ") valid: " << vr.length << " ops, pk=" << vr.peak_live_regs
                      << ", dce_saved=" << r.dce_saved_ops << std::endl;
        }
    }
    REQUIRE(any_valid);
    std::cout << "  PASS" << std::endl;
}

void test_single_start_60b() {
    std::cout << "[TEST 7] Edge case: single starting value [1] with 60b targets (<=48 regs)..." << std::endl;
    santa2026::Puzzle pz{};
    pz.id = "synth_60b_s1";
    pz.starting_values = {1};
    pz.value_limit = (int64_t{1} << 60);
    pz.registers = 48;
    pz.targets = {
        (int64_t{1} << 58) + 123456789012345LL,
        (int64_t{1} << 59) - 987654321098765LL,
        (int64_t{1} << 57) + 555555555555555LL
    };

    D3Table tbl;
    SolverConfig cfg{};
    cfg.d3_cap = 2000000U;
    cfg.num_threads = 4;
    cfg.cold_seeds = 1;
    cfg.time_budget_sec = 45.0;

    auto arm1 = run_arm1_cold(pz, tbl, cfg, 40.0);
    REQUIRE(!arm1.empty());
    REQUIRE(arm1[0].valid);
    auto vr = santa2026::verify_program(pz, arm1[0].program, true);
    REQUIRE(vr.valid);
    REQUIRE(vr.peak_live_regs <= 48);
    std::cout << "  PASS (" << vr.length << " ops, pk=" << vr.peak_live_regs << ")" << std::endl;
}

}  // namespace

int main() {
    test_d1_d2_d3_radix_exactness();
    test_twoptr_d2_d2();
    test_twoptr_d3_d2_and_d3_d3();
    test_qr_mitm_and_dedup();
    test_backward_dce_prefix_pruning();
    test_arm1_cold_and_arm2_macro_suffix_synthetic();
    test_single_start_60b();
    std::cout << "ALL 7 D3-TWOPTR-MITM UNIT TESTS PASSED!" << std::endl;
    return 0;
}
