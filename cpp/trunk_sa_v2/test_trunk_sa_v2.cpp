// ASan/UBSan Unit Test Suite for Wave 27 Track A: TrunkSA-v2 (`cpp/trunk_sa_v2/`).

#include "cold_init.hpp"
#include "common.hpp"
#include "repair_engine.hpp"
#include "trunk_sa_v2.hpp"

#include <cassert>
#include <iostream>
#include <unordered_set>
#include <vector>

using namespace tsa2;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "FAIL at line " << __LINE__ << ": " << #cond << "\n"; \
        std::exit(1); \
    } \
} while (0)

void test_overlay_d1_exact_equivalence() {
    std::vector<uint64_t> base = {7, 19, 53, 127, 311, 499};
    const uint64_t vlim = 1000000000ULL;
    GenU64Map lmap(64);
    for (size_t i = 0; i < base.size(); ++i) lmap.insert_if_absent(base[i], static_cast<int32_t>(i));
    D1Table base_d1;
    base_d1.build(base, vlim, &lmap);

    OverlayD1 ov;
    ov.reset(&base_d1, base, vlim);

    std::vector<uint64_t> extras = {1007, 15917, 15917 + 127};
    std::vector<uint64_t> full_live = base;
    for (uint64_t ex : extras) {
        ov.add_value(ex);
        full_live.push_back(ex);
    }
    std::sort(full_live.begin(), full_live.end());
    full_live.erase(std::unique(full_live.begin(), full_live.end()), full_live.end());

    GenU64Map fmap(128);
    for (size_t i = 0; i < full_live.size(); ++i) fmap.insert_if_absent(full_live[i], static_cast<int32_t>(i));
    D1Table ref_d1;
    ref_d1.build(full_live, vlim, &fmap);

    // Every entry in ref_d1 MUST be found in ov with valid arithmetic!
    for (const auto& e : ref_d1.entries) {
        D1Entry got;
        CHECK(ov.find(e.val, got));
        CHECK(got.val == e.val);
        uint64_t chk = 0;
        CHECK(eval_op(got.op, got.a, got.b, vlim, chk) && chk == e.val);
        CHECK(ov.has_live(got.a) && ov.has_live(got.b));
    }

    // Verify O(1) rollback: after reset, extras are no longer live!
    ov.reset(&base_d1, base, vlim);
    CHECK(!ov.has_live(15917));
    CHECK(ov.delta.empty());
    std::cout << "[PASS] test_overlay_d1_exact_equivalence (checked " << ref_d1.entries.size() << " entries)\n";
}

void test_deep_recipe_closers_30b_40b() {
    PuzzleData pz;
    pz.id = "synth_40b_closer";
    pz.starting_values = {19, 31, 97, 251, 509};
    // Construct a known 40b puzzle with bilinear Q*M + R, exact div, and target-diff!
    const uint64_t m1 = 509ULL * 509ULL + 97ULL;  // 259178 (~18b)
    const uint64_t m2 = 251ULL * 509ULL * 19ULL;  // 2427421 (~21b)
    const uint64_t t1 = m1 * m2 + 251ULL;         // ~39b bilinear
    const uint64_t t2 = t1 + (97ULL * 509ULL + 19ULL);  // target-diff from t1!
    const uint64_t t3 = (m1 * m2 - 31ULL) / 1ULL;
    pz.targets = {t1, t2, t3};
    pz.value_limit = t2 * 3ULL;
    pz.registers = 48;

    PuzzleCtx ctx;
    ctx.init(pz);
    RepairScratch sc;
    std::vector<uint64_t> live = {19, 31, 97, 251, 509, m1, m2};
    std::sort(live.begin(), live.end());
    GenU64Map lmap(64);
    for (size_t i = 0; i < live.size(); ++i) lmap.insert_if_absent(live[i], static_cast<int32_t>(i));
    sc.base_d1.build(live, ctx.vlim, &lmap);
    sc.ov.reset(&sc.base_d1, live, ctx.vlim);

    // t1 = m1*m2 + 251 should close in 2 ops!
    TargetRecipe r1;
    CHECK(find_deep_recipe(0, t1, ctx, sc.ov, 4, sc, r1));
    CHECK(r1.len <= 2);
    for (int k = 0; k < r1.len; ++k) sc.ov.add_value(r1.steps[k].val);

    // t2 = t1 + (97*509 + 19) should close in <= 3 ops via target-difference chain!
    TargetRecipe r2;
    CHECK(find_deep_recipe(1, t2, ctx, sc.ov, 4, sc, r2));
    CHECK(r2.len <= 3);
    std::cout << "[PASS] test_deep_recipe_closers_30b_40b (t1_ops=" << r1.len << ", t2_ops=" << r2.len << ")\n";
}

void test_stage1_cold_init_30b_and_40b_nstart2() {
    // Test 30b with n_start=5, K=10 AND 40b with n_start=2, K=16 (hardest cold shape!)
    for (int mode = 0; mode < 2; ++mode) {
        PuzzleData pz;
        pz.id = (mode == 0) ? "synth_30b_k10" : "synth_40b_n2_k16";
        pz.starting_values = (mode == 0) ? std::vector<uint64_t>{41, 113, 211, 353, 487}
                                         : std::vector<uint64_t>{13, 29};
        Rng rng(mode == 0 ? 12345ULL : 67890ULL);
        int K = (mode == 0) ? 10 : 16;
        uint64_t lo = (mode == 0) ? (1ULL << 28) : (1ULL << 38);
        uint64_t span = (mode == 0) ? (1ULL << 29) : (1ULL << 39);
        uint64_t mx = 0;
        for (int i = 0; i < K; ++i) {
            uint64_t tv = lo + (rng.next_u64() % span);
            pz.targets.push_back(tv);
            if (tv > mx) mx = tv;
        }
        pz.value_limit = mx + (mx / 4);  // tight 1.25x value_limit!
        pz.registers = 48;

        PuzzleCtx ctx;
        ctx.init(pz);
        RepairScratch sc;
        ColdInitSummary s1 = run_stage1_cold_init(ctx, 2.5, sc, rng);
        CHECK(!s1.basins.empty());
        const auto& b0 = s1.basins[0];
        auto vr = santa2026::verify_program_json(pz.to_verifier_puzzle(), b0.json, true);
        CHECK(vr.valid);
        CHECK(vr.peak_live_regs <= 48);
        std::cout << "[PASS] test_stage1_cold_init " << pz.id
                  << " ops=" << b0.ops << " pk=" << vr.peak_live_regs
                  << " s1=(" << s1.seed1_best_ops << "/" << s1.seed2_best_ops << "/" << s1.seed3_best_ops << ")"
                  << " basins=" << s1.basins.size() << "\n";
    }
}

void test_stage2_trunk_sa_cold_and_warm() {
    PuzzleData pz;
    pz.id = "synth_30b_sa";
    pz.starting_values = {37, 89, 173, 281, 419};
    Rng rng(99991ULL);
    uint64_t mx = 0;
    for (int i = 0; i < 8; ++i) {
        uint64_t tv = (1ULL << 28) + (rng.next_u64() % (1ULL << 29));
        pz.targets.push_back(tv);
        if (tv > mx) mx = tv;
    }
    pz.value_limit = mx * 3ULL;
    pz.registers = 48;

    PuzzleCtx ctx;
    ctx.init(pz);

    // Cold TrunkSA-v2
    TrunkSaConfig ccfg;
    ccfg.warm_start = false;
    ccfg.time_limit_sec = 3.0;
    ccfg.seed = 202701ULL;
    TrunkSaResult cr = run_trunk_sa_v2(ctx, ccfg);
    CHECK(cr.valid);
    CHECK(cr.total_steps > 0);
    auto vr1 = santa2026::verify_program_json(pz.to_verifier_puzzle(), cr.best_json, true);
    CHECK(vr1.valid && vr1.peak_live_regs <= 48);

    // Warm TrunkSA-v2 starting from cold solution
    TrunkSaConfig wcfg;
    wcfg.warm_start = true;
    wcfg.init_program_json = cr.best_json;
    wcfg.time_limit_sec = 2.0;
    wcfg.seed = 202702ULL;
    TrunkSaResult wr = run_trunk_sa_v2(ctx, wcfg);
    CHECK(wr.valid);
    CHECK(wr.best_ops <= cr.best_ops);
    CHECK(wr.total_steps > 0);
    auto vr2 = santa2026::verify_program_json(pz.to_verifier_puzzle(), wr.best_json, true);
    CHECK(vr2.valid && vr2.peak_live_regs <= 48);

    std::cout << "[PASS] test_stage2_trunk_sa_cold_and_warm cold=" << cr.init_ops << "->" << cr.best_ops
              << " (steps=" << cr.total_steps << "), warm=" << wr.init_ops << "->" << wr.best_ops
              << " (steps=" << wr.total_steps << ")\n";
}

int main() {
    test_overlay_d1_exact_equivalence();
    test_deep_recipe_closers_30b_40b();
    test_stage1_cold_init_30b_and_40b_nstart2();
    test_stage2_trunk_sa_cold_and_warm();
    std::cout << "ALL 4/4 TrunkSA-v2 UNIT TESTS PASSED!\n";
    return 0;
}
