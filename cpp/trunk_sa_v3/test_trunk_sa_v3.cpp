// ASan/UBSan Unit Test Suite for Wave 28: TrunkSA-v3 (`cpp/trunk_sa_v3/`).

#include "cold_init.hpp"
#include "common.hpp"
#include "repair_engine.hpp"
#include "trunk_sa_v3.hpp"

#include <cassert>
#include <iostream>
#include <unordered_set>
#include <vector>

using namespace tsa3;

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

    for (const auto& e : ref_d1.entries) {
        D1Entry got;
        CHECK(ov.find(e.val, got));
        CHECK(got.val == e.val);
        uint64_t chk = 0;
        CHECK(eval_op(got.op, got.a, got.b, vlim, chk) && chk == e.val);
        CHECK(ov.has_live(got.a) && ov.has_live(got.b));
    }

    ov.reset(&base_d1, base, vlim);
    CHECK(!ov.has_live(15917));
    CHECK(ov.delta.empty());
    {
        GenU64Map gm(64);
        for (uint64_t k = 1; k <= 1000; ++k) CHECK(gm.insert_if_absent(k * 7919ULL, static_cast<int32_t>(k)));
        for (uint64_t k = 1; k <= 1000; ++k) CHECK(gm.find(k * 7919ULL) == static_cast<int32_t>(k));
    }
    std::cout << "[PASS] test_overlay_d1_exact_equivalence (checked " << ref_d1.entries.size() << " entries)" << std::endl;
}

void test_deep_recipe_closers_30b_40b() {
    PuzzleData pz;
    pz.id = "synth_40b_closer";
    pz.starting_values = {19, 31, 97, 251, 509};
    const uint64_t m1 = 509ULL * 509ULL + 97ULL;
    const uint64_t m2 = 251ULL * 509ULL * 19ULL;
    const uint64_t t1 = m1 * m2 + 251ULL;
    const uint64_t t2 = t1 + (97ULL * 509ULL + 19ULL);
    const uint64_t t3 = m1 * m2 - 31ULL;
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

    TargetRecipe r1;
    CHECK(find_deep_recipe(0, t1, ctx, sc.ov, 4, sc, r1));
    CHECK(r1.len <= 2);
    for (int k = 0; k < r1.len; ++k) sc.ov.add_value(r1.steps[k].val);

    TargetRecipe r2;
    CHECK(find_deep_recipe(1, t2, ctx, sc.ov, 4, sc, r2));
    CHECK(r2.len <= 3);
    CHECK(r2.uses_tdiff);
    std::cout << "[PASS] test_deep_recipe_closers_30b_40b (t1_ops=" << r1.len << ", t2_ops=" << r2.len << ")" << std::endl;
}

void test_midpoint_hub_merge_and_upper_bands() {
    // Construct a synthetic 40b puzzle where 3 clustered targets share ONE 39b midpoint product p = a * b!
    PuzzleData pz;
    pz.id = "synth_40b_midpoint_cluster";
    pz.starting_values = {17, 43, 131, 307, 613};
    const uint64_t a = 613ULL * 613ULL;           // 375,769 (~19b)
    const uint64_t b = 307ULL * 613ULL * 17ULL;   // 3,199,247 (~22b, D1 from 307*613 and 17)
    const uint64_t p = a * b;                     // ~40b midpoint product!
    const uint64_t t1 = p - (131ULL * 613ULL);    // p - d1 (1 op from p + d1)
    const uint64_t t2 = p + (43ULL * 307ULL);     // p + d2
    const uint64_t t3 = p + 613ULL;               // p + 613
    const uint64_t t4 = (307ULL * 307ULL) * (131ULL * 43ULL) + 17ULL;  // distant 4th target so keep has a, 307*613
    pz.targets = {t1, t2, t3, t4};
    pz.value_limit = p * 2ULL;
    pz.registers = 48;

    PuzzleCtx ctx;
    ctx.init(pz);
    CHECK(ctx.b23_lo == 25 && ctx.b23_hi == 30);
    CHECK(ctx.in_bhi_band(p));
    CHECK(!ctx.adj_clusters.empty());

    // Build a live pool containing starts, a, 307*613, and verify find_midpoint_products_for_cluster finds p!
    RepairScratch sc;
    std::vector<uint64_t> live = {17, 43, 131, 307, 613, a, 307ULL * 613ULL};
    std::sort(live.begin(), live.end());
    GenU64Map lmap(64);
    for (size_t i = 0; i < live.size(); ++i) lmap.insert_if_absent(live[i], static_cast<int32_t>(i));
    sc.base_d1.build(live, ctx.vlim, &lmap);
    sc.ov.reset(&sc.base_d1, live, ctx.vlim);

    std::vector<MidpointCand> mcands;
    find_midpoint_products_for_cluster({t1, t2, t3}, sc.ov, live, mcands, 5);
    bool found_p = false;
    for (const auto& mc : mcands) {
        if (mc.p == p) { found_p = true; break; }
    }
    CHECK(found_p);

    // Run full Cold TrunkSA-v3 on this puzzle and verify valid <= 48 regs and midpoint_hub_merge fires!
    TrunkSaConfig cfg;
    cfg.warm_start = false;
    cfg.time_limit_sec = 3.5;
    cfg.seed = 202809ULL;
    TrunkSaResult r = run_trunk_sa_v3(ctx, cfg);
    CHECK(r.valid);
    CHECK(r.moves[2].proposals > 0);
    auto vr = santa2026::verify_program_json(pz.to_verifier_puzzle(), r.best_json, true);
    CHECK(vr.valid && vr.peak_live_regs <= 48);
    std::cout << "[PASS] test_midpoint_hub_merge_and_upper_bands (found_p=1, ops=" << r.best_ops
              << ", mid_prop=" << r.moves[2].proposals << ", mid_valid=" << r.moves[2].valid << ")" << std::endl;
}

void test_stage1_cold_init_30b_and_40b_nstart2() {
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
        pz.value_limit = mx + (mx / 4);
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
                  << " basins=" << s1.basins.size() << std::endl;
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

    TrunkSaConfig ccfg;
    ccfg.warm_start = false;
    ccfg.time_limit_sec = 3.0;
    ccfg.seed = 202801ULL;
    TrunkSaResult cr = run_trunk_sa_v3(ctx, ccfg);
    CHECK(cr.valid);
    CHECK(cr.total_steps > 0);
    auto vr1 = santa2026::verify_program_json(pz.to_verifier_puzzle(), cr.best_json, true);
    CHECK(vr1.valid && vr1.peak_live_regs <= 48);

    TrunkSaConfig wcfg;
    wcfg.warm_start = true;
    wcfg.init_program_json = cr.best_json;
    wcfg.time_limit_sec = 2.0;
    wcfg.seed = 202802ULL;
    TrunkSaResult wr = run_trunk_sa_v3(ctx, wcfg);
    CHECK(wr.valid);
    CHECK(wr.best_ops <= cr.best_ops);
    CHECK(wr.total_steps > 0);
    auto vr2 = santa2026::verify_program_json(pz.to_verifier_puzzle(), wr.best_json, true);
    CHECK(vr2.valid && vr2.peak_live_regs <= 48);

    std::cout << "[PASS] test_stage2_trunk_sa_cold_and_warm cold=" << cr.init_ops << "->" << cr.best_ops
              << " (steps=" << cr.total_steps << "), warm=" << wr.init_ops << "->" << wr.best_ops
              << " (steps=" << wr.total_steps << ")" << std::endl;
}

int main() {
    test_overlay_d1_exact_equivalence();
    test_deep_recipe_closers_30b_40b();
    test_midpoint_hub_merge_and_upper_bands();
    test_stage1_cold_init_30b_and_40b_nstart2();
    test_stage2_trunk_sa_cold_and_warm();
    std::cout << "ALL 5/5 TrunkSA-v3 UNIT TESTS PASSED!\n";
    return 0;
}
