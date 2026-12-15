#include <cassert>
#include <cstdio>
#include <iostream>
#include <vector>

#include "arith.hpp"
#include "io_utils.hpp"
#include "pool_manager.hpp"
#include "rolling_engine.hpp"
#include "rolling_oracle.cuh"
#include "verifier.hpp"

using namespace rolling_synth;

static void test_arith_and_bloom() {
    std::printf("[TEST 1] arith + FastDiv64 + bloom_hash128_range ... ");
    uint64_t L = 1000000000000000000ULL;
    for (uint64_t d : {1ULL, 2ULL, 3ULL, 7ULL, 12ULL, 997ULL, 65536ULL, 123456789ULL}) {
        FastDiv64 fd = make_fast_div64(d, L);
        uint64_t q = 0;
        assert(fd.try_div(d * 17ULL, q) && q == 17ULL);
        assert(fd.try_div(d * 1000003ULL, q) && q == 1000003ULL);
        if (d > 1ULL) {
            assert(!fd.try_div(d * 17ULL + 1ULL, q));
        }
    }
    uint64_t out = 0;
    assert(mul_le_limit(1000000000ULL, 1000000000ULL, L, out) && out == L);
    assert(!mul_le_limit(1000000001ULL, 1000000000ULL, L, out));
    assert(!mul_le_limit(1ULL << 40, 1ULL << 40, L, out));
    assert(add_le_limit(L - 5ULL, 5ULL, L, out) && out == L);
    assert(!add_le_limit(L - 5ULL, 6ULL, L, out));
    assert(apply_op_exact(10ULL, 3ULL, OP_SUB, L, out) && out == 7ULL);
    assert(!apply_op_exact(3ULL, 3ULL, OP_SUB, L, out));
    assert(!apply_op_exact(2ULL, 3ULL, OP_SUB, L, out));
    assert(apply_op_exact(21ULL, 7ULL, OP_DIV, L, out) && out == 3ULL);
    assert(!apply_op_exact(22ULL, 7ULL, OP_DIV, L, out));
    assert(isqrt64(L) == 1000000000ULL);
    assert(isqrt64(L - 1ULL) == 999999999ULL);

    uint64_t bidx = 0, mlo = 0, mhi = 0;
    uint64_t num_blocks = (2048ULL << 20) / 16ULL;
    for (uint64_t v = 1ULL; v <= 1000ULL; ++v) {
        bloom_hash128_range(v * 999999937ULL, num_blocks, bidx, mlo, mhi);
        assert(bidx < num_blocks);
        assert(mlo != 0ULL && mhi != 0ULL);
    }
    std::printf("PASS\n");
}

static void test_pool_manager_invariants_and_fallback() {
    std::printf("[TEST 2] PoolManager register allocation, eviction & tight-ceiling fallback ... ");
    santa2026::Puzzle p;
    p.id = "unit_tight_60b";
    p.starting_values = {731, 1029};
    p.value_limit = 1000000000000000000LL;  // 10^18 (~60b)
    p.registers = 48;
    p.targets = {
        999999999999999989LL,  // 0.999999999999999989 * L!
        999999999999999937LL,
        500000000000000003LL,
        12345678901234567LL,
    };

    RolloutConfig rcfg;
    rcfg.p_cap = 10;
    rcfg.max_peak_regs = 15;
    rcfg.boot_ops = 8;
    rcfg.seed = 12345;
    PoolManager pm(p, rcfg);

    std::vector<uint64_t> uns;
    for (int64_t tv : p.targets) uns.push_back(static_cast<uint64_t>(tv));
    pm.emit_bootstrap(uns);
    assert(pm.pool_size() <= pm.p_cap());

    // Emit all 4 extreme tight-ceiling targets via guaranteed fallback
    int step = 1;
    for (uint64_t tv : uns) {
        bool ok = pm.emit_guaranteed_fallback(tv, uns, step++);
        assert(ok);
        assert(pm.pool_size() <= pm.p_cap());
    }

    auto pruned = PoolManager::prune_dead_instructions(p, pm.program());
    auto vr = santa2026::verify_program(p, pruned);
    assert(vr.valid);
    assert(vr.targets_covered == static_cast<int>(p.targets.size()));
    assert(vr.peak_live_regs <= 47);
    std::printf("PASS (len=%d, pk=%d)\n", vr.length, vr.peak_live_regs);
}

static void test_gpu_oracle_witnesses_and_ceiling_guard() {
    std::printf("[TEST 3] RollingGpuOracle exact D1/D2/D3_tree/D3_chain + ceiling guard ... ");
    OracleConfig ocfg;
    ocfg.bloom_mb = 256;
    ocfg.enable_d3_chain = true;
    ocfg.enable_p5_peel = true;
    RollingGpuOracle oracle(ocfg);

    // Pool with diverse scales
    std::vector<uint64_t> pool = {1, 2, 3, 5, 7, 11, 13, 19, 37, 101, 1009, 65537, 1000003};
    uint64_t L = 1000000000000000000ULL;  // 10^18

    // Craft exact targets of every depth:
    // T0 (D1): 1009 * 65537 = 66126833
    uint64_t T0 = 1009ULL * 65537ULL;
    // T1 (D2): (1009 * 65537) + 1000003 = 67126836
    uint64_t T1 = T0 + 1000003ULL;
    // T2 (D3_tree = D1 * D1): (1009 + 37) * (65537 + 19) = 1046 * 65556 = 68571576
    uint64_t T2 = (1009ULL + 37ULL) * (65537ULL + 19ULL);
    // T3 (D3_chain = D2 * P): ((1009 * 65537) + 19) * 1000003
    uint64_t T3 = (T0 + 19ULL) * 1000003ULL;
    // T4 (Bilinear tight ceiling): q = 999997 (= 1000003 - 6? wait: 1000003 - 3 = 1000000 in D1!),
    // x = 1000000000000? Let's use exact tight ceiling where (q+1)*x > L!
    // L = 10^18, x = 1000003 (in P), q = L / x = 999997000008ULL, (q+1)*x > L!
    // Use x = 1000003, q = 999997000008 - wait let's pick q in D2:
    // d1 = 1000003 * 1009 = 1009003027; x = 1009 * 1009? Even better:
    // Let L_tight = 1000003 * 1000003 + 50 (so (q0+1)*x > L_tight!), T4 = 1000003 * 1000003 + 37
    uint64_t L_tight = 1000003ULL * 1000003ULL + 50ULL;
    uint64_t T4 = 1000003ULL * 1000003ULL + 37ULL;

    std::vector<uint64_t> queries = {T0, T1, T2, T3};
    std::vector<uint8_t> bcosts = {0, 0, 0, 0};
    auto out = oracle.evaluate_pool(pool, queries, bcosts, L);

    // Verify every single returned hit on CPU (0 Bloom FP leakage!)
    auto verify_hit = [&](const ResolvedHit& rh, uint64_t target, uint64_t lim) {
        assert(rh.status == 1U);
        std::unordered_set<uint64_t> avail(pool.begin(), pool.end());
        for (uint8_t s = 0; s < rh.n_ops; ++s) {
            const auto& st = rh.steps[s];
            assert(avail.count(st.a) > 0);
            assert(avail.count(st.b) > 0);
            uint64_t chk = 0;
            assert(apply_op_exact(st.a, st.b, st.op, lim, chk) && chk == st.res);
            avail.insert(st.res);
        }
        assert(avail.count(target) > 0);
    };

    assert(!out.hits_by_query[0].empty() && out.hits_by_query[0][0].n_ops == 1);
    assert(!out.hits_by_query[1].empty() && out.hits_by_query[1][0].n_ops <= 2);
    assert(!out.hits_by_query[2].empty() && out.hits_by_query[2][0].n_ops <= 3);
    assert(!out.hits_by_query[3].empty() && out.hits_by_query[3][0].n_ops <= 3);
    for (size_t qi = 0; qi < queries.size(); ++qi) {
        for (const auto& rh : out.hits_by_query[qi]) {
            verify_hit(rh, queries[qi], L);
        }
    }

    // Now test tight ceiling guard where (q0 + 1) * x > L_tight!
    auto out2 = oracle.evaluate_pool(pool, {T4}, {0}, L_tight);
    assert(!out2.hits_by_query[0].empty());
    for (const auto& rh : out2.hits_by_query[0]) {
        verify_hit(rh, T4, L_tight);
    }
    std::printf("PASS (D1=%u D2=%u valid=%u fp_rej=%u)\n",
                out.stats.n_d1, out.stats.n_d2, out.stats.valid_hits_total, out.stats.fp_rejected);
}

static void test_end_to_end_real_puzzles() {
    std::printf("[TEST 4] End-to-end RollingSynthEngine on real 40b/50b/60b puzzles ... ");
    auto puzzles = io::load_puzzles_csv((std::ifstream("../../data/puzzles.csv").good() ? "../../data/puzzles.csv" : "data/puzzles.csv"));

    EngineConfig cfg;
    cfg.seconds_per_puzzle = 4.0;
    cfg.bloom_mb = 1024;
    cfg.seed = 42;
    RollingSynthEngine engine(cfg);

    for (const char* pid : {"scored_0703", "scored_0837", "scored_0255"}) {
        auto it = puzzles.find(pid);
        assert(it != puzzles.end());
        auto r = engine.solve_puzzle(it->second);
        assert(r.valid);
        auto vr = santa2026::verify_program(it->second, r.program);
        assert(vr.valid);
        assert(vr.peak_live_regs <= 47);
        assert(r.rollouts_completed >= 1);
        std::printf("\n    %s: len=%d (%.2f/t, %.2f b/op) pk=%d fb=%d roll=%d step=%.1fms",
                    pid, r.length, static_cast<double>(r.length) / r.n_targets,
                    r.bits_per_op, r.peak_live_regs, r.best_fallback_targets,
                    r.rollouts_completed, r.avg_step_ms);
    }
    std::printf("\n  PASS\n");
}

int main() {
    test_arith_and_bloom();
    test_pool_manager_invariants_and_fallback();
    test_gpu_oracle_witnesses_and_ceiling_guard();
    test_end_to_end_real_puzzles();
    std::printf("ALL ROLLING_SYNTH UNIT TESTS PASSED!\n");
    return 0;
}
