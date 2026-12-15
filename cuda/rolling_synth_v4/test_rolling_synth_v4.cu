#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <unordered_set>
#include <vector>

#include "arith.hpp"
#include "io_utils.hpp"
#include "pool_manager.hpp"
#include "rolling_engine.hpp"
#include "rolling_oracle.cuh"
#include "verifier.hpp"

using namespace rolling_synth_v4;

static void verify_resolved_hit_cpu(
    const std::vector<uint64_t>& pool,
    const ResolvedHit& rh,
    uint64_t target,
    uint64_t lim) {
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
}

static void test_arith_and_6gib_bloom_hash() {
    std::printf("[TEST 1] arith + FastDiv64 + 6 GiB bloom_hash128_range ... ");
    uint64_t L = 1000000000000000000ULL;
    for (uint64_t d : {1ULL, 2ULL, 3ULL, 7ULL, 12ULL, 997ULL, 65536ULL, 123456789ULL}) {
        FastDiv64 fd = make_fast_div64(d, L);
        uint64_t q = 0;
        assert(fd.try_div(d * 17ULL, q) && q == 17ULL);
        assert(fd.try_div(d * 1000003ULL, q) && q == 1000003ULL);
        if (d > 1ULL) assert(!fd.try_div(d * 17ULL + 1ULL, q));
    }
    uint64_t out = 0;
    assert(mul_le_limit(1000000000ULL, 1000000000ULL, L, out) && out == L);
    assert(!mul_le_limit(1000000001ULL, 1000000000ULL, L, out));
    assert(add_le_limit(L - 5ULL, 5ULL, L, out) && out == L);
    assert(!add_le_limit(L - 5ULL, 6ULL, L, out));
    assert(isqrt64(L) == 1000000000ULL);
    assert(isqrt64(L - 1ULL) == 999999999ULL);

    uint64_t bidx = 0, mlo = 0, mhi = 0;
    uint64_t num_blocks_6g = (6144ULL << 20) / 16ULL;  // 402,653,184 blocks (6 GiB)
    for (uint64_t v = 1ULL; v <= 1000ULL; ++v) {
        bloom_hash128_range(v * 999999937ULL, num_blocks_6g, bidx, mlo, mhi);
        assert(bidx < num_blocks_6g);
        assert(mlo != 0ULL && mhi != 0ULL);
    }
    std::printf("PASS\n");
}

static void test_pool_manager_and_warm_checkpoint() {
    std::printf("[TEST 2] PoolManager tight-ceiling fallback + WarmCheckpoint extraction ... ");
    santa2026::Puzzle p;
    p.id = "unit_tight_60b_warm";
    p.starting_values = {731, 1029};
    p.value_limit = 1000000000000000000LL;
    p.registers = 48;
    p.targets = {
        999999999999999989LL,
        999999999999999937LL,
        850000000000000001LL,
        500000000000000003LL,
        250000000000000009LL,
        12345678901234567LL,
        9876543210987654LL,
        1111111111111111LL,
    };

    RolloutConfig rcfg;
    rcfg.p_cap = 14;
    rcfg.max_peak_regs = 20;
    rcfg.boot_ops = 8;
    rcfg.seed = 12345;
    PoolManager pm(p, rcfg);

    std::vector<uint64_t> uns;
    for (int64_t tv : p.targets) uns.push_back(static_cast<uint64_t>(tv));
    pm.emit_bootstrap(uns);
    assert(pm.pool_size() <= pm.p_cap());

    int step = 1;
    for (uint64_t tv : uns) {
        assert(pm.emit_guaranteed_fallback(tv, uns, step++));
        assert(pm.pool_size() <= pm.p_cap());
    }
    auto init_prog = PoolManager::prune_dead_instructions(p, pm.program());
    auto vr0 = santa2026::verify_program(p, init_prog);
    assert(vr0.valid && vr0.peak_live_regs <= 47);

    // Extract warm-prefix checkpoints and complete from checkpoint 0
    auto ckpts = PoolManager::extract_warm_checkpoints(p, init_prog, 43);
    assert(!ckpts.empty());
    const auto& ck = ckpts[0];
    assert(ck.live_regs <= 43);
    assert(ck.targets_remaining >= 4);

    std::vector<uint64_t> rem_uns;
    for (uint64_t tv : uns) {
        if (ck.covered_vals.count(tv) == 0) rem_uns.push_back(tv);
    }
    PoolManager pm_warm(p, rcfg, ck, rem_uns);
    assert(pm_warm.pool_size() <= pm_warm.p_cap());
    for (uint64_t tv : rem_uns) {
        assert(pm_warm.emit_guaranteed_fallback(tv, rem_uns, step++));
    }
    auto warm_prog = PoolManager::prune_dead_instructions(p, pm_warm.program());
    auto vr1 = santa2026::verify_program(p, warm_prog);
    assert(vr1.valid && vr1.targets_covered == static_cast<int>(p.targets.size()));
    std::printf("PASS (init=%d, ckpts=%zu, warm=%d, pk=%d)\n",
                vr0.length, ckpts.size(), vr1.length, vr1.peak_live_regs);
}

static void test_gpu_oracle_6gib_and_streaming_d3_d4() {
    std::printf("[TEST 3] RollingGpuOracle 6 GiB Bloom + 7-op D3+/-D3 + 8-op D4+/-D3 + ceiling guard ... ");
    OracleConfig ocfg;
    ocfg.bloom_mb = 6144;
    ocfg.enable_d3_chain = true;
    ocfg.enable_p5_peel = true;
    ocfg.enable_stream_d3 = true;
    ocfg.enable_stream_d4 = true;
    RollingGpuOracle oracle(ocfg);
    // On 15-16 GiB Tesla T4, 6144 MiB must succeed cleanly (or >= 4096 MiB on smaller GPUs)
    assert(oracle.bloom_mb() >= 4096);

    // Carefully chosen small prime pool so we construct coprime exact 7-op D3+D3 and 8-op D4+D3 witnesses
    std::vector<uint64_t> pool = {
        3, 7, 19, 37, 101, 1009, 65537, 1000003, 10000019, 10000079
    };
    const uint64_t L = 1000000000000000000ULL;  // 10^18

    // Exact 7-op D3_tree + D3_tree with coprime summands:
    //   u1 = (10000079 * 101) * (10000079 * 19) = 191903031524148379 (~1.92e17)
    //   u2 = (10000019 * 7)   * (1000003 * 1009) = 70630346088022291 (~7.06e16)
    const uint64_t d1_a = 10000079ULL * 101ULL;
    const uint64_t d1_b = 10000079ULL * 19ULL;
    const uint64_t d1_c = 10000019ULL * 7ULL;
    const uint64_t d1_d = 1000003ULL * 1009ULL;
    const uint64_t u1 = d1_a * d1_b;
    const uint64_t u2 = d1_c * d1_d;
    const uint64_t T_d3d3 = u1 + u2;

    // Exact 8-op D4 + D3 near tight ceiling (coprime X_d4 and u1; u2 >= T >> 4 guaranteed in d3_buf):
    //   X_d4 = u2 * 7 = 494412422616156037 (~4.94e17, X >= T/4)
    //   T_d4d3 = X_d4 + u1 = 686315454140304416 (~6.86e17)
    const uint64_t X_d4 = u2 * 7ULL;
    const uint64_t T_d4d3 = X_d4 + u1;

    // Evaluate T_d3d3 alone first (verifies 7-op SRC_P4_STREAM_D3)
    auto out_sd3 = oracle.evaluate_pool(pool, {T_d3d3}, {0}, L);
    assert(!out_sd3.hits_by_query[0].empty());
    bool saw_sd3_valid = false;
    for (const auto& rh : out_sd3.hits_by_query[0]) {
        verify_resolved_hit_cpu(pool, rh, T_d3d3, L);
        if (rh.n_ops <= 7) saw_sd3_valid = true;
    }
    assert(saw_sd3_valid);

    // Evaluate T_d4d3 with tight ceiling L_tight = T_d4d3 + 17 (0.99999999999999998 * L_tight!)
    const uint64_t L_tight = T_d4d3 + 17ULL;
    auto out_sd4 = oracle.evaluate_pool(pool, {T_d4d3}, {0}, L_tight, /*deep_rescue=*/false);
    assert(!out_sd4.hits_by_query[0].empty());
    bool saw_sd4_or_better = false;
    for (const auto& rh : out_sd4.hits_by_query[0]) {
        verify_resolved_hit_cpu(pool, rh, T_d4d3, L_tight);
        if (rh.n_ops <= 8) saw_sd4_or_better = true;
    }
    assert(saw_sd4_or_better);
    std::printf("PASS (bloom=%d MiB, d3_buf=%u, sd3_hits=%zu, sd4_hits=%zu, sd4_valid=%u, sd4_fp=%u)\n",
                oracle.bloom_mb(), out_sd4.stats.n_d3_buf,
                out_sd3.hits_by_query[0].size(), out_sd4.hits_by_query[0].size(),
                out_sd4.stats.stream_d4_valid, out_sd4.stats.stream_d4_fp);
}

static void test_end_to_end_real_puzzles() {
    std::printf("[TEST 4] End-to-end RollingSynthEngine v4 on real 50b & 60b >0.99 puzzles ... ");
    std::string ppath = std::ifstream("../../data/puzzles.csv").good() ? "../../data/puzzles.csv" : "data/puzzles.csv";
    auto puzzles = io::load_puzzles_csv(ppath);

    EngineConfig cfg;
    cfg.seconds_per_puzzle = 8.0;
    cfg.bloom_mb = 6144;
    cfg.seed = 42;
    RollingSynthEngine engine(cfg);

    for (const char* pid : {"scored_0837", "scored_0255"}) {
        auto it = puzzles.find(pid);
        assert(it != puzzles.end());
        auto r = engine.solve_puzzle(it->second);
        assert(r.valid && r.cold_valid);
        auto vr = santa2026::verify_program(it->second, r.program);
        assert(vr.valid && vr.peak_live_regs <= 48);
        assert(r.rollouts_completed >= 1);

        // Also exercise warm-prefix resynthesis using cold_program as init_prog
        auto r_warm = engine.solve_puzzle(it->second, &r.program);
        assert(r_warm.valid);
        auto vrw = santa2026::verify_program(it->second, r_warm.program);
        assert(vrw.valid && vrw.peak_live_regs <= 48);
        std::printf("\n    %s: cold=%d (pk=%d fb=%d sd3=%d sd4=%d) warm_run=%d (w_roll=%d) step=%.0fms",
                    pid, r.cold_length, r.cold_peak_live_regs, r.cold_fallback_targets,
                    r.cold_src_counts[SRC_P4_STREAM_D3], r.cold_src_counts[SRC_P4_STREAM_D4],
                    r_warm.length, r_warm.warm_rollouts_completed, r.avg_step_ms);
    }
    std::printf("\n  PASS\n");
}

int main() {
    test_arith_and_6gib_bloom_hash();
    test_pool_manager_and_warm_checkpoint();
    test_gpu_oracle_6gib_and_streaming_d3_d4();
    test_end_to_end_real_puzzles();
    std::printf("ALL ROLLING_SYNTH_V4 UNIT TESTS PASSED!\n");
    return 0;
}
