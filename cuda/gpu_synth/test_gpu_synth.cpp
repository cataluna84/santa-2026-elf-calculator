#include <cassert>
#include <cstdio>
#include <iostream>
#include <random>
#include <unordered_set>
#include <vector>

#include "arith.hpp"
#include "bank_gen.hpp"
#include "compiler.hpp"
#include "gpu_oracle.cuh"
#include "io_utils.hpp"
#include "synth_engine.hpp"
#include "verifier.hpp"

namespace {

void test_arith() {
    using namespace gpu_synth;
    const uint64_t L = 1000000000000000000ULL;
    uint64_t out = 0;

    for (uint64_t d : {1ULL, 2ULL, 3ULL, 6ULL, 7ULL, 16ULL, 19ULL, 1000003ULL, 999999937ULL}) {
        FastDiv64 fd = make_fast_div64(d, L);
        uint64_t q = 0;
        assert(fd.try_div(d * 1234567ULL, q) && q == 1234567ULL);
        if (d > 1ULL) {
            assert(!fd.try_div(d * 1234567ULL + 1ULL, q));
        }
    }

    assert(mul_le_limit(1000000000ULL, 1000000000ULL, L, out) && out == L);
    assert(!mul_le_limit(1000000001ULL, 1000000000ULL, L, out));
    assert(!mul_le_limit(1ULL << 40, 1ULL << 40, L, out));
    assert(add_le_limit(L - 5ULL, 5ULL, L, out) && out == L);
    assert(!add_le_limit(L - 5ULL, 6ULL, L, out));
    assert(!apply_op_exact(5ULL, 5ULL, OP_SUB, L, out));
    assert(!apply_op_exact(5ULL, 6ULL, OP_SUB, L, out));
    assert(!apply_op_exact(7ULL, 3ULL, OP_DIV, L, out));
    assert(apply_op_exact(21ULL, 3ULL, OP_DIV, L, out) && out == 7ULL);

    assert(isqrt64(0ULL) == 0ULL);
    assert(isqrt64(1ULL) == 1ULL);
    assert(isqrt64(999999999ULL * 999999999ULL) == 999999999ULL);
    assert(isqrt64(999999999ULL * 999999999ULL - 1ULL) == 999999998ULL);

    std::printf("[PASS] test_arith\n");
}

void test_oracle_d1_d2_d3_and_witnesses() {
    using namespace gpu_synth;
    OracleConfig cfg;
    cfg.bloom_mb = 256;
    cfg.max_d2 = 100000;
    GpuOracle oracle(cfg);

    std::vector<uint64_t> B = {1, 2, 3, 5, 7, 11, 17, 29, 53, 97};
    const uint64_t L = 1000000000000ULL;

    // Exact synthetic targets at known depths:
    // t0 = 97 * 53 = 5141 (D1, 1 op)
    // t1 = 5141 * 29 = 149089 (D2, 2 ops)
    // t2 = 149089 + 17 = 149106 (D3_chain, 3 ops)
    // t3 = (97 * 53) * (29 * 17) = 2534513 (D3_tree, 3 ops)
    // t4 = (53 * 29) * ((97 * 17) * 11 + 7) + 3 (M in D1, Q in D3, R in B, <= 6 ops)
    // t5 = ceiling-edge L - 1 (must never overflow L!)
    uint64_t q4 = (97ULL * 17ULL) * 11ULL + 7ULL;
    uint64_t t4 = (53ULL * 29ULL) * q4 + 3ULL;
    uint64_t t5 = L - 1ULL;

    std::vector<uint64_t> targets = {5141ULL, 149089ULL, 149106ULL, 2534513ULL, t4, t5};
    auto eval = oracle.evaluate_bank(B, targets, L);

    assert(eval.stats.n_d1 > 50);
    assert(eval.stats.n_d2 > 500);
    assert(eval.stats.fp_rejected == 0);
    std::unordered_set<uint64_t> bset(B.begin(), B.end());

    for (size_t t = 0; t < targets.size(); ++t) {
        if (t <= 4) {
            assert(!eval.hits_by_target[t].empty());
        }
        int best_ops = 99;
        for (const auto& rh : eval.hits_by_target[t]) {
            CandidateRecipe rec;
            bool ok = resolved_hit_to_recipe(rh, targets[t], bset, L, rec);
            assert(ok);
            if (static_cast<int>(rec.steps.size()) < best_ops) {
                best_ops = static_cast<int>(rec.steps.size());
            }
        }
        if (t == 0) assert(best_ops == 1);
        if (t == 1) assert(best_ops <= 2);
        if (t == 2) assert(best_ops <= 3);
        if (t == 3) assert(best_ops <= 3);
        if (t == 4) assert(best_ops <= 6);
    }

    std::printf("[PASS] test_oracle_d1_d2_d3_and_witnesses (D1=%u, D2=%u, valid_hits=%u, fp=%u, %.1fms)\n",
                eval.stats.n_d1, eval.stats.n_d2, eval.stats.valid_hits_total,
                eval.stats.fp_rejected, eval.stats.ms_total);
}

void test_real_puzzles_40b_50b_60b_ceiling() {
    using namespace gpu_synth;
    auto puzzles = io::load_puzzles_csv("../../data/puzzles.csv");

    // 40b (scored_0703), 50b (scored_0661), 60b mixed maxT/L=0.99996 (scored_0815), 60b ind maxT/L=0.99946 (scored_0255)
    std::vector<std::string> test_ids = {"scored_0703", "scored_0661", "scored_0815", "scored_0255"};

    SynthConfig cfg;
    cfg.seconds_per_puzzle = 3.0;
    cfg.bloom_mb = 2048;
    cfg.seed = 12345ULL;
    SynthEngine engine(cfg);

    for (const auto& pid : test_ids) {
        auto it = puzzles.find(pid);
        assert(it != puzzles.end());
        const auto& puz = it->second;
        auto res = engine.solve_puzzle(puz);
        assert(res.valid);
        assert(res.peak_live_regs <= puz.registers);
        assert(res.banks_evaluated >= 5);

        auto vr = santa2026::verify_program(puz, res.program, true);
        assert(vr.valid);
        assert(vr.peak_live_regs <= puz.registers);
        assert(vr.targets_covered == vr.targets_total);

        std::printf("[PASS] real puzzle %-12s len=%3d (%.2f/t) bits=%2d pk=%2d evals=%3d (%.1f/s, %.1fms) share=%d fb=%d fp=%llu\n",
                    pid.c_str(), res.length,
                    static_cast<double>(res.length) / std::max(1, res.n_targets),
                    res.target_bits, res.peak_live_regs, res.banks_evaluated,
                    res.banks_per_sec, res.avg_gpu_ms, res.best_sharing_saved,
                    res.best_fallback_targets,
                    static_cast<unsigned long long>(res.total_fp_rejected));
    }
}

}  // namespace

int main() {
    test_arith();
    test_oracle_d1_d2_d3_and_witnesses();
    test_real_puzzles_40b_50b_60b_ceiling();
    std::printf("ALL GPU_SYNTH UNIT TESTS PASSED!\n");
    return 0;
}
