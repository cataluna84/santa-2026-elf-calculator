#include <cassert>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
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

void test_arith_and_bloom_hash() {
    using namespace gpu_synth_v2;
    const uint64_t L = 1000000000000000000ULL;
    uint64_t out = 0;

    for (uint64_t d : {1ULL, 2ULL, 3ULL, 6ULL, 7ULL, 16ULL, 19ULL, 1000003ULL, 999999937ULL}) {
        FastDiv64 fd = make_fast_div64(d, L);
        uint64_t q = 0;
        assert(fd.try_div(d * 1234567ULL, q) && q == 1234567ULL);
        if (d > 1ULL) assert(!fd.try_div(d * 1234567ULL + 1ULL, q));
    }

    assert(mul_le_limit(1000000000ULL, 1000000000ULL, L, out) && out == L);
    assert(!mul_le_limit(1000000001ULL, 1000000000ULL, L, out));
    assert(!mul_le_limit(1ULL << 40, 1ULL << 40, L, out));
    assert(add_le_limit(L - 5ULL, 5ULL, L, out) && out == L);
    assert(!add_le_limit(L - 5ULL, 6ULL, L, out));
    assert(!apply_op_exact(5ULL, 5ULL, OP_SUB, L, out));
    assert(!apply_op_exact(7ULL, 3ULL, OP_DIV, L, out));
    assert(apply_op_exact(21ULL, 3ULL, OP_DIV, L, out) && out == 7ULL);

    // Verify Lemire fast-range Bloom hash for power-of-2 AND non-power-of-2 (e.g. 6144 MiB) sizes!
    for (uint64_t mb : {256ULL, 2048ULL, 4096ULL, 6144ULL}) {
        uint64_t num_blocks = (mb << 20) / 16ULL;
        for (uint64_t v = 1ULL; v < 200ULL; ++v) {
            uint64_t bidx = 0, mlo = 0, mhi = 0;
            bloom_hash128_range(v * 0x123456789ULL, num_blocks, bidx, mlo, mhi);
            assert(bidx < num_blocks);
            assert(mlo != 0ULL && mhi != 0ULL);
        }
    }

    assert(isqrt64(0ULL) == 0ULL);
    assert(isqrt64(1ULL) == 1ULL);
    assert(isqrt64(999999999ULL * 999999999ULL) == 999999999ULL);
    assert(isqrt64(999999999ULL * 999999999ULL - 1ULL) == 999999998ULL);

    std::printf("[PASS] test_arith_and_bloom_hash\n");
}

void test_half_width_bank_and_evolution() {
    using namespace gpu_synth_v2;
    std::mt19937_64 rng(777ULL);
    std::vector<uint64_t> starts = {1ULL, 7ULL};
    const uint64_t L = (1ULL << 60);

    for (BankFamily fam : {BANK_HALF_WIDTH, BANK_MULTI_SCALE, BANK_SQRT_ANCHOR}) {
        BankScaleProfile prof;
        prof.family = fam;
        prof.target_size = 28;
        prof.target_bits = 60;
        prof.max_log2_val = 33.0;
        prof.median_sqrt_log2 = 29.5;
        prof.gap_sqrt_log2 = 27.0;

        Bank b = generate_bank(starts, L, prof, rng);
        assert(verify_bank_valid(b, L));
        assert(b.size() >= 18 && b.size() <= 34);

        if (fam == BANK_HALF_WIDTH) {
            int in_half_band = 0;
            for (uint64_t v : b.vals) {
                int bw = bit_width64(v);
                if (bw >= 20 && bw <= 35) ++in_half_band;
            }
            assert(in_half_band >= 6);
        }

        // Test 25 rounds of utility-guided evolutionary mutation + crossover
        std::vector<int> util(static_cast<size_t>(b.size()), 0);
        for (int i = 0; i < b.size(); ++i) util[static_cast<size_t>(i)] = (i % 4 == 0) ? 10 : 0;
        std::vector<std::vector<std::tuple<uint64_t, uint64_t, uint8_t, uint64_t>>> prom;
        if (b.size() >= 6) {
            uint64_t va = b.vals[2], vb = b.vals[3], out = 0;
            if (add_le_limit(va, vb, L, out) && !bank_contains(b, out)) {
                prom.push_back({{va, vb, OP_ADD, out}});
            }
        }
        Bank cur = b;
        for (int it = 0; it < 25; ++it) {
            Bank child = mutate_bank_v2(cur, util, prom, L, 18, 34, 60, 33.0, rng);
            assert(verify_bank_valid(child, L));
            assert(child.size() >= 10 && child.size() <= 38);
            Bank xover = crossover_banks(cur, child, L, 18, 34, 60, 33.0, rng);
            assert(verify_bank_valid(xover, L));
            cur = child;
            util.assign(static_cast<size_t>(cur.size()), 1);
        }
    }
    std::printf("[PASS] test_half_width_bank_and_evolution\n");
}

void test_shared_node_beam_assembly() {
    using namespace gpu_synth_v2;
    std::mt19937_64 rng(99ULL);

    // Two targets T0 and T1 that can EITHER use unshared 2-op paths (total 4 ops)
    // OR share intermediate X = 1000 (total 3 ops: X, X+1, X+2)!
    std::unordered_set<uint64_t> init_prod = {1ULL, 2ULL, 10ULL, 100ULL};
    std::vector<std::vector<CandidateRecipe>> recs(2);

    // T0 = 1001: recipe 0 uses unshared 500 -> 1001 (2 ops), recipe 1 uses shared 1000 -> 1001 (2 ops)
    {
        CandidateRecipe r_unshared;
        r_unshared.steps = {{100ULL, 5ULL, 500ULL, OP_MUL, {}}, {500ULL, 501ULL, 1001ULL, OP_ADD, {}}};
        r_unshared.inter_sig = compute_recipe_sig(r_unshared.steps);
        CandidateRecipe r_shared;
        r_shared.steps = {{100ULL, 10ULL, 1000ULL, OP_MUL, {}}, {1000ULL, 1ULL, 1001ULL, OP_ADD, {}}};
        r_shared.inter_sig = compute_recipe_sig(r_shared.steps);
        recs[0].push_back(r_unshared);
        recs[0].push_back(r_shared);
    }
    // T1 = 1002: recipe 0 uses unshared 501 -> 1002 (2 ops), recipe 1 uses shared 1000 -> 1002 (2 ops)
    {
        CandidateRecipe r_unshared;
        r_unshared.steps = {{100ULL, 5ULL, 500ULL, OP_MUL, {}}, {500ULL, 502ULL, 1002ULL, OP_ADD, {}}};
        r_unshared.inter_sig = compute_recipe_sig(r_unshared.steps);
        CandidateRecipe r_shared;
        r_shared.steps = {{100ULL, 10ULL, 1000ULL, OP_MUL, {}}, {1000ULL, 2ULL, 1002ULL, OP_ADD, {}}};
        r_shared.inter_sig = compute_recipe_sig(r_shared.steps);
        recs[1].push_back(r_unshared);
        recs[1].push_back(r_shared);
    }
    // Make unshared paths truly disjoint
    recs[0][0].steps = {{100ULL, 9ULL, 900ULL, OP_MUL, {}}, {900ULL, 101ULL, 1001ULL, OP_ADD, {}}};
    recs[1][0].steps = {{100ULL, 8ULL, 800ULL, OP_MUL, {}}, {800ULL, 202ULL, 1002ULL, OP_ADD, {}}};

    std::unordered_map<uint64_t, int> future_pop;
    future_pop[1000ULL] = 2;
    future_pop[900ULL] = 1;
    future_pop[800ULL] = 1;

    auto picks = beam_pick_shared_batch(recs, init_prod, future_pop, 2, false, rng);
    assert(picks.size() == 2);
    // Both targets MUST pick recipe index 1 (the shared-1000 path, total marginal ops = 3 instead of 4!)
    assert(picks[0].second == 1 && picks[1].second == 1);

    std::printf("[PASS] test_shared_node_beam_assembly\n");
}

void test_gpu_bilinear_residue_and_ceiling_guard() {
    using namespace gpu_synth_v2;
    OracleConfig cfg;
    cfg.bloom_mb = 256;
    cfg.max_d2 = 150000;
    cfg.enable_bilin_peel = true;
    GpuOracle oracle(cfg);

    // Bank with small atoms + quarter-width + half-width hubs for 60-bit bilinear residue!
    // x0 = 1000003 * 997 = 997002991 (~30 bits)
    std::vector<uint64_t> B = {
        1ULL, 2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 17ULL, 29ULL, 53ULL, 97ULL,
        997ULL, 10007ULL, 1000003ULL, 997002991ULL
    };
    const uint64_t x_b = 997002991ULL;  // in B (cost 0)
    const uint64_t q_d2 = (1000003ULL * 997ULL) + 53ULL;  // D1(mul) + B -> D2 (actually x_b + 53 is D1!)
    const uint64_t q_d2_real = (1000003ULL * 10007ULL) + 29ULL;  // D1 + B -> D2 (cost 2, ~33 bits)
    const uint64_t r_d2_real = (10007ULL * 997ULL) - 17ULL;      // D1 - B -> D2 (cost 2, ~23 bits)
    const uint64_t r_d3_real = ((10007ULL * 997ULL) - 17ULL) * 7ULL + 3ULL;  // wait, that's D4; let's make exact D3:
    const uint64_t r_d3 = ((10007ULL * 997ULL) + 29ULL) + 53ULL; // D1 -> D2 -> D3 (cost 3)
    const uint64_t x_d1 = 1000003ULL * 997ULL + 0ULL; // wait that's x_b; use 1000003 * 10007 (D1, cost 1)
    const uint64_t x_d1_real = 1000003ULL * 53ULL; // D1 (cost 1)

    // Targets:
    // t0: T = x_b * q_d2_real + r_d2_real (floor q*x + r, cost = 0+2+2+2 = 6!)
    uint64_t t0 = x_b * q_d2_real + r_d2_real;
    // t1: T = x_b * q_d2_real - r_d2_real (ceiling (q+1)*x - r_hi, cost = 0+2+2+2 = 6!)
    uint64_t t1 = x_b * q_d2_real - r_d2_real;
    // t2: T = x_d1_real * q_d2_real (exact divisor r == 0, cost = 1+2+1 = 4!)
    uint64_t t2 = x_d1_real * q_d2_real;
    // t3: T = x_b * q_d2_real + r_d3 (q in D2, r in D3 Bloom -> exact GPU D3 witness, cost <= 7!)
    uint64_t t3 = x_b * q_d2_real + r_d3;
    // t4: T = x_b * q_d2_real + 11 * r_d3 (scaled residue peel: r = S * r', S=11 in B, r' in D3, cost <= 8!)
    uint64_t t4 = x_b * q_d2_real + 11ULL * r_d3;
    // t5: Tight ceiling test! L = t0 + 1000, so (q_d2_real + 1) * x_b > L!
    // Must STILL find floor hit t0 without EVER overflowing L!
    uint64_t max_t = std::max({t0, t1, t2, t3, t4});
    const uint64_t L_tight = max_t + 5ULL;  // ultra-tight ceiling (ratio > 0.999999999)!
    (void)q_d2;
    (void)r_d3_real;
    (void)x_d1;

    std::vector<uint64_t> targets = {t0, t1, t2, t3, t4, L_tight};
    auto eval = oracle.evaluate_bank(B, targets, L_tight);

    assert(eval.stats.n_d1 > 50);
    assert(eval.stats.n_d2 > 500);
    assert(eval.stats.bilin_res_hits > 0);
    std::unordered_set<uint64_t> bset(B.begin(), B.end());

    for (size_t t = 0; t < targets.size(); ++t) {
        if (t <= 4) assert(!eval.hits_by_target[t].empty());
        int best_ops = 99;
        for (const auto& rh : eval.hits_by_target[t]) {
            CandidateRecipe rec;
            bool ok = resolved_hit_to_recipe(rh, targets[t], bset, L_tight, rec);
            assert(ok);  // Guarantees 0 ceiling violations and 0 Bloom FP leakage!
            for (const auto& st : rec.steps) {
                assert(st.res >= 1ULL && st.res <= L_tight);
            }
            if (static_cast<int>(rec.steps.size()) < best_ops) {
                best_ops = static_cast<int>(rec.steps.size());
            }
        }
        if (t == 0) assert(best_ops <= 6);
        if (t == 1) assert(best_ops <= 6);
        if (t == 2) assert(best_ops <= 4);
        if (t == 3) assert(best_ops <= 7);
        if (t == 4) assert(best_ops <= 8);
    }

    std::printf("[PASS] test_gpu_bilinear_residue_and_ceiling_guard (D1=%u, D2=%u, divD2=%u, bilin_hits=%u, fp=%u, %.1fms)\n",
                eval.stats.n_d1, eval.stats.n_d2, eval.stats.n_div_d2,
                eval.stats.bilin_res_hits, eval.stats.fp_rejected, eval.stats.ms_total);
}

void test_gpu_real_puzzles_peak44() {
    using namespace gpu_synth_v2;
    auto puzzles = io::load_puzzles_csv("../../data/puzzles.csv");
    std::vector<std::string> test_ids = {"scored_0703", "scored_0661", "scored_0815", "scored_0255"};

    SynthConfig cfg;
    cfg.seconds_per_puzzle = 4.0;
    cfg.bloom_mb = 2048;
    cfg.seed = 12345ULL;
    cfg.top_k = 3;
    SynthEngine engine(cfg);

    for (const auto& pid : test_ids) {
        auto it = puzzles.find(pid);
        assert(it != puzzles.end());
        const auto& puz = it->second;
        auto res = engine.solve_puzzle(puz);
        assert(res.valid);
        assert(res.peak_live_regs <= 44);
        assert(res.banks_evaluated >= 4);
        assert(!res.elite_programs.empty() && res.elite_programs.size() <= 3);
        assert(res.elite_programs.size() == res.elite_lengths.size());
        assert(res.elite_programs.size() == res.elite_peaks.size());
        assert(res.elite_programs[0].size() == res.program.size());
        for (size_t k = 0; k < res.program.size(); ++k) {
            assert(res.elite_programs[0][k].op == res.program[k].op &&
                   res.elite_programs[0][k].i == res.program[k].i &&
                   res.elite_programs[0][k].j == res.program[k].j &&
                   res.elite_programs[0][k].d == res.program[k].d);
        }
        for (size_t e = 0; e < res.elite_programs.size(); ++e) {
            auto evr = santa2026::verify_program(puz, res.elite_programs[e], true);
            assert(evr.valid);
            assert(evr.peak_live_regs <= puz.registers);
            assert(evr.length == res.elite_lengths[e]);
            assert(evr.peak_live_regs == res.elite_peaks[e]);
            for (size_t f = 0; f < e; ++f) {
                bool same = (res.elite_programs[e].size() == res.elite_programs[f].size());
                if (same) {
                    for (size_t k = 0; k < res.elite_programs[e].size(); ++k) {
                        if (res.elite_programs[e][k].op != res.elite_programs[f][k].op ||
                            res.elite_programs[e][k].i != res.elite_programs[f][k].i ||
                            res.elite_programs[e][k].j != res.elite_programs[f][k].j ||
                            res.elite_programs[e][k].d != res.elite_programs[f][k].d) {
                            same = false;
                            break;
                        }
                    }
                }
                assert(!same);
            }
        }

        auto vr = santa2026::verify_program(puz, res.program, true);
        assert(vr.valid);
        assert(vr.peak_live_regs <= 44);
        assert(vr.targets_covered == vr.targets_total);

        std::printf("[PASS] real %-12s len=%3d (%.2f/t) bits=%2d pk=%2d evals=%3d (%.1f/s %.1fms) bilin=%d t2t=%d(b=%d) fb=%d fp=%llu\n",
                    pid.c_str(), res.length,
                    static_cast<double>(res.length) / std::max(1, res.n_targets),
                    res.target_bits, res.peak_live_regs, res.banks_evaluated,
                    res.banks_per_sec, res.avg_gpu_ms,
                    res.best_src_counts[SRC_BILIN_RES],
                    res.best_src_counts[SRC_T2T_ANCHOR], res.best_t2t_bilin_targets,
                    res.best_fallback_targets,
                    static_cast<unsigned long long>(res.total_fp_rejected));
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
    }
    test_arith_and_bloom_hash();
    test_half_width_bank_and_evolution();
    test_shared_node_beam_assembly();
    if (!cpu_only) {
        test_gpu_bilinear_residue_and_ceiling_guard();
        test_gpu_real_puzzles_peak44();
    } else {
        std::printf("[INFO] Skipping GPU tests (--cpu-only mode)\n");
    }
    std::printf("ALL GPU_SYNTH_V2 UNIT TESTS PASSED!\n");
    return 0;
}
