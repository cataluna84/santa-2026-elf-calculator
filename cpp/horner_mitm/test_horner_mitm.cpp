// Clean-Room ASan+UBSan Unit Test Suite for cpp/horner_mitm.
// Verifies:
//   1. FastExactDiv exact divisibility & quotients across powers of 2, odd primes, and 60-bit values.
//   2. ForwardOracle F0..F3 exact witness resolution with 0% Bloom false-positive leakage.
//   3. Multi-Stage Backward Horner reconstruction (2-stage & 3-stage 60-bit, >0.999 ceiling guard,
//      and <=0.5 ceiling exact division dual).
//   4. Mode 1 Warm Target-Rip in-place splicing, 2-target joint shared-hub discovery, and <= 48 reg cap.
//   5. Mode 2 Cold Rolling Horner end-to-end synthesis & verification on synthetic + real puzzles.

#include "arith.hpp"
#include "backward_horner.hpp"
#include "forward_oracle.hpp"
#include "horner_cold.hpp"
#include "horner_warm.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace horner_mitm;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[TEST FAIL] " << msg << "\n";
        std::exit(1);
    }
}

static void test_fast_exact_div() {
    std::mt19937_64 rng(1234567);
    std::vector<uint64_t> divs = {
        2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 255, 256, 1000, 65535, 65536, 65537,
        (uint64_t{1} << 15) + 19, (uint64_t{1} << 20) * 3, (uint64_t{1} << 31) - 1,
        1000000007ULL, (uint64_t{1} << 40) + 12345
    };
    for (uint64_t d : divs) {
        FastExactDiv fd = FastExactDiv::make(d);
        uint64_t max_q = (uint64_t{1} << 60) / d;
        if (max_q == 0) max_q = 1;
        for (int k = 0; k < 200; ++k) {
            uint64_t q = 1 + (rng() % max_q);
            uint64_t x = q * d;
            uint64_t q_out = 0;
            check(fd.divides(x, q_out) && q_out == q, "FastExactDiv missed exact multiple");
            if (d >= 2 && x + 1 > x) {
                uint64_t bad_q = 0;
                check(!fd.divides(x + 1, bad_q), "FastExactDiv false positive on x+1");
            }
            if (d >= 3 && x > 2) {
                uint64_t bad_q = 0;
                check(!fd.divides(x - 1, bad_q), "FastExactDiv false positive on x-1");
            }
        }
    }
    std::cout << "[PASS] test_fast_exact_div\n";
}

static void test_forward_oracle_f0_to_f3() {
    const uint64_t limit = 1000000000000000000ULL;  // 10^18
    std::vector<uint64_t> pool = {
        1, 2, 3, 5, 7, 11, 13, 19, 29, 47, 89, 157, 311, 619, 1237, 2503,
        4999, 9973, 18433, 32771, 49157, 61441, 131071, 262147, 524287,
        1048573, 4194301, 16777213
    };

    OracleBuildOptions opts;
    opts.build_f2 = true;
    opts.build_f3 = true;
    opts.bloom_log2_blocks = 19;  // 8 MiB
    opts.f3_threads = 2;

    ForwardOracle oracle;
    oracle.build(pool, limit, opts);

    check(oracle.pool.size() == pool.size(), "Pool size mismatch");
    check(oracle.f1_list.size() > 500, "F1 too small");
    check(oracle.f2_vals.size() > 10000, "F2 too small");
    check(oracle.has_f3() && oracle.f3_inserts > 500000, "F3 bloom empty");

    auto verify_steps = [&](uint64_t target, const std::vector<RecipeStep>& steps, int max_len) {
        check(static_cast<int>(steps.size()) <= max_len, "Too many steps in forward witness");
        FlatU64Map<uint8_t> have;
        for (uint64_t p : pool) have.emplace_if_absent(p, 1);
        for (const auto& s : steps) {
            check(have.contains(s.a) && have.contains(s.b), "Undefined operand in witness");
            uint64_t chk = 0;
            check(eval_op(s.op, s.a, s.b, limit, chk) && chk == s.val, "Eval mismatch in witness");
            have.emplace_if_absent(s.val, 1);
        }
        check(have.contains(target), "Target not produced by witness");
    };

    // Known F1, F2, F3 (D1 op D1) and F3 (D2 op P) targets
    uint64_t t_f1 = 18433ULL * 32771ULL;
    uint64_t t_f2 = (18433ULL * 32771ULL) + 61441ULL;
    uint64_t t_f3_d2p = ((18433ULL * 32771ULL) + 61441ULL) * 49157ULL;  // D2 * P
    uint64_t t_f3_d1d1 = (18433ULL * 32771ULL) + (49157ULL * 61441ULL); // D1 + D1

    std::vector<RecipeStep> steps;
    check(oracle.resolve_forward(t_f1, 1, steps) == 1, "Failed F1 resolution");
    verify_steps(t_f1, steps, 1);

    steps.clear();
    check(oracle.resolve_forward(t_f2, 2, steps) == 2, "Failed F2 resolution");
    verify_steps(t_f2, steps, 2);

    steps.clear();
    check(oracle.f3_might_contain(t_f3_d2p), "F3 bloom missed D2*P");
    check(oracle.resolve_forward(t_f3_d2p, 3, steps) == 3, "Failed F3 D2*P witness");
    verify_steps(t_f3_d2p, steps, 3);

    steps.clear();
    check(oracle.f3_might_contain(t_f3_d1d1), "F3 bloom missed D1+D1");
    check(oracle.resolve_forward(t_f3_d1d1, 3, steps) == 3, "Failed F3 D1+D1 witness");
    verify_steps(t_f3_d1d1, steps, 3);

    // Zero Bloom FP leakage stress test: 10,000 random 60-bit numbers
    std::mt19937_64 rng(99887766);
    int bloom_fp = 0;
    int verified_random = 0;
    for (int i = 0; i < 10000; ++i) {
        uint64_t rv = (rng() % (limit - 1000000ULL)) + 1000000ULL;
        if (oracle.in_f0(rv) || oracle.in_f1(rv) || oracle.in_f2(rv)) continue;
        if (oracle.f3_might_contain(rv)) {
            ++bloom_fp;
            steps.clear();
            if (oracle.resolve_d3(rv, steps)) {
                // If resolved, MUST be 100% arithmetically valid!
                verify_steps(rv, steps, 3);
                ++verified_random;
            }
        }
    }
    check(bloom_fp < 200, "Bloom FP rate unexpectedly high (>2%)");
    std::cout << "[PASS] test_forward_oracle_f0_to_f3 (bloom_fp=" << bloom_fp
              << "/10000, verified_random=" << verified_random << ")\n";
}

static void test_backward_horner_60b_and_ceiling() {
    // Replicate scored_0255-style 7-op 60-bit variable-radix Horner chain:
    //   (((14b * 15b - 14b + 9b) * 16b + 7b) * 16b + 13b) -> 60b TARGET with >0.99999 ceiling!
    const uint64_t a = 12347ULL;   // 14b
    const uint64_t b = 27943ULL;   // 15b
    const uint64_t c = 11113ULL;   // 14b
    const uint64_t d = 419ULL;     // 9b
    const uint64_t m1 = 58129ULL;  // 16b
    const uint64_t r1 = 109ULL;    // 7b
    const uint64_t m2 = 61907ULL;  // 16b
    const uint64_t r2 = 6733ULL;   // 13b

    uint64_t s1 = a * b;           // op 1 (F1)
    uint64_t s2 = s1 - c;          // op 2 (F2)
    uint64_t s3 = s2 + d;          // op 3 (F3)
    uint64_t s4 = s3 * m1;         // op 4
    uint64_t s5 = s4 + r1;         // op 5
    uint64_t s6 = s5 * m2;         // op 6
    uint64_t T = s6 + r2;          // op 7 (~60 bits!)

    check(bit_len(T) >= 59, "Expected ~60-bit synthetic Horner target");
    const uint64_t tight_limit = T + 17ULL;  // > 0.999999999999 ceiling!

    std::vector<uint64_t> pool = {
        1, 2, 3, 5, 7, 13, 29, 71, r1, d, 1021, 3571, r2, c, a, b, m1, m2,
        131071, 262147, 524287
    };

    OracleBuildOptions oopts;
    oopts.build_f2 = true;
    oopts.build_f3 = true;
    oopts.bloom_log2_blocks = 19;
    ForwardOracle oracle;
    oracle.build(pool, tight_limit, oopts);

    HornerSearchOptions hs;
    hs.max_ops = 7;
    hs.max_b_cost = 5;
    hs.max_depth = 3;
    hs.beam_width = 256;

    auto res = backward_horner_search(oracle, T, hs);
    check(res.found, "Failed to recover 7-op 60b scored_0255-style Horner chain!");
    check(res.best.ops <= 7, "Recovered chain longer than 7 ops!");

    // Strictly verify every step respects tight_limit
    FlatU64Map<uint8_t> have;
    for (uint64_t p : pool) have.emplace_if_absent(p, 1);
    for (const auto& st : res.best.steps) {
        check(have.contains(st.a) && have.contains(st.b), "Chain operand missing");
        uint64_t chk = 0;
        check(eval_op(st.op, st.a, st.b, tight_limit, chk) && chk == st.val,
              "Chain violated tight_limit or eval_op!");
        have.emplace_if_absent(st.val, 1);
    }
    check(have.contains(T), "Chain did not produce T");

    // Exact division dual test on <= 0.34 ceiling
    const uint64_t limit2 = T * 3ULL;
    ForwardOracle oracle_div;
    oracle_div.build(pool, limit2, oopts);
    uint64_t base_v = (a * m1) + c;
    uint64_t even_num = base_v + ((base_v & 1ULL) ? 1ULL : 2ULL);
    uint64_t T_div = even_num / 2ULL;
    HornerSearchOptions hs_div;
    hs_div.max_ops = 5;
    hs_div.max_b_cost = 3;
    hs_div.max_depth = 2;
    hs_div.beam_width = 192;
    hs_div.allow_div_dual = true;
    auto res_div = backward_horner_search(oracle_div, T_div, hs_div);
    check(res_div.found && res_div.best.ops <= 4, "Failed division-dual recovery");

    std::cout << "[PASS] test_backward_horner_60b_and_ceiling (60b_ops=" << res.best.ops
              << ", b=" << res.best.b_cost << ", f=" << res.best.f_cost
              << ", div_ops=" << res_div.best.ops << ")\n";
}

static void test_warm_rip_and_joint_hub() {
    // Build a synthetic puzzle with a 10-element starting pool + 4 targets where 2 targets
    // have bloated binary chains and 2 targets share a Horner intermediate T_mid.
    PuzzleRecord pz;
    pz.id = "synth_warm";
    pz.spec.starting_values = {1, 2, 7, 19, 109, 419, 6733, 12347, 27943, 58129, 61907};
    pz.spec.num_registers = 48;

    uint64_t mid = 12347ULL * 27943ULL + 419ULL;  // 2 ops
    uint64_t t1 = mid * 58129ULL + 109ULL;        // +2 ops from mid = 4 ops
    uint64_t t2 = mid * 61907ULL + 6733ULL;       // +2 ops from mid = 4 ops (joint = 6 ops!)
    uint64_t t3 = (27943ULL * 58129ULL + 7ULL) * 61907ULL + 19ULL;  // 4 ops
    pz.spec.targets = {t1, t2, t3};
    pz.spec.value_limit = std::max({t1, t2, t3}) + 100ULL;

    pz.verifier_puzzle.id = pz.id;
    pz.verifier_puzzle.value_limit = static_cast<int64_t>(pz.spec.value_limit);
    pz.verifier_puzzle.registers = pz.spec.num_registers;
    for (uint64_t v : pz.spec.starting_values) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
    for (uint64_t t : pz.spec.targets) {
        pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(t));
        int bl = bit_len(t);
        if (bl > pz.max_target_bits) pz.max_target_bits = bl;
        pz.sum_target_bits += bl;
    }

    // Build an intentionally suboptimal baseline program using deterministic_horner_fallback
    // (or binary doubling from {1, 2}) -> ~45+ ops!
    ForwardOracle small_o;
    OracleBuildOptions oopts;
    oopts.build_f2 = false;
    oopts.build_f3 = false;
    small_o.build({1, 2}, pz.spec.value_limit, oopts);

    std::vector<RecipeStep> bloated;
    for (uint64_t t : pz.spec.targets) {
        std::vector<RecipeStep> fb;
        check(deterministic_horner_fallback(small_o, t, fb), "Fallback failed in test setup");
        bloated.insert(bloated.end(), fb.begin(), fb.end());
    }
    SchedOutcome init_sc = schedule_and_verify_dag(pz, bloated, false, 1);
    check(init_sc.valid, "Initial bloated baseline invalid");
    check(init_sc.length > 25, "Expected bloated baseline > 25 ops");

    WarmOptions wopts;
    wopts.time_budget_sec = 10.0;
    wopts.seed = 123;
    wopts.f3_log2_blocks = 18;
    wopts.enable_joint_pairs = true;

    WarmStats ws = run_horner_warm(pz, init_sc.program, wopts);
    std::cout << "  [warm_diag] init=" << ws.init_ops << " best=" << ws.best_ops
              << " pk=" << ws.best_peak << " passes=" << ws.passes
              << " 1w=" << ws.single_wins << " 2w=" << ws.pair_wins
              << " hub=" << ws.hub_wins << " t=" << ws.elapsed_sec << "s\n";
    check(ws.valid, "Warm optimizer returned invalid");
    auto dv = strict_verify_program(pz, ws.best_program);
    check(dv.valid && dv.peak_live_regs <= 48, "Warm program failed strict dual verify");
    check(ws.best_ops <= 12, "Warm optimizer should crush bloated baseline down to <= 12 ops");

    std::cout << "[PASS] test_warm_rip_and_joint_hub (init=" << ws.init_ops
              << " -> best=" << ws.best_ops << ", pk=" << ws.best_peak
              << ", 1w=" << ws.single_wins << ", 2w=" << ws.pair_wins << ")\n";
}

static void test_cold_rolling_synth(const std::string& puzzles_csv) {
    // 1. Synthetic tight-ceiling 50b puzzle
    PuzzleRecord pz;
    pz.id = "synth_cold_50b";
    pz.spec.starting_values = {3, 17};
    pz.spec.num_registers = 48;
    pz.spec.targets = {
        987654321012345ULL, 876543210987654ULL, 765432109876543ULL,
        654321098765432ULL, 543210987654321ULL, 432109876543210ULL
    };
    pz.spec.value_limit = 990000000000000ULL;
    pz.verifier_puzzle.id = pz.id;
    pz.verifier_puzzle.value_limit = static_cast<int64_t>(pz.spec.value_limit);
    pz.verifier_puzzle.registers = 48;
    for (uint64_t v : pz.spec.starting_values) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
    for (uint64_t t : pz.spec.targets) {
        pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(t));
        int bl = bit_len(t);
        if (bl > pz.max_target_bits) pz.max_target_bits = bl;
        pz.sum_target_bits += bl;
    }

    ColdOptions copts;
    copts.time_budget_sec = 3.0;
    copts.seed = 77;
    copts.f3_log2_blocks = 18;
    copts.polish_fraction = 0.3;

    ColdStats cs = run_horner_cold(pz, copts);
    check(cs.valid, "Cold rolling synth failed on synthetic 50b");
    auto dv = strict_verify_program(pz, cs.best_program);
    check(dv.valid && dv.peak_live_regs <= 48, "Cold program failed strict dual verify");
    std::cout << "[PASS] test_cold_rolling_synth (synth_50b ops=" << cs.best_ops
              << ", pk=" << cs.best_peak << ", rst=" << cs.restarts << ")\n";

    // 2. If puzzles.csv provided (on Kaggle!), smoke-test real 40b & 60b >0.999 ceiling puzzles!
    if (!puzzles_csv.empty()) {
        std::vector<PuzzleRecord> all_pz;
        std::unordered_map<std::string, std::size_t> id_map;
        std::string err;
        check(load_puzzles_csv(puzzles_csv, all_pz, id_map, err), "Failed to load real puzzles.csv");
        for (const char* pid_c : {"scored_0703", "scored_0255"}) {
            std::string pid(pid_c);
            auto it = id_map.find(pid);
            if (it == id_map.end()) continue;
            ColdOptions rc;
            rc.time_budget_sec = 2.5;
            rc.seed = 88;
            rc.f3_log2_blocks = 18;
            rc.polish_fraction = 0.25;
            ColdStats rcs = run_horner_cold(all_pz[it->second], rc);
            check(rcs.valid, "Cold synth failed on real puzzle");
            auto rdv = strict_verify_program(all_pz[it->second], rcs.best_program);
            check(rdv.valid && rdv.peak_live_regs <= 48, "Real puzzle cold program failed dual verify");
            std::cout << "[PASS] real_cold " << pid << " ops=" << rcs.best_ops
                      << " pk=" << rcs.best_peak
                      << " b/op=" << (static_cast<double>(all_pz[it->second].sum_target_bits) /
                                      static_cast<double>(rcs.best_ops))
                      << "\n";
        }
    }
}

int main(int argc, char** argv) {
    std::cout.setf(std::ios::unitbuf);
    std::string puzzles_csv = (argc >= 2) ? std::string(argv[1]) : std::string();
    test_fast_exact_div();
    test_forward_oracle_f0_to_f3();
    test_backward_horner_60b_and_ceiling();
    test_warm_rip_and_joint_hub();
    test_cold_rolling_synth(puzzles_csv);
    std::cout << "ALL HORNER_MITM TESTS PASSED!\n";
    return 0;
}
