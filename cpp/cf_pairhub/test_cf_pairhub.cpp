// Comprehensive ASan + UBSan Unit Test Suite for cpp/cf_pairhub.
// Verifies:
//   1. Exact CF convergent + semi-convergent Dirichlet savings & strict ceiling guard (q*H <= limit)
//   2. Exact 3D LLL simultaneous Diophantine hub generator & ceiling guard
//   3. FastCostOracle exact witness synthesis (0/1/2/3/4/5+ ops and infallible fallback)
//   4. Mode 1 (Cold-Start Recursive CF-PairHub: 1-level, 2-level, rolling pool, <=48 regs)
//   5. Mode 2 (Warm-Start Pair-Rip + Triple-Rip + Quad-Rip monotone non-regression & <=48 regs)
//   6. Edge cases (1 start != 1, odd target count, target in start, tight 0.9999 ceiling)

#include "arith.hpp"
#include "cf_cold_synth.hpp"
#include "cf_convergents.hpp"
#include "cf_warm_opt.hpp"
#include "fast_cost_oracle.hpp"
#include "ssa_sched.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace cf_pairhub;

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[TEST FAIL] " << msg << "\n";
        std::exit(1);
    }
}

PuzzleRecord make_synthetic_puzzle(
    const std::string& id,
    const std::vector<uint64_t>& starts,
    const std::vector<uint64_t>& targets,
    uint64_t limit,
    int regs = 48) {
    PuzzleRecord pz;
    pz.id = id;
    pz.spec.starting_values = starts;
    pz.spec.targets = targets;
    pz.spec.value_limit = limit;
    pz.spec.num_registers = regs;
    pz.verifier_puzzle.id = id;
    pz.verifier_puzzle.value_limit = static_cast<int64_t>(limit);
    pz.verifier_puzzle.registers = regs;
    for (uint64_t s : starts) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(s));
    for (uint64_t t : targets) {
        pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(t));
        pz.max_target_bits = std::max(pz.max_target_bits, bit_len(t));
        pz.sum_target_bits += bit_len(t);
    }
    return pz;
}

void test_cf_convergents_and_ceiling() {
    std::cout << "[Test 1] CF convergents, semi-convergents & strict ceiling guard...\n";
    std::mt19937_64 rng(20261214ULL);

    // 60-bit tight ceiling (0.9999)
    const uint64_t limit60 = (uint64_t{1} << 60) - 1;
    const uint64_t base60 = static_cast<uint64_t>(static_cast<double>(limit60) * 0.9995);

    std::vector<uint64_t> ts60;
    for (int i = 0; i < 16; ++i) {
        uint64_t t = base60 + (rng() % (limit60 - base60));
        ts60.push_back(t);
    }

    int best_bit_saving = 0;
    int total_cands = 0;
    for (std::size_t i = 0; i < ts60.size(); ++i) {
        for (std::size_t j = i + 1; j < ts60.size(); ++j) {
            auto cands = generate_cf_pair_candidates(ts60[i], ts60[j], limit60, 26, 128);
            check(!cands.empty(), "CF candidates should be non-empty");
            total_cands += static_cast<int>(cands.size());
            for (const auto& c : cands) {
                uint64_t pu = 0, pv = 0;
                check(mul_fits(c.q_u, c.H, limit60, pu), "q_u * H must fit value_limit");
                check(mul_fits(c.q_v, c.H, limit60, pv), "q_v * H must fit value_limit");
                uint64_t ru_chk = 0, rv_chk = 0;
                if (c.r_u > 0) {
                    check(eval_op(c.add_u ? Op::Add : Op::Sub, pu, c.r_u, limit60, ru_chk) &&
                              ru_chk == ts60[i],
                          "T_u exact reconstruction failed");
                } else {
                    check(pu == ts60[i], "T_u exact product reconstruction failed");
                }
                if (c.r_v > 0) {
                    check(eval_op(c.add_v ? Op::Add : Op::Sub, pv, c.r_v, limit60, rv_chk) &&
                              rv_chk == ts60[j],
                          "T_v exact reconstruction failed");
                } else {
                    check(pv == ts60[j], "T_v exact product reconstruction failed");
                }
                int orig_bits = bit_len(ts60[i]) + bit_len(ts60[j]);
                int saving = orig_bits - static_cast<int>(c.total_bits);
                if (saving > best_bit_saving) best_bit_saving = saving;
            }
        }
    }
    check(best_bit_saving >= 8, "Expected strong Dirichlet bit savings (>= 8b) across 60b pairs");
    std::cout << "  PASS (total_cands=" << total_cands << ", best_60b_bit_saving=-" << best_bit_saving << "b)\n";
}

void test_lll3_triples() {
    std::cout << "[Test 2] 3D LLL simultaneous Diophantine triples...\n";
    std::mt19937_64 rng(99887766ULL);
    const uint64_t limit = (uint64_t{1} << 50) - 1;

    // Deliberately construct a 3-target triple sharing a hidden 32-bit hub + random triple
    uint64_t H_true = (uint64_t{1} << 31) + 1234567ULL;
    std::array<uint64_t, 3> T_struct = {
        H_true * 317ULL + 91ULL,
        H_true * 521ULL - 47ULL,
        H_true * 223ULL + 15ULL
    };
    auto cands = generate_lll3_triple_candidates(T_struct, limit, 22, 48);
    check(!cands.empty(), "3D LLL must find candidates for structured triple");

    bool found_tight = false;
    for (const auto& c : cands) {
        for (int m = 0; m < 3; ++m) {
            uint64_t p = 0;
            check(mul_fits(c.q[m], c.H, limit, p), "Triple q*H overflowed limit");
            if (c.r[m] > 0) {
                uint64_t chk = 0;
                check(eval_op(c.is_add[m] ? Op::Add : Op::Sub, p, c.r[m], limit, chk) &&
                          chk == T_struct[m],
                      "Triple exact reconstruction failed");
            } else {
                check(p == T_struct[m], "Triple exact product failed");
            }
        }
        if (c.H == H_true && c.q[0] == 317 && c.q[1] == 521 && c.q[2] == 223) {
            found_tight = true;
        }
    }
    check(found_tight, "3D LLL failed to recover planted simultaneous hub H_true");

    // Also test uniform random 50b triple at tight ceiling
    uint64_t base50 = static_cast<uint64_t>(static_cast<double>(limit) * 0.99);
    std::array<uint64_t, 3> T_rand = {
        base50 + (rng() % (limit - base50)),
        base50 + (rng() % (limit - base50)),
        base50 + (rng() % (limit - base50))
    };
    auto rcands = generate_lll3_triple_candidates(T_rand, limit, 24, 32);
    check(!rcands.empty(), "3D LLL should find valid candidates for random 50b triple");
    for (const auto& c : rcands) {
        for (int m = 0; m < 3; ++m) {
            uint64_t p = 0;
            check(mul_fits(c.q[m], c.H, limit, p), "Random triple q*H overflowed limit");
        }
    }
    std::cout << "  PASS (planted recovered, random_cands=" << rcands.size() << ")\n";
}

void test_fast_cost_oracle() {
    std::cout << "[Test 3] FastCostOracle exact synthesis & fallback...\n";
    const uint64_t limit = (uint64_t{1} << 50) - 1;
    std::vector<uint64_t> pool = {1, 2, 3, 5, 7, 11, 13, 19, 37, 101, 1009, 65537, 1048583};
    FastCostOracle oracle;
    oracle.build(pool, limit, true, 120000);
    check(oracle.d1_size() > 50, "D1 should be populated");
    check(oracle.d2_size() > 1000, "D2 should be populated");

    std::vector<uint64_t> queries = {
        1, 101, 101 * 37, 1009 * 65537 + 19,
        12345678901234ULL, (uint64_t{1} << 48) + 987654321ULL
    };
    for (uint64_t X : queries) {
        std::vector<RecipeStep> steps;
        FlatU64Map<uint8_t> kn;
        int cost = oracle.synthesize(X, 6, steps, kn, true);
        check(cost < kInfCost, "Oracle synthesis failed for X=" + std::to_string(X));

        // Verify replay of steps starting from pool
        FlatU64Map<uint8_t> sim;
        for (uint64_t v : pool) sim.emplace_if_absent(v, 1);
        for (const auto& st : steps) {
            check(sim.contains(st.a) && sim.contains(st.b), "Undefined operand in oracle witness");
            uint64_t v = 0;
            check(eval_op(st.op, st.a, st.b, limit, v) && v == st.val, "Invalid op in oracle witness");
            sim.emplace_if_absent(v, 1);
        }
        check(sim.contains(X), "Target X not produced by oracle witness");
    }
    std::cout << "  PASS (d1=" << oracle.d1_size() << ", d2=" << oracle.d2_size() << ")\n";
}

void test_cold_and_warm_end_to_end() {
    std::cout << "[Test 4] Mode 1 (Cold Recursive CF-PairHub) & Mode 2 (Warm Pair-Rip)...\n";
    std::mt19937_64 rng(314159265ULL);
    const uint64_t limit = (uint64_t{1} << 44) - 1;
    std::vector<uint64_t> starts = {731};  // Single start, NOT containing 1!
    std::vector<uint64_t> targets;
    // 13 targets (odd count!) + 1 target equal to start
    targets.push_back(731);
    for (int i = 0; i < 13; ++i) {
        uint64_t t = (uint64_t{1} << 42) + (rng() % (uint64_t{1} << 41));
        targets.push_back(t);
    }
    PuzzleRecord pz = make_synthetic_puzzle("synth_edge_44b", starts, targets, limit, 48);

    ColdSynthStats cstats;
    SchedOutcome cold_res = cf_cold_synthesize(pz, 2.0, 42, cstats);
    check(cold_res.valid, "Cold synthesis failed: " + cold_res.error);
    check(cold_res.peak_live_regs <= 48, "Cold peak_live_regs exceeded 48");
    DualVerifyOutcome dv_cold = strict_verify_program(pz, cold_res.program);
    check(dv_cold.valid, "Cold dual verification failed: " + dv_cold.error);

    WarmOptStats wstats;
    SchedOutcome warm_res = cf_warm_optimize(pz, cold_res.program, 1.5, 99, wstats);
    check(warm_res.valid, "Warm optimization failed: " + warm_res.error);
    check(warm_res.length <= cold_res.length, "Warm optimization regressed length!");
    check(warm_res.peak_live_regs <= 48, "Warm peak_live_regs exceeded 48");
    DualVerifyOutcome dv_warm = strict_verify_program(pz, warm_res.program);
    check(dv_warm.valid, "Warm dual verification failed: " + dv_warm.error);

    std::cout << "  PASS (cold=" << cold_res.length << " pk=" << cold_res.peak_live_regs
              << " L1=" << cstats.l1_pairs << " L2=" << cstats.l2_meta_pairs
              << ", warm=" << warm_res.length << " pk=" << warm_res.peak_live_regs << ")\n";
}

void test_real_puzzles_if_available(const std::string& puzzles_csv) {
    if (puzzles_csv.empty() || !std::filesystem::is_regular_file(puzzles_csv)) {
        std::cout << "[Test 5] Skipping real-puzzle test (no CSV passed).\n";
        return;
    }
    std::cout << "[Test 5] Real scored puzzles (scored_0703 40b & scored_0728 60b ceil=0.997)...\n";
    std::vector<PuzzleRecord> all;
    std::unordered_map<std::string, std::size_t> id2i;
    std::string err;
    check(load_puzzles_csv(puzzles_csv, all, id2i, err), err);

    for (const char* pid_c : {"scored_0703", "scored_0728"}) {
        const std::string pid(pid_c);
        auto it = id2i.find(pid);
        if (it == id2i.end()) continue;
        const auto& pz = all[it->second];
        ColdSynthStats cs;
        SchedOutcome res = cf_cold_synthesize(pz, 4.0, 123, cs);
        check(res.valid, pid + " cold failed: " + res.error);
        check(res.peak_live_regs <= 48, pid + " peak_live > 48");
        double bop = static_cast<double>(pz.sum_target_bits) / static_cast<double>(res.length);
        std::cout << "  " << pid << ": ops=" << res.length << " pk=" << res.peak_live_regs
                  << " b/op=" << bop << " L1=" << cs.l1_pairs
                  << " L2=" << cs.l2_meta_pairs << "(-" << cs.l2_ops_saved << ")\n";
    }
    std::cout << "  PASS\n";
}

}  // namespace

int main(int argc, char** argv) {
    test_cf_convergents_and_ceiling();
    test_lll3_triples();
    test_fast_cost_oracle();
    test_cold_and_warm_end_to_end();
    std::string csv_path = (argc >= 2) ? std::string(argv[1]) : "";
    test_real_puzzles_if_available(csv_path);
    std::cout << "ALL CF-PAIRHUB UNIT TESTS PASSED!\n";
    return 0;
}
