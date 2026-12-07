#include "bank_opt.hpp"
#include "io.hpp"

#include <cassert>
#include <cstdio>
#include <iostream>
#include <random>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

// Helper: verify an ExprPlan against a bank on a single target T
bool verify_expr_plan(
    const bigbank::Bank& bank,
    uint64_t T,
    const bigbank::ExprPlan& plan,
    int num_regs = 48) {
    if (!plan.valid) return false;
    santa2026::Puzzle pz;
    pz.id = "unit_test";
    pz.registers = num_regs;
    pz.value_limit = static_cast<int64_t>(bank.limit);
    for (int i = 0; i < bank.n_starts; ++i) {
        pz.starting_values.push_back(static_cast<int64_t>(bank.vals[i]));
    }
    pz.targets.push_back(static_cast<int64_t>(T));

    std::vector<santa2026::Instruction> prog;
    for (int r = bank.n_starts; r < bank.K; ++r) prog.push_back(bank.ops[r]);
    prog.insert(prog.end(), plan.ops.begin(), plan.ops.end());

    auto vr = santa2026::verify_program(pz, prog, true);
    if (!vr.valid) {
        std::fprintf(stderr, "  verifier error for T=%llu: %s\n",
                     static_cast<unsigned long long>(T), vr.error.c_str());
    }
    return vr.valid;
}

// Test 1: 0..8-op exact reconstruction on synthetic targets from a K=46 bank (ONLY 2 scratch regs!)
void test_k46_2scratch_0_to_8_ops() {
    santa2026::Puzzle pz;
    pz.id = "synth_k46";
    pz.starting_values = {487, 947, 1513, 1965, 1998};
    pz.value_limit = 999268790660485826LL;  // 60-bit limit
    pz.targets = {100000000000000000LL};
    pz.registers = 48;

    auto pp = bigbank::analyze_puzzle(pz);
    std::mt19937_64 rng(12345);
    bigbank::Bank bank = bigbank::generate_bank(pz, pp, 46, bigbank::BankProfile::QuarterHalf, rng);
    check(bank.K == 46, "K=46 bank generated");
    check(bank.validate(), "K=46 bank valid DAG");

    bigbank::BigBankIndex idx;
    idx.build(bank);
    check(idx.s1.size() >= 1500, "K=46 |S1| >= 1500");
    check(idx.u2_count >= 150000, "K=46 |U2| >= 150k");

    // Pick explicit targets at cost 0, 1, 2, 3, 4, 5, 6, 7, 8 using ONLY r0=46, r1=47!
    // 0 ops: bank[10]
    uint64_t t0 = bank.vals[10];
    auto p0 = idx.match_target(t0, 46, 47, -1, 2, 9, false);
    check(p0.valid && p0.cost == 0 && verify_expr_plan(bank, t0, p0), "0-op exact match at K=46");

    // 1 op: s1[50]
    uint64_t t1 = idx.s1[50].val;
    auto p1 = idx.match_target(t1, 46, 47, -1, 2, 9, false);
    check(p1.valid && p1.cost <= 1 && verify_expr_plan(bank, t1, p1), "1-op exact match at K=46");

    // 2 ops: pick a D2 entry
    uint64_t t2 = 0;
    for (int bw = 28; bw >= 10 && t2 == 0; --bw) {
        for (const auto& e : idx.buckets[bw]) {
            if (bigbank::recipe_cost(e.recipe) == 2) {
                t2 = e.val;
                break;
            }
        }
    }
    auto p2 = idx.match_target(t2, 46, 47, -1, 2, 9, false);
    check(t2 > 0 && p2.valid && p2.cost <= 2 && verify_expr_plan(bank, t2, p2),
          "2-op exact match at K=46");

    // 5..8 ops: construct d2_a * d2_b + {0, b, s1, d2_c} and verify <= 5, 6, 7, 8 ops at K=46!
    std::vector<uint64_t> d2_mid;
    for (int bw = 26; bw <= 30; ++bw) {
        for (const auto& e : idx.buckets[bw]) {
            if (bigbank::recipe_cost(e.recipe) == 2) {
                d2_mid.push_back(e.val);
                if (d2_mid.size() >= 10) break;
            }
        }
        if (d2_mid.size() >= 10) break;
    }
    check(d2_mid.size() >= 3, "Found mid-scale D2 values for 5..8 op tests");

    uint64_t da = d2_mid[0], db = d2_mid[1], dc = d2_mid[2];
    // Ensure da * db + dc <= limit
    while (static_cast<__uint128_t>(da) * db + dc > static_cast<__uint128_t>(bank.limit)) {
        da /= 2;
        for (int bw = 20; bw <= 27; ++bw) {
            if (!idx.buckets[bw].empty()) {
                da = idx.buckets[bw][0].val;
                break;
            }
        }
    }
    uint64_t t5 = da * db;
    auto p5 = idx.match_target(t5, 46, 47, -1, 2, 9, false);
    check(p5.valid && p5.cost <= 5 && verify_expr_plan(bank, t5, p5),
          "5-op D2*D2 exact match at K=46 (2 scratch)");

    uint64_t t6 = da * db + bank.vals[15];
    auto p6 = idx.match_target(t6, 46, 47, -1, 2, 9, false);
    check(p6.valid && p6.cost <= 6 && verify_expr_plan(bank, t6, p6),
          "6-op D2*D2+B exact match at K=46 (2 scratch)");

    uint64_t s1_small = idx.s1[0].val;
    for (const auto& se : idx.s1) {
        if (se.val > 100 && se.val < da) {
            s1_small = se.val;
            break;
        }
    }
    uint64_t t7 = da * db - s1_small;
    auto p7 = idx.match_target(t7, 46, 47, -1, 2, 9, false);
    check(p7.valid && p7.cost <= 7 && verify_expr_plan(bank, t7, p7),
          "7-op D2*D2-S1 exact match at K=46 (2 scratch)");

    uint64_t t8 = da * db + dc;
    auto p8 = idx.match_target(t8, 46, 47, -1, 2, 9, false);
    check(p8.valid && p8.cost <= 8 && verify_expr_plan(bank, t8, p8),
          "8-op D2*D2+D2 exact match at K=46 (2 scratch)");

    // 8-op (d2_a + b) * d2_b - s1
    uint64_t t8b = (da + bank.vals[5]) * db - idx.s1[77].val;
    if (t8b <= bank.limit) {
        auto p8b = idx.match_target(t8b, 46, 47, -1, 2, 9, false);
        check(p8b.valid && p8b.cost <= 8 && verify_expr_plan(bank, t8b, p8b),
              "8-op (D2+B)*D2-S1 exact match at K=46 (2 scratch)");
    }
}

// Test 2: Strict >0.9999 ceiling-limit overflow guards ((q+1)*d2_a > value_limit must NEVER emit!)
void test_high_ceiling_overflow_guards() {
    santa2026::Puzzle pz;
    pz.id = "ceiling_guard";
    pz.starting_values = {179, 195};
    pz.value_limit = 999799715151077052LL;  // exact limit of scored_0610
    // Targets right at 0.999999 * value_limit and value_limit itself!
    pz.targets = {
        pz.value_limit,
        pz.value_limit - 1,
        pz.value_limit - 17,
        pz.value_limit - 123456789LL,
        pz.value_limit - 9876543210123LL
    };
    pz.registers = 48;

    bigbank::SolveConfig cfg;
    cfg.seconds_budget = 0.5;
    cfg.seed = 77;
    auto prog = bigbank::solve_puzzle_bigbank(pz, cfg);
    auto vr = santa2026::verify_program(pz, prog, true);
    check(vr.valid, "High-ceiling (>0.999999) targets strictly verified without overflow");
    check(vr.max_value_seen <= pz.value_limit, "No intermediate exceeded value_limit");
}

// Test 3: Ceiling-safe exact division T = (d2_a * d2_b) / b when T * b <= value_limit
void test_exact_division_match() {
    santa2026::Puzzle pz;
    pz.id = "exact_div";
    pz.starting_values = {7, 13, 29, 53};
    pz.value_limit = 1000000000000000LL;  // 1e15
    pz.targets = {100000000000LL};
    pz.registers = 48;

    auto pp = bigbank::analyze_puzzle(pz);
    std::mt19937_64 rng(999);
    bigbank::Bank bank = bigbank::generate_bank(pz, pp, 30, bigbank::BankProfile::WideGeometric, rng);
    bigbank::BigBankIndex idx;
    idx.build(bank);

    // Find a d2_a, d2_b whose product is divisible by bank[2] (= 29) and T*29 <= limit
    uint64_t bdiv = bank.vals[2];
    uint64_t target = 0;
    for (int bw = 18; bw <= 24 && target == 0; ++bw) {
        for (const auto& ea : idx.buckets[bw]) {
            if ((ea.val % bdiv) == 0 && ea.val > bdiv * 10) {
                for (const auto& eb : idx.buckets[bw]) {
                    __uint128_t prod = static_cast<__uint128_t>(ea.val) * eb.val;
                    if (prod <= static_cast<__uint128_t>(bank.limit)) {
                        target = static_cast<uint64_t>(prod / bdiv);
                        break;
                    }
                }
                if (target > 0) break;
            }
        }
    }
    check(target > 0, "Constructed exact-division test target");
    auto plan = idx.match_target(target, 30, 31, 32, 3, 9, false);
    check(plan.valid && plan.cost <= 6 && verify_expr_plan(bank, target, plan),
          "Exact division T = (D2*D2)/B matched in <= 6 ops and verified");
}

// Test 4: Single starting value (nS = 1, like scored_0702) + full verifier check on real hard puzzle
void test_single_start_and_real_puzzles() {
    auto puzzles = bigbank::load_puzzles_csv("../../data/puzzles.csv");
    bool tested_0702 = false;
    bool tested_0255 = false;
    for (const auto& pz : puzzles) {
        if (pz.id == "scored_0702" || pz.id == "scored_0255") {
            bigbank::SolveConfig cfg;
            cfg.seconds_budget = 0.8;
            cfg.seed = 42;
            bigbank::SolveStats st;
            auto prog = bigbank::solve_puzzle_bigbank(pz, cfg, &st);
            auto vr = santa2026::verify_program(pz, prog, true);
            std::printf("  [smoke] %s: ops=%d valid=%d K=%d |U2|=%zu evals=%d pk=%d (%.2fs)\n",
                        pz.id.c_str(), static_cast<int>(prog.size()), vr.valid ? 1 : 0,
                        st.bank_K, st.best_u2_size, st.bank_evals, vr.peak_live_regs,
                        st.elapsed_sec);
            check(vr.valid, (pz.id == "scored_0702") ? "scored_0702 (nS=1) verified"
                                                     : "scored_0255 (60b >0.999) verified");
            check(vr.peak_live_regs <= 48, "peak_live_regs <= 48");
            if (pz.id == "scored_0702") tested_0702 = true;
            if (pz.id == "scored_0255") tested_0255 = true;
        }
    }
    check(tested_0702 && tested_0255, "Loaded and verified scored_0702 and scored_0255");
}

}  // namespace

int main() {
    test_k46_2scratch_0_to_8_ops();
    test_high_ceiling_overflow_guards();
    test_exact_division_match();
    test_single_start_and_real_puzzles();

    std::printf("test_bigbank: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
