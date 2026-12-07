#include "bigbank_v2_opt.hpp"
#include "io.hpp"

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

bool verify_plan_full(const bbv2::Bank& bank, uint64_t T, const bbv2::ExprPlan& plan, int num_regs = 48) {
    if (!plan.valid) return false;
    santa2026::Puzzle pz;
    pz.id = "v2_unit";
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

void test_radix_sort_and_recipes() {
    std::vector<bbv2::TableEntry> v;
    std::mt19937_64 rng(7);
    for (int i = 0; i < 50000; ++i) {
        v.push_back(bbv2::TableEntry{rng() & ((1ULL << 60) - 1), static_cast<uint64_t>(i)});
    }
    std::vector<bbv2::TableEntry> tmp;
    bbv2::radix_sort_entries(v, tmp);
    bool sorted = true;
    for (std::size_t i = 1; i < v.size(); ++i) {
        if (v[i].val < v[i - 1].val) {
            sorted = false;
            break;
        }
    }
    check(sorted, "LSD radix_sort_entries sorts 50k 60-bit TableEntry items");

    uint64_t r0 = bbv2::pack_b(17);
    uint64_t r1 = bbv2::pack_s1(1234);
    uint64_t r2 = bbv2::pack_d2_b(987, 31, 3);
    uint64_t r2s = bbv2::pack_d2_self(555, true);
    uint64_t r3c = bbv2::pack_d3_cat(250000, 41, 1);
    uint64_t r3s = bbv2::pack_s1_op_s1(2000, 3000, 0);
    check(bbv2::rec_cost(r0) == 0 && bbv2::rec_b(r0) == 17, "pack_b roundtrip");
    check(bbv2::rec_cost(r1) == 1 && bbv2::rec_s1(r1) == 1234, "pack_s1 roundtrip");
    check(bbv2::rec_cost(r2) == 2 && bbv2::rec_d2_b(r2) == 31 && bbv2::rec_d2_dir(r2) == 3,
          "pack_d2_b roundtrip");
    check(bbv2::rec_cost(r2s) == 2 && bbv2::rec_d2_self_mul(r2s), "pack_d2_self roundtrip");
    check(bbv2::rec_cost(r3c) == 3 && bbv2::rec_scratch(r3c) == 1 &&
              bbv2::rec_d3_d2idx(r3c) == 250000 && bbv2::rec_d3_b(r3c) == 41,
          "pack_d3_cat roundtrip");
    check(bbv2::rec_cost(r3s) == 3 && bbv2::rec_scratch(r3s) == 2 &&
              bbv2::rec_s1s1_a(r3s) == 2000 && bbv2::rec_s1s1_b(r3s) == 3000,
          "pack_s1_op_s1 roundtrip");
}

void test_sorted_ext_and_2level_qr() {
    santa2026::Puzzle pz;
    pz.id = "synth_v2_60b";
    pz.starting_values = {487, 947, 1513, 1965, 1998};
    pz.value_limit = 999268790660485826LL;
    pz.targets = {700000000000000000LL, 800000000000000000LL};
    pz.registers = 48;

    auto pp = bbv2::analyze_puzzle(pz);
    std::mt19937_64 rng(123);
    auto bank = bbv2::generate_bank(pz, pp, 42, bbv2::BankTemplate::DenseDualZone, rng);
    check(bank.K == 42 && bank.validate(), "K=42 DenseDualZone bank valid");

    bbv2::BigBankV2Index idx;
    idx.build_core(bank);
    idx.build_extended(60, 1000000);
    check(idx.u2_count >= 120000, "U2 count >= 120k at K=42");
    check(idx.ext_count >= 500000, "sorted_ext count >= 500k in full mode");

    // Verify sorted_ext is strictly increasing
    bool strict_inc = true;
    for (std::size_t i = 1; i < idx.sorted_ext.size(); ++i) {
        if (idx.sorted_ext[i].val <= idx.sorted_ext[i - 1].val) {
            strict_inc = false;
            break;
        }
    }
    check(strict_inc, "sorted_ext strictly increasing (deduplicated)");

    // Test 2-level QR target: x*y + u*v - r2 where x,u in sorted_u2, y,v in B, r2 in S1
    uint64_t y = bank.vals[bank.K - 1];
    uint64_t x = idx.sorted_u2[idx.sorted_u2.size() / 2].val;
    while (static_cast<__uint128_t>(x) * y > static_cast<__uint128_t>(bank.limit) / 2 && x > 10) {
        x = idx.sorted_u2[idx.sorted_u2.size() / 4].val;
        break;
    }
    uint64_t u = idx.sorted_u2[idx.sorted_u2.size() / 5].val;
    uint64_t v = bank.vals[10];
    uint64_t r2 = idx.s1[25].val;
    uint64_t T = x * y + u * v + r2;
    if (T <= bank.limit) {
        auto plan = idx.match_target(T, 45, 46, 47, 3, 12, false, 48, true);
        check(plan.valid && plan.cost <= 9 && verify_plan_full(bank, T, plan),
              "2-level QR synthetic target matched in <= 9 ops and verified");
    }

    // Test 60-bit random targets achieve <= 10 ops cleanly
    std::mt19937_64 trng(999);
    int total_c = 0;
    bool all_ok = true;
    for (int i = 0; i < 6; ++i) {
        uint64_t rt = (1ULL << 58) + (trng() % ((1ULL << 59) - (1ULL << 58)));
        auto plan = idx.match_target(rt, 45, 46, 47, 3, 12, false, 48, true);
        if (!plan.valid || !verify_plan_full(bank, rt, plan)) all_ok = false;
        total_c += plan.cost;
    }
    std::printf("  [unit] 6 random 59b targets avg cost = %.2f ops/T\n", total_c / 6.0);
    check(all_ok && total_c <= 60, "6 random 59b targets all verified and avg <= 10 ops/T");
}

void test_high_ceiling_and_exact_div() {
    santa2026::Puzzle pz;
    pz.id = "v2_ceiling";
    pz.starting_values = {179, 195};
    pz.value_limit = 999799715151077052LL;
    pz.targets = {
        pz.value_limit,
        pz.value_limit - 1,
        pz.value_limit - 7,
        pz.value_limit - 999999999LL,
        pz.value_limit - 12345678901234LL
    };
    pz.registers = 48;

    bbv2::SolveConfig cfg;
    cfg.seconds_budget = 1.0;
    cfg.seed = 42;
    auto prog = bbv2::solve_puzzle_bigbank_v2(pz, cfg);
    auto vr = santa2026::verify_program(pz, prog, true);
    check(vr.valid && vr.max_value_seen <= pz.value_limit,
          "BigBank-v2 strictly respects >0.999999 ceiling without overflow");

    // Exact division test: T * b in D2/Ext3
    santa2026::Puzzle pz2;
    pz2.id = "v2_exact_div";
    pz2.starting_values = {7, 13, 29, 53};
    pz2.value_limit = 1000000000000000LL;
    pz2.targets = {100000000000LL};
    pz2.registers = 48;
    auto pp2 = bbv2::analyze_puzzle(pz2);
    std::mt19937_64 rng2(55);
    auto b2 = bbv2::generate_bank(pz2, pp2, 32, bbv2::BankTemplate::WideMixed, rng2);
    bbv2::BigBankV2Index idx2;
    idx2.build_core(b2);
    idx2.build_extended(45, 500000);
    uint64_t div_b = b2.vals[2];  // 29
    uint64_t target = 0;
    for (const auto& e : idx2.sorted_ext) {
        if (e.val > div_b * 1000 && (e.val % div_b) == 0 && e.val <= b2.limit) {
            target = e.val / div_b;
            break;
        }
    }
    check(target > 0, "Constructed exact-div test target from sorted_ext");
    auto p_ed = idx2.match_target(target, 45, 46, 47, 3, 10, false, 48, true);
    check(p_ed.valid && p_ed.cost <= 4 && verify_plan_full(b2, target, p_ed),
          "Exact division T = Ext3/B matched in <= 4 ops and verified");
}

void test_real_puzzle_smoke() {
    auto puzzles = bigbank::load_puzzles_csv("../../data/puzzles.csv");
    bool ok_0703 = false, ok_0255 = false;
    for (const auto& pz : puzzles) {
        if (pz.id == "scored_0703" || pz.id == "scored_0255") {
            bbv2::SolveConfig cfg;
            cfg.seconds_budget = 2.0;
            cfg.seed = 42;
            bbv2::SolveStats st;
            auto prog = bbv2::solve_puzzle_bigbank_v2(pz, cfg, &st);
            auto vr = santa2026::verify_program(pz, prog, true);
            std::printf(
                "  [smoke-v2] %s: ops=%d (%.2f/T) valid=%d K=%d U2=%zu Ext=%zu evals=%d "
                "dyn=-%d pk=%d (%.2fs)\n",
                pz.id.c_str(), static_cast<int>(prog.size()),
                static_cast<double>(prog.size()) / pz.targets.size(), vr.valid ? 1 : 0, st.bank_K,
                st.best_u2_size, st.best_ext_size, st.bank_evals, st.dynamic_gain,
                vr.peak_live_regs, st.elapsed_sec);
            check(vr.valid && vr.peak_live_regs <= 48,
                  (pz.id == "scored_0703") ? "scored_0703 v2 verified" : "scored_0255 v2 verified");
            if (pz.id == "scored_0703") ok_0703 = true;
            if (pz.id == "scored_0255") ok_0255 = true;
        }
    }
    check(ok_0703 && ok_0255, "Real puzzle smoke tests executed");
}

}  // namespace

static void test_factorization_and_factored_product() {
    // 1. Deterministic primality & Pollard-Rho factorization on 60-bit composites
    const uint64_t p1 = 1000000007ULL;
    const uint64_t p2 = 1000000009ULL;
    check(bbv2::is_prime_u64(p1), "is_prime_u64(1e9+7)");
    check(bbv2::is_prime_u64(p2), "is_prime_u64(1e9+9)");
    check(!bbv2::is_prime_u64(p1 * p2), "composite semiprime rejected");

    std::vector<uint64_t> primes;
    bbv2::factor_u64(p1 * p2, primes);
    check(primes.size() == 2 && primes[0] == p1 && primes[1] == p2, "Pollard-Rho 60b semiprime");

    // 2. Smooth 50b composite divisor enumeration
    const uint64_t smooth = 3ULL * 5ULL * 7ULL * 199ULL * 199ULL * 10007ULL * 10009ULL;
    std::vector<uint64_t> divs;
    bbv2::enumerate_divisors_u64(smooth, divs, 256);
    check(!divs.empty(), "smooth composite divisors non-empty");
    bool all_div = true;
    for (uint64_t d : divs) {
        if (d < 2 || smooth % d != 0 || static_cast<__uint128_t>(d) * d > smooth) {
            all_div = false;
            break;
        }
    }
    check(all_div, "all enumerated divisors valid and <= sqrt(n)");
}

int main() {
    test_radix_sort_and_recipes();
    test_sorted_ext_and_2level_qr();
    test_high_ceiling_and_exact_div();
    test_factorization_and_factored_product();
    test_real_puzzle_smoke();

    std::printf("test_bigbank_v2: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
