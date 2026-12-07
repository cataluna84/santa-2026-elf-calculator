// Unit and end-to-end verification tests for clean-room D3-MITM CPU engine.

#include <cassert>
#include <cstdio>
#include <iostream>
#include <random>
#include <vector>

#include "bank.hpp"
#include "d3_table.hpp"
#include "mitm_solver.hpp"
#include "verifier.hpp"

using namespace d3mitm;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                   \
    do {                                                                   \
        if (cond) {                                                        \
            ++g_pass;                                                      \
        } else {                                                           \
            ++g_fail;                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        }                                                                  \
    } while (0)

static void test_fastdiv() {
    std::mt19937_64 rng(12345);
    std::vector<uint64_t> divs = {1, 2, 3, 4, 5, 7, 8, 12, 16, 17, 64, 100, 1000, 65536, 1000003, 999999937ULL};
    for (uint64_t d : divs) {
        FastDiv fd = FastDiv::make(d);
        for (int k = 0; k < 200; ++k) {
            uint64_t q_true = rng() % ((1ULL << 58) / std::max<uint64_t>(1, d) + 1);
            uint64_t n = q_true * d;
            uint64_t q_out = 0;
            bool ok = fd.divisible(n, q_out);
            CHECK(ok && q_out == q_true, "FastDiv exact multiple");
            if (d > 1) {
                uint64_t r = 1 + (rng() % (d - 1));
                uint64_t n2 = n + r;
                if (n2 > n) {
                    uint64_t q2 = 0;
                    CHECK(!fd.divisible(n2, q2), "FastDiv non-multiple rejected");
                }
            }
        }
    }
}

static void test_recipe_and_d3_table() {
    santa2026::Puzzle p;
    p.id = "synth_small";
    p.starting_values = {12, 34, 56};  // All even!
    p.targets = {123456789ULL, 234567891ULL, 345678913ULL, 456789135ULL};
    p.value_limit = 500000000ULL;
    p.registers = 48;

    auto bank = build_bank(p, 18, BankProfile::Balanced, 42);
    CHECK(bank.vals.size() == 18, "Bank reached target K=18");
    // Check 1 is in bank (breaks all-even starts!)
    bool has_one = false;
    for (uint64_t v : bank.vals) if (v == 1) has_one = true;
    CHECK(has_one, "Bank contains 1 for all-even starts");

    D3Table tbl;
    tbl.build(bank.vals, static_cast<uint64_t>(p.value_limit), 2);
    CHECK(tbl.d1_vals.size() > 50, "D1 non-empty");
    CHECK(tbl.d2_vals.size() > 1000, "D2 non-empty");
    CHECK(tbl.d3_vals.size() > 10000, "D3 non-empty");

    // Verify sortedness & exact recipe evaluation on sampled entries
    bool sorted_ok = std::is_sorted(tbl.d3_vals.begin(), tbl.d3_vals.end());
    CHECK(sorted_ok, "D3 vals globally sorted");

    bool eval_ok = true;
    std::size_t step = std::max<std::size_t>(1, tbl.d3_vals.size() / 500);
    for (std::size_t i = 0; i < tbl.d3_vals.size(); i += step) {
        uint64_t ev = 0;
        if (!eval_recipe(tbl.d3_recs[i], bank.vals, static_cast<uint64_t>(p.value_limit), ev) || ev != tbl.d3_vals[i]) {
            eval_ok = false;
            break;
        }
        if (!tbl.d3_set.contains(tbl.d3_vals[i])) {
            eval_ok = false;
            break;
        }
    }
    CHECK(eval_ok, "Sampled D3 recipes evaluate exactly and are present in FlatU64Set");

    // Verify end-to-end solve passes exact verifier
    SolveConfig cfg;
    cfg.threads = 2;
    auto res = solve_puzzle_with_bank(p, bank, cfg, &tbl);
    CHECK(res.valid, "Synthetic all-even puzzle verified valid");
}

static void test_tight_ceiling_single_start() {
    santa2026::Puzzle p;
    p.id = "synth_tight_single";
    p.starting_values = {1071};
    p.value_limit = 1000000000000ULL;  // 10^12
    p.targets = {
        111111111111ULL,
        555555555555ULL,
        999999999997ULL,  // 0.999999999997 * limit!
        999999999999ULL   // limit - 1!
    };
    p.registers = 48;

    auto bank = build_bank(p, 26, BankProfile::Concentrated, 99);
    SolveConfig cfg;
    cfg.threads = 2;
    auto res = solve_puzzle_with_bank(p, bank, cfg, nullptr);
    CHECK(res.valid, "Tight-ceiling single-start puzzle verified valid");
    std::printf("  synth_tight_single: valid=%d, total_ops=%d\n", res.valid ? 1 : 0, res.total_ops);
}

void test_factor() {
    CHECK(factor_detail::is_prime_u64(2), "2 is prime");
    CHECK(factor_detail::is_prime_u64(1000000007ULL), "1e9+7 is prime");
    CHECK(factor_detail::is_prime_u64(1152921504606846883ULL), "60-bit prime is prime");
    CHECK(!factor_detail::is_prime_u64(1), "1 is not prime");
    CHECK(!factor_detail::is_prime_u64(561), "561 Carmichael not prime");
    CHECK(!factor_detail::is_prime_u64(1000000007ULL * 1000000009ULL), "60-bit semiprime not prime");

    uint64_t p1 = 1000000007ULL;
    uint64_t p2 = 1000000009ULL;
    uint64_t n = p1 * p2;
    auto f = factorize_u64(n);
    CHECK(f.size() == 2 && f[0] == p1 && f[1] == p2, "60-bit semiprime factored exactly");

    auto divs = balanced_divisors(n, 32);
    CHECK(divs.size() == 1 && divs[0] == p1, "semiprime balanced divisor == p1");

    uint64_t m = 2ULL * 3 * 5 * 7 * 11 * 13 * 100003ULL * 100019ULL;
    auto fm = factorize_u64(m);
    uint64_t prod = 1;
    for (uint64_t q : fm) {
        CHECK(factor_detail::is_prime_u64(q), "factor is prime");
        prod *= q;
    }
    CHECK(prod == m, "product of factors equals original");
    auto dm = balanced_divisors(m, 64);
    CHECK(!dm.empty(), "balanced_divisors non-empty");
    for (uint64_t d : dm) {
        CHECK(m % d == 0 && static_cast<u128>(d) * d <= m, "divisor exact and <= sqrt(m)");
    }
}

int main() {
    test_fastdiv();
    test_factor();
    test_recipe_and_d3_table();
    test_tight_ceiling_single_start();
    std::printf("Tests finished: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
