// Comprehensive ASan/UBSan unit tests for cpp/struct_inv (Stage 0 QA gate).

#include "common.hpp"
#include "dag_builder.hpp"
#include "module_mixed.hpp"
#include "module_mult.hpp"
#include "module_shared.hpp"
#include "nt.hpp"

#include <cassert>
#include <iostream>
#include <vector>

using namespace struct_inv;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

static void test_nt_and_lll() {
    std::cout << "[TEST 1] test_nt_and_lll ... ";
    // Primality & Pollard-Rho
    check(is_prime_u64(2), "2 is prime");
    check(is_prime_u64(9999999967ULL), "large prime");
    check(!is_prime_u64(9999999967ULL * 3ULL), "composite");

    uint64_t n = 2ULL * 2 * 3 * 5 * 5 * 97 * 10007ULL;
    auto fac = factorize_u64(n);
    uint64_t prod = 1;
    for (const auto& [p, e] : fac) {
        check(is_prime_u64(p), "factor is prime");
        for (int k = 0; k < e; ++k) prod *= p;
    }
    check(prod == n, "factorization product exact");

    // Overflow safety
    uint64_t out = 0;
    check(!safe_mul(1000000000000ULL, 1000000000000ULL, 1000000000000000000ULL, out), "mul overflow blocked");
    check(safe_div_exact(100, 4, 1000, out) && out == 25, "exact div ok");
    check(!safe_div_exact(100, 3, 1000, out), "non-exact div blocked");

    // 4D/5D LLL SDA-ACD hub recovery on synthetic noisy multiples of H = 987654321
    uint64_t H = 987654321ULL;
    std::vector<uint64_t> noisy = {
        3ULL * H + 7,
        5ULL * H - 11,
        11ULL * H + 19,
        17ULL * H - 23,
        29ULL * H + 5,
        43ULL * H - 13,
    };
    auto hubs = discover_mdl_hubs(noisy, 42, 60, 10.0);
    bool found_H = false;
    for (const auto& h : hubs) {
        if (h.d == H) found_H = true;
    }
    check(found_H, "LLL/CF discovered exact latent hub H");
    std::cout << "PASS (hubs=" << hubs.size() << ")\n";
}

static void test_module1_shared_atoms_prefix_steiner() {
    std::cout << "[TEST 2] test_module1_shared_atoms_prefix_steiner ... ";
    // Synthetic shared puzzle: 2 base atoms a=65537+..., b=131071+... with degree-2 monomials,
    // binary-prefix multipliers (a >> 8), and exact-div relations!
    uint64_t a = 314159ULL;
    uint64_t b = 271828ULL;
    uint64_t pref_a = a >> 8;  // 1227
    PuzzleData pz;
    pz.id = "synth_shared";
    pz.starts = {3, 7, 11};
    pz.value_limit = 1000000000000000000ULL;
    pz.registers = 48;
    pz.raw_targets = {
        a * a + 5,
        a * b - 7,
        b * b + 11,
        3ULL * a * a + 17,
        6ULL * a * b - 19,
        12ULL * b * b + 23,
        pref_a * a * a + 3,
        (pref_a * 2ULL) * a * b - 11,
        (a * b) * 9ULL / 2ULL,   // exact div: b is even so 2 | a*b
        a * b + b * b + 7,       // linear comb
    };
    pz.targets = pz.raw_targets;
    std::sort(pz.targets.begin(), pz.targets.end());
    pz.targets.erase(std::unique(pz.targets.begin(), pz.targets.end()), pz.targets.end());

    SharedTelemetry tel;
    auto co = compile_shared_cold(pz, 42, tel);
    check(co.valid, "M1 output valid");
    check(co.peak_regs <= 48, "M1 peak <= 48");
    // Verify atom recovery found a and b (up to exact power-of-2 divisor, e.g. b/2 when b is even)
    auto matches_atom = [](uint64_t x, uint64_t ref) {
        return x == ref || x * 2ULL == ref || x * 4ULL == ref || ref * 2ULL == x;
    };
    bool found_a = false, found_b = false;
    for (uint64_t x : tel.atoms) {
        if (matches_atom(x, a)) found_a = true;
        if (matches_atom(x, b)) found_b = true;
    }
    if (!(found_a && found_b)) {
        std::cerr << "Recovered atoms:";
        for (uint64_t x : tel.atoms) std::cerr << " " << x;
        std::cerr << "\n";
    }
    check(found_a && found_b, "M1 recovered both latent atoms a and b");
    // Naive binary synthesis of 10 ~45-55b targets would take > 450 ops; M1 must crush it < 65 ops!
    check(co.ops < 65, "M1 achieved strong structural compression (< 65 ops)");
    std::cout << "PASS (ops=" << co.ops << ", peak=" << co.peak_regs
              << ", atoms=" << tel.atoms.size() << ", pref=" << tel.prefix_hits << ")\n";
}

static void test_module2_mult_jvasc_exact_div() {
    std::cout << "[TEST 3] test_module2_mult_jvasc_exact_div ... ";
    // Synthetic multiplicative puzzle: overlapping smooth prime powers + shifted smooth + rational ratios
    PuzzleData pz;
    pz.id = "synth_mult";
    pz.starts = {5, 13};
    pz.value_limit = 1000000000000000000ULL;
    pz.registers = 48;
    // Common pool: 2, 3, 5, 7, 11, 13, 17, 19
    uint64_t base1 = 2ULL * 2 * 3 * 3 * 5 * 7 * 11 * 13 * 17;  // 3063060
    pz.raw_targets = {
        base1,
        base1 * 3ULL / 2ULL,           // exact rational ratio 3/2
        base1 * 5ULL / 3ULL,           // exact rational ratio 5/3
        base1 * 7ULL / 5ULL,           // exact rational ratio 7/5
        base1 * 19ULL,                 // multiple
        base1 * 19ULL * 11ULL + 7,     // shifted smooth (+7)
        base1 * 17ULL * 13ULL - 5,     // shifted smooth (-5)
        base1 * 21ULL + 3,             // shifted smooth (+3)
        base1 * 77ULL / 3ULL,          // rational ratio 77/3
        base1 * 91ULL - 13,            // shifted smooth (-13)
    };
    pz.targets = pz.raw_targets;
    std::sort(pz.targets.begin(), pz.targets.end());
    pz.targets.erase(std::unique(pz.targets.begin(), pz.targets.end()), pz.targets.end());

    MultTelemetry tel;
    auto co = compile_mult_cold(pz, 42, tel);
    check(co.valid, "M2 output valid");
    check(co.peak_regs <= 48, "M2 peak <= 48");
    check(co.ops < 48, "M2 JVASC + exact-div compressed < 48 ops");
    check(co.div_ops > 0 || tel.jvasc_contractions > 0, "M2 used exact-div or JVASC contractions");
    std::cout << "PASS (ops=" << co.ops << ", peak=" << co.peak_regs
              << ", div=" << co.div_ops << ", jvasc=" << tel.jvasc_contractions << ")\n";
}

static void test_module3_mixed_partition_and_warm_inject() {
    std::cout << "[TEST 4] test_module3_mixed_partition_and_warm_inject ... ";
    // Synthetic mixed puzzle: 6 structured S_out targets (~30-40b sharing H) + 8 C_dom targets (~54-56b)
    uint64_t H = 4194307ULL * 257ULL;  // ~30b hub
    PuzzleData pz;
    pz.id = "synth_mixed";
    pz.starts = {4, 9, 15};
    pz.value_limit = 1000000000000000000ULL;
    pz.registers = 48;
    pz.raw_targets = {
        // S_out (6 structured targets sharing H)
        3ULL * H + 4,
        5ULL * H - 9,
        11ULL * H + 15,
        19ULL * H - 4,
        29ULL * H + 9,
        43ULL * H - 15,
        // C_dom (8 independent 55b targets inside 1 decade [3e16..8e16])
        31415926535897931ULL,
        37182818284590453ULL,
        41421356237309509ULL,
        47320508075688777ULL,
        52360679774997899ULL,
        58496250072115617ULL,
        64142135623730951ULL,
        71828182845904523ULL,
    };
    pz.targets = pz.raw_targets;
    std::sort(pz.targets.begin(), pz.targets.end());
    pz.targets.erase(std::unique(pz.targets.begin(), pz.targets.end()), pz.targets.end());

    auto mp = partition_mixed_targets(pz.targets);
    check(mp.is_mixed, "M3 detected mixed partition");
    check(mp.s_out.size() == 6 && mp.c_dom.size() == 8, "M3 exact S_out=6 / C_dom=8 split");

    MixedTelemetry mtel;
    auto cold = compile_mixed_cold(pz, 42, mtel);
    check(cold.valid, "M3 cold valid");
    check(cold.peak_regs <= 48, "M3 cold peak <= 48");

    // Construct a deliberately bloated init program (missing H: builds all 14 targets via radix-256)
    ValueDag bloat_vd;
    bloat_vd.init(pz);
    auto bloat_co = synthesize_cdom_on_base(pz, bloat_vd, pz.targets, 256, "bloated_init");
    check(bloat_co.valid, "bloated init valid");

    WarmInjectTelemetry wtel;
    auto inj = warm_hub_inject(pz, bloat_co.program, 6, 42, wtel);
    check(inj.valid, "M3 warm_hub_inject valid");
    check(inj.peak_regs <= 48, "M3 warm_hub_inject peak <= 48");
    check(inj.ops < bloat_co.ops, "M3 warm_hub_inject strictly compressed bloated init by injecting H");
    std::cout << "PASS (cold=" << cold.ops << ", bloat=" << bloat_co.ops
              << " -> warm_inj=" << inj.ops << ", saved=" << (bloat_co.ops - inj.ops) << ")\n";
}

static void test_edge_cases() {
    std::cout << "[TEST 5] test_edge_cases ... ";
    // Puzzle where starts has no 1, single target, and duplicate target in raw_targets
    PuzzleData pz;
    pz.id = "edge_case";
    pz.starts = {17, 29};
    pz.value_limit = 1000000000ULL;
    pz.registers = 48;
    pz.raw_targets = {123456789ULL, 123456789ULL};
    pz.targets = {123456789ULL};

    SharedTelemetry stel;
    auto c1 = compile_shared_cold(pz, 7, stel);
    check(c1.valid && c1.peak_regs <= 48, "edge case M1 valid");

    MultTelemetry mtel;
    auto c2 = compile_mult_cold(pz, 7, mtel);
    check(c2.valid && c2.peak_regs <= 48, "edge case M2 valid");

    // Round-trip program serialization
    std::string js = santa2026::serialize_program(c1.program);
    std::vector<santa2026::Instruction> parsed;
    std::string err;
    check(santa2026::parse_program_json(js, parsed, err), "JSON roundtrip parse ok");
    check(parsed.size() == c1.program.size(), "JSON roundtrip length exact");
    std::cout << "PASS (M1=" << c1.ops << ", M2=" << c2.ops << ")\n";
}

int main() {
    test_nt_and_lll();
    test_module1_shared_atoms_prefix_steiner();
    test_module2_mult_jvasc_exact_div();
    test_module3_mixed_partition_and_warm_inject();
    test_edge_cases();
    std::cout << "ALL 5/5 STRUCT_INV UNIT TESTS PASSED!\n";
    return 0;
}
