#include "cosynth_oracle.cuh"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace cosynth;

static int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                      \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

static void test_arith_primitives() {
    uint64_t out = 0ULL;
    const uint64_t lim = (1ULL << 60) - 1ULL;
    EXPECT_TRUE(add_le_limit(100ULL, 200ULL, lim, out) && out == 300ULL, "add_le_limit basic");
    EXPECT_TRUE(!add_le_limit(lim, 1ULL, lim, out), "add_le_limit overflow guard");
    EXPECT_TRUE(sub_pos(500ULL, 200ULL, out) && out == 300ULL, "sub_pos basic");
    EXPECT_TRUE(!sub_pos(200ULL, 200ULL, out), "sub_pos zero rejected");
    EXPECT_TRUE(!sub_pos(100ULL, 200ULL, out), "sub_pos negative rejected");
    EXPECT_TRUE(mul_le_limit(1ULL << 30, 1ULL << 29, lim, out) && out == (1ULL << 59), "mul_le_limit 59b");
    EXPECT_TRUE(!mul_le_limit(1ULL << 31, 1ULL << 30, lim, out), "mul_le_limit > limit rejected");
    EXPECT_TRUE(!mul_le_limit(1ULL << 40, 1ULL << 40, lim, out), "mul_le_limit 128b overflow rejected");
    EXPECT_TRUE(exact_div_pos(1000ULL, 25ULL, out) && out == 40ULL, "exact_div_pos exact");
    EXPECT_TRUE(!exact_div_pos(1001ULL, 25ULL, out), "exact_div_pos non-exact rejected");
    EXPECT_TRUE(isqrt64(1000000000000ULL) == 1000000ULL, "isqrt64 exact");

    // FastDiv64 exact test across odd and even divisors
    uint64_t divs[] = {3ULL, 4ULL, 7ULL, 12ULL, 999983ULL, (1ULL << 20) + 12ULL};
    for (uint64_t d : divs) {
        FastDiv64 fd = make_fast_div64(d, lim);
        uint64_t q = 0ULL;
        EXPECT_TRUE(fd.try_div(d * 1234567ULL, q) && q == 1234567ULL, "FastDiv64 exact multiple");
        EXPECT_TRUE(!fd.try_div(d * 1234567ULL + 1ULL, q), "FastDiv64 non-multiple rejected");
    }
    std::printf("[PASS] Test 1: Safe 64-bit/__uint128_t arithmetic & FastDiv64\n");
}

static void test_10gib_bloom_and_templates(CosynthOracle& oracle) {
    const uint64_t lim = (1ULL << 60) - 1ULL;
    // Build a clean small bank B (K=18) spanning 1..30 bits
    std::vector<uint64_t> bank = {
        1ULL, 2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 17ULL, 29ULL,
        131ULL, 521ULL, 2053ULL, 8209ULL, 32771ULL, 131101ULL,
        524309ULL, 2097169ULL, 8388617ULL, 33554467ULL
    };
    EXPECT_TRUE(oracle.set_bank(bank, lim, /*build_d3=*/true), "set_bank + 10GiB D3 Bloom build");
    EXPECT_TRUE(oracle.stats().bloom_d3_bytes >= 6ULL * 1024ULL * 1024ULL * 1024ULL, "D3 Bloom >= 6 GiB");
    EXPECT_TRUE(oracle.d1().size() > 50U, "D1 populated");
    EXPECT_TRUE(oracle.d2().size() > 1000U, "D2 populated");

    double fpr = oracle.measure_d3_bloom_fpr(262144U, 0x123456789ABCDEFULL);
    std::printf("  D3 Bloom: %zu MiB, inserts=%llu, build=%.1f ms, measured_FPR=%.3e\n",
                static_cast<size_t>(oracle.stats().bloom_d3_bytes / (1024ULL * 1024ULL)),
                static_cast<unsigned long long>(oracle.stats().d3_inserts),
                oracle.stats().last_d3_build_ms,
                fpr);
    EXPECT_TRUE(fpr < 1e-6, "D3 Blocked Bloom measured FPR < 1e-6");

    // Pick concrete D1, D2, D3 elements from this exact bank with guaranteed no-overflow bounds!
    const auto& d1 = oracle.d1();
    const auto& d2 = oracle.d2();
    uint64_t u1 = 0ULL, u2 = 0ULL;
    for (const auto& e : d1) {
        if (u1 == 0ULL && e.val >= 200ULL && e.val <= 50000ULL) u1 = e.val;
        else if (u2 == 0ULL && e.val >= 100ULL && e.val <= 20000ULL && e.val != u1) u2 = e.val;
    }
    EXPECT_TRUE(u1 > 0ULL && u2 > 0ULL, "Selected bounded D1 values");
    // Choose mid-range D2 values in [2^18, 2^24] so products fit well inside 60 bits
    uint64_t w1 = 0ULL, w2 = 0ULL, w3 = 0ULL;
    for (const auto& e : d2) {
        if (e.val >= (1ULL << 18) && e.val <= (1ULL << 24)) {
            if (w1 == 0ULL) w1 = e.val;
            else if (w2 == 0ULL && e.val != w1) w2 = e.val;
            else if (w3 == 0ULL && e.val != w1 && e.val != w2) { w3 = e.val; break; }
        }
    }
    EXPECT_TRUE(w1 > 0ULL && w2 > 0ULL && w3 > 0ULL, "Selected mid-range D2 values");
    uint64_t d3_a = w1 + bank[11];  // guaranteed in D3 = D2 + B!
    uint64_t d3_b = w2 + bank[12];  // guaranteed in D3 = D2 + B!

    // Construct synthetic targets for EVERY template:
    //   T0: T6  = w1 * w2 + u1                  [(D2*D2)+-D1]
    //   T1: T7A = d3_a * w2 + u1                [(D3*D2)+-D1]
    //   T2: T7B = (w1 + w2) * u1 + u2           [(D2+-D2)*D1+-D1]
    //   T3: Exact-Div Dual: T3 * 7 = w1 * w2 + u1 (ensure divisible by 7!)
    //   T4: T8  = d3_a * d3_b + bank[5]         [D3*D3+-B]
    uint64_t T0 = w1 * w2 + u1;
    uint64_t T1 = d3_a * w2 + u1;
    uint64_t T2 = (w1 + w2) * u1 + u2;
    uint64_t T3 = 0ULL;
    // Find an exact-div target T3 where T3 * bank[3] (5) = w1 * w_k + u1
    uint64_t div_b = bank[3];  // 5
    for (const auto& e : d2) {
        if (e.val >= (1ULL << 18) && e.val <= (1ULL << 26)) {
            uint64_t rhs = w1 * e.val + u1;
            if (rhs <= lim && (rhs % div_b) == 0ULL) {
                T3 = rhs / div_b;
                break;
            }
        }
    }
    EXPECT_TRUE(T3 > 0ULL, "Constructed Exact-Div synthetic target");
    uint64_t T4 = d3_a * d3_b + bank[5];

    std::vector<uint64_t> syn_targets = {T0, T1, T2, T3, T4};
    auto hits = oracle.probe_single_templates(syn_targets, true, true, true, 12);
    bool got_t0 = false, got_t1 = false, got_t2 = false, got_t3_div = false, got_t4 = false;
    for (const auto& h : hits) {
        if (h.target_idx == 0 && h.div_b_idx == 255U) got_t0 = true;
        if (h.target_idx == 1 && h.div_b_idx == 255U) got_t1 = true;
        if (h.target_idx == 2 && h.div_b_idx == 255U) got_t2 = true;
        if (h.target_idx == 3 && h.div_b_idx != 255U) got_t3_div = true;
        if (h.target_idx == 4 && h.div_b_idx == 255U) got_t4 = true;
    }
    std::printf("  Synthetic template recovery: T6=%d T7A=%d T7B=%d ExactDiv=%d T8=%d (hits=%zu, %.1f ms)\n",
                got_t0, got_t1, got_t2, got_t3_div, got_t4, hits.size(), oracle.stats().last_single_probe_ms);
    EXPECT_TRUE(got_t0, "Recovered T6 (D2*D2)+-D1");
    EXPECT_TRUE(got_t1, "Recovered T7A (D3*D2)+-D1");
    EXPECT_TRUE(got_t2, "Recovered T7B (D2+-D2)*D1+-D1");
    EXPECT_TRUE(got_t3_div, "Recovered Exact-Div Dual T*b = expr");
    EXPECT_TRUE(got_t4, "Recovered T8 D3*D3+-B");

    // Test 4: Synthetic 3-target exact shared hub + 2-target 1-op shifted hub via cub::DeviceRadixSort!
    uint64_t shared_h = d3_a;  // in D3!
    uint64_t shift_d = bank[9]; // 521 (in B!)
    uint64_t shifted_h2 = shared_h + shift_d;
    // Choose 3 distinct D2 multipliers > 2^18 and 3 D3 remainders < M
    std::vector<uint64_t> ms;
    for (const auto& e : d2) {
        if (e.val >= (1ULL << 20) && e.val <= (1ULL << 25)) {
            ms.push_back(e.val);
            if (ms.size() == 5U) break;
        }
    }
    EXPECT_TRUE(ms.size() >= 4U, "Selected 4 D2 multipliers for hub collision test");
    uint64_t r0 = bank[7] + bank[8];         // in D1 (subset of D3_bloom)
    uint64_t r1 = bank[8] + bank[9];         // in D1
    uint64_t r2 = bank[6] + bank[10];        // in D1
    uint64_t H0 = shared_h * ms[0] + r0;
    uint64_t H1 = shared_h * ms[1] - r1;
    uint64_t H2 = shared_h * ms[2] + r2;
    uint64_t H3 = shifted_h2 * ms[3] + r0;   // shifted by bank[9] from shared_h!

    std::vector<uint64_t> hub_targets = {H0, H1, H2, H3};
    auto groups = oracle.find_backward_hub_collisions(hub_targets, false, true, 0, 2048U);
    bool found_3t_exact = false;
    bool found_shifted = false;
    for (const auto& g : groups) {
        if (g.shift_d == 0ULL && g.h_val == shared_h && g.num_targets >= 3U) {
            found_3t_exact = true;
        }
        if (g.shift_d == shift_d && g.h_val == shared_h && g.num_targets >= 2U) {
            found_shifted = true;
        }
    }
    std::printf("  Backward hub collisions: tuples=%u exact_grps=%u shifted_grps=%u "
                "probe=%.1fms sort=%.1fms | 3T_exact=%d 2T_shifted=%d\n",
                oracle.stats().last_hub_tuples,
                oracle.stats().last_exact_groups,
                oracle.stats().last_shifted_groups,
                oracle.stats().last_hub_probe_ms,
                oracle.stats().last_hub_sort_ms,
                found_3t_exact,
                found_shifted);
    EXPECT_TRUE(found_3t_exact, "Recovered 3-target exact shared hub via cub::DeviceRadixSort");
    EXPECT_TRUE(found_shifted, "Recovered 2-target 1-op shifted hub via cub::DeviceRadixSort");

    std::printf("[PASS] Tests 2-4: 10 GiB D3 Blocked Bloom, T6/T7A/T7B/ExactDiv/T8, and Multi-Target Hub Collisions\n");
}

int main() {
    test_arith_primitives();

    CosynthOracle oracle;
    if (!oracle.init(0, 10240, 256)) {
        std::fprintf(stderr, "[FAIL] Failed to initialize CosynthOracle on GPU 0\n");
        return 1;
    }
    std::printf("[INFO] Running on GPU 0: %s | D3 Bloom=%zu MiB | Free VRAM=%zu MiB\n",
                oracle.device_name().c_str(),
                static_cast<size_t>(oracle.stats().bloom_d3_bytes / (1024ULL * 1024ULL)),
                static_cast<size_t>(oracle.free_vram_bytes() / (1024ULL * 1024ULL)));

    test_10gib_bloom_and_templates(oracle);
    oracle.shutdown();

    if (g_failures > 0) {
        std::fprintf(stderr, "[TEST SUITE FAILED] %d failures\n", g_failures);
        return 1;
    }
    std::printf("[ALL UNIT TESTS PASSED] 0 failures\n");
    return 0;
}
