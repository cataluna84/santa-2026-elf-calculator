#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <unordered_set>
#include <vector>

#include "arith_utils.hpp"
#include "bilinear_oracle.cuh"
#include "bilinear_solver.hpp"
#include "ssa_sched.hpp"
#include "verifier.hpp"

using namespace bilinear_mitm;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "FAIL: " << msg << "\n";
    }
}

// Helper: verify that new_vals can be constructed from K in exact order, each <= L, ending with T
bool verify_new_vals_constructs(
    const std::vector<uint64_t>& K,
    uint64_t L,
    uint64_t target,
    const std::vector<uint64_t>& new_vals) {
    std::unordered_set<uint64_t> avail(K.begin(), K.end());
    if (avail.count(target)) return new_vals.empty();
    for (uint64_t v : new_vals) {
        if (v == 0ULL || v > L) return false;
        if (avail.count(v)) continue;
        bool ok = false;
        if (v == 1ULL && !avail.empty()) {
            ok = true;
        } else {
            for (uint64_t a : avail) {
                if (v > a && avail.count(v - a)) { ok = true; break; }
                if (v <= L - a && avail.count(v + a)) { ok = true; break; }
                if (a > v && avail.count(a - v)) { ok = true; break; }
                if (a >= 2ULL && (v % a) == 0ULL && avail.count(v / a)) { ok = true; break; }
                uint64_t va = 0ULL;
                if (a >= 2ULL && mul_le_limit(v, a, L, va) && avail.count(va)) { ok = true; break; }
            }
        }
        if (!ok) return false;
        avail.insert(v);
    }
    return avail.count(target) > 0;
}

// Test 1: 64-bit Lemire Blocked Bloom addressing over non-power-of-2 8-10 GiB sizes & D1/D2 exactness
void test_bloom_64bit_and_le2(GpuBilinearOracle& oracle) {
    std::cout << "[Test 1] 64-bit Lemire 8-10 GiB Bloom addressing + D1/D2 exactness...\n";

    // Pure 64-bit addressing check for 9216 MiB (9 GiB) and 10240 MiB (10 GiB)
    const uint64_t sizes[] = {
        9216ULL * 1024ULL * 1024ULL,
        10240ULL * 1024ULL * 1024ULL,
    };
    for (uint64_t bytes : sizes) {
        bool saw_above_4g = false;
        bool all_in_bounds = true;
        bool all_pop4 = true;
        for (uint64_t i = 1; i <= 5000; ++i) {
            uint64_t v = splitmix64(0x123456789abcdef0ULL + i) & ((1ULL << 60) - 1ULL);
            uint64_t blk = 0, off = 0, mlo = 0, mhi = 0;
            compute_bloom_address_64bit(v, bytes, blk, off, mlo, mhi);
            if (off + 16ULL > bytes) all_in_bounds = false;
            if (off > (1ULL << 32)) saw_above_4g = true;
            if (__builtin_popcountll(mlo) < 1 || __builtin_popcountll(mlo) > 4) all_pop4 = false;
            if (__builtin_popcountll(mhi) < 1 || __builtin_popcountll(mhi) > 4) all_pop4 = false;
        }
        check(all_in_bounds, "64-bit Lemire Bloom byte offsets stay strictly within [0, bloom_bytes)");
        check(saw_above_4g, "64-bit Lemire Bloom reaches byte offsets > 4 GiB without 32-bit truncation");
        check(all_pop4, "128-bit Bloom masks set valid 1..4 bits per 64-bit lane");
    }

    // D1 / D2 / sorted_le2 / le2_ht exactness
    std::vector<uint64_t> K = {3, 7, 13, 29, 53, 101};
    const uint64_t L = 1000000000ULL;
    auto bst = oracle.build_bank(K, L, {}, WIN_CORE);
    check(bst.k_size == 6, "K size == 6");
    check(bst.d1_size > 20, "D1 non-empty");
    check(bst.le2_size > bst.d1_size + bst.k_size, "le2 includes D2");
    check(bst.bloom_tier == 3, "bloom_tier == 3 for |K| <= 64");
    check(oracle.current_window_kind() == WIN_CORE, "current_window_kind tracks WIN_CORE");

    const auto& vals = oracle.host_le2_vals();
    const auto& meta = oracle.host_le2_meta();
    bool sorted_strict = true;
    for (size_t i = 1; i < vals.size(); ++i) {
        if (vals[i] <= vals[i - 1]) { sorted_strict = false; break; }
    }
    check(sorted_strict, "sorted_le2 strictly sorted");
    for (uint64_t kv : K) {
        uint32_t m = kMetaNone;
        check(oracle.debug_check_le2(kv, m) && meta_tier(m) == 0U, "K entry in le2_ht with tier 0");
    }
    int ok_rec = 0;
    size_t step = std::max<size_t>(1, vals.size() / 60);
    for (size_t i = 0; i < vals.size(); i += step) {
        uint64_t v = 0ULL;
        std::vector<uint64_t> nv;
        if (oracle.reconstruct_le2_meta(meta[i], v, nv) && v == vals[i]) ++ok_rec;
    }
    check(ok_rec >= 50, "reconstruct_le2_meta matches sorted_le2 values");
}

// Test 2 (Upgrade 1): Register-Windowed |K_local| <= 60 D3 Bloom on Warm DAGs (zero-FN + low FPR)
void test_upgrade1_windowed_d3_bloom(GpuBilinearOracle& oracle) {
    std::cout << "[Test 2] Upgrade 1: Register-Windowed |K_local|<=56 D3 Bloom (W_core/W_live/W_band/W_tail)...\n";

    // Build a synthetic warm program with > 80 distinct values (>64, so full K_kept would drop to D2!)
    santa2026::Puzzle puz;
    puz.id = "unit_win_d3";
    puz.registers = 48;
    puz.starting_values = {3, 5, 7, 11};
    puz.value_limit = 1000000000000LL;

    std::vector<santa2026::Instruction> prog;
    std::vector<uint64_t> regs(48, 0ULL);
    for (size_t i = 0; i < puz.starting_values.size(); ++i) regs[i] = static_cast<uint64_t>(puz.starting_values[i]);
    // Generate 85 strictly increasing distinct values chained through regs 4..43,
    // anchored by a second target tgt2 so stripping tgt keeps all >= 85 values in K_kept!
    int prev_r = 3;  // starts at 11
    for (int step = 0; step < 85; ++step) {
        int d = 4 + (step % 40);
        uint64_t v = regs[prev_r] + regs[0];  // +3 each step: 14, 17, 20, ..., 266
        prog.push_back(santa2026::Instruction{'+', prev_r, 0, d});
        regs[d] = v;
        prev_r = d;
    }
    uint64_t tgt2 = regs[prev_r];  // depends on the entire 85-op chain!
    uint64_t p1 = regs[10] * regs[11];
    prog.push_back(santa2026::Instruction{'*', 10, 11, 44});
    regs[44] = p1;
    uint64_t p2 = p1 * regs[12];
    prog.push_back(santa2026::Instruction{'*', 44, 12, 45});
    regs[45] = p2;
    uint64_t tgt = p2 + regs[13];
    prog.push_back(santa2026::Instruction{'+', 45, 13, 46});
    regs[46] = tgt;
    puz.targets = {static_cast<int64_t>(tgt2), static_cast<int64_t>(tgt)};

    auto vr = santa2026::verify_program(puz, prog, true);
    check(vr.valid, "Synthetic >80-op warm program is valid");

    TargetConeInfo ci;
    bool got_cone = compute_strip_cone(puz, prog, tgt, 0ULL, ci);
    check(got_cone && ci.kept_vals_sorted.size() > 64, "Warm DAG K_kept exceeds 64 (would disable D3 without windowing)");

    WindowedKPools wp;
    bool got_wp = build_windowed_k_pools(puz, prog, ci.kept_vals_sorted, tgt, wp, 56);
    check(got_wp, "build_windowed_k_pools succeeded");
    check(!wp.K_core.empty() && wp.K_core.size() <= 56, "W_core non-empty and <= 56");
    check(!wp.K_local.empty() && wp.K_local.size() <= 56, "W_live non-empty and <= 56");
    check(!wp.K_band.empty() && wp.K_band.size() <= 56, "W_band non-empty and <= 56");
    check(!wp.K_tail.empty() && wp.K_tail.size() <= 56, "W_tail non-empty and <= 56");

    // Build D3 Bloom on W_live (<= 56) -> must unlock bloom_tier == 3 with ZERO false negatives!
    auto bst = oracle.build_bank(wp.K_local, static_cast<uint64_t>(puz.value_limit), {}, WIN_LIVE);
    check(bst.bloom_tier == 3, "W_live <= 56 unlocks full D3 Blocked Bloom (bloom_tier == 3)");
    check(bst.d3_tree_inserted > 0 && bst.d3_chain_inserted > 0, "Both D3_tree and D3_chain inserted into Bloom");

    // Verify ZERO false negatives on D3_tree sample
    const auto& d1 = oracle.host_D1();
    const uint64_t L = static_cast<uint64_t>(puz.value_limit);
    int fn_tree = 0;
    for (size_t i = 0; i < std::min<size_t>(20, d1.size()); ++i) {
        for (size_t j = i; j < std::min<size_t>(20, d1.size()); ++j) {
            uint64_t u = d1[i].val, v = d1[j].val;
            if (u + v <= L && !oracle.debug_check_d3_bloom(u + v)) ++fn_tree;
            if (v > u && !oracle.debug_check_d3_bloom(v - u)) ++fn_tree;
        }
    }
    check(fn_tree == 0, "Windowed D3_tree Bloom has ZERO false negatives");

    // Verify low FPR on random 40-bit probes
    int fp = 0;
    for (int i = 0; i < 300; ++i) {
        uint64_t rv = (splitmix64(0xcafebabe0000ULL + static_cast<uint64_t>(i)) % (L / 2ULL)) + (L / 2ULL);
        if (oracle.debug_check_d3_bloom(rv)) ++fp;
    }
    check(fp <= 2, "Windowed D3 Bloom FPR near zero on random probes");
}

// Test 3 (Upgrade 2A): Kernel 8 ((D3 * D2) +- D1) exact discovery & CPU verification
void test_upgrade2a_k8_d3_d2_d1() {
    std::cout << "[Test 3] Upgrade 2A: K8 ((D3 * D2) +- D1) exact discovery...\n";
    OracleConfig cfg{};
    cfg.bloom_mb = 512;
    cfg.enable_kernel1 = false;
    cfg.enable_kernel2 = false;
    cfg.enable_kernel3 = false;
    cfg.enable_kernel4 = false;
    cfg.enable_kernel5 = false;
    cfg.enable_ediv_k5 = false;
    cfg.enable_kernel6 = false;
    cfg.enable_kernel7 = false;
    cfg.enable_kernel8 = true;
    cfg.enable_kernel9 = false;
    cfg.enable_kernel10 = false;
    cfg.enable_async_pollard = false;
    GpuBilinearOracle oracle(cfg);

    std::vector<uint64_t> K = {5, 11, 19, 37, 71, 139, 281, 577};
    const uint64_t L = (1ULL << 60) - 1ULL;
    auto bst = oracle.build_bank(K, L, {}, WIN_LIVE);
    check(bst.bloom_tier == 3, "K8 test bank uses bloom_tier == 3");

    const auto& d1 = oracle.host_D1();
    const auto& le2_v = oracle.host_le2_vals();
    const auto& le2_m = oracle.host_le2_meta();

    // Pick Q = d1[a] * d1[b] strictly in D3_tree (not in le2)
    uint64_t Q = 0ULL;
    for (size_t i = d1.size() / 2; i < d1.size() && Q == 0ULL; ++i) {
        for (size_t j = i + 1; j < d1.size() && Q == 0ULL; ++j) {
            uint64_t cand = 0ULL;
            if (!mul_le_limit(d1[i].val, d1[j].val, 1ULL << 32, cand)) continue;
            uint32_t dm = kMetaNone;
            if (!oracle.debug_check_le2(cand, dm) && oracle.debug_check_d3_bloom(cand)) {
                Q = cand;
            }
        }
    }
    // Pick M in D2 (~15-24 bits)
    uint64_t M = 0ULL;
    for (size_t i = le2_v.size() / 2; i < le2_v.size(); ++i) {
        if (meta_tier(le2_m[i]) == 2U && le2_v[i] > 10000ULL && le2_v[i] < (1ULL << 24)) {
            uint64_t prod = 0ULL;
            if (Q > 0ULL && mul_le_limit(Q, le2_v[i], L - 1000000ULL, prod)) {
                M = le2_v[i];
                break;
            }
        }
    }
    // Pick R in D1
    uint64_t R = d1.size() > 10 ? d1[10].val : d1[0].val;
    check(Q > 0ULL && M > 0ULL && R > 0ULL, "Found valid (Q in D3, M in D2, R in D1) tuple");

    uint64_t T = Q * M + R;
    QueryStats qst{};
    auto cands = oracle.query_target(T, 9, &qst);
    bool found_k8 = false;
    bool all_valid = true;
    for (const auto& c : cands) {
        if (!verify_new_vals_constructs(K, L, T, c.new_vals)) all_valid = false;
        if (c.kernel_id == KERN_D3_D2_D1) found_k8 = true;
    }
    check(!cands.empty(), "K8 returned verified candidate(s) for T = D3*D2 + D1");
    check(found_k8, "K8 hit attributed to KERN_D3_D2_D1");
    check(all_valid, "All K8 candidates verified exact & ceiling-safe");
    if (!cands.empty()) {
        check(cands[0].window_kind == WIN_LIVE, "K8 candidate preserves window_kind == WIN_LIVE");
        std::cout << "  -> K8 found T=" << T << " in " << static_cast<int>(cands[0].net_ops)
                  << " ops (r_src=" << static_cast<int>(cands[0].r_src) << ")\n";
    }
}

// Test 4 (Upgrade 2B): Kernel 9 ((D2 +- D2) * D1 +- D1) exact discovery
void test_upgrade2b_k9_d2_add_d2_d1() {
    std::cout << "[Test 4] Upgrade 2B: K9 ((D2 +- D2) * D1 +- D1) exact discovery...\n";
    OracleConfig cfg{};
    cfg.bloom_mb = 512;
    cfg.enable_kernel1 = false;
    cfg.enable_kernel2 = false;
    cfg.enable_kernel3 = false;
    cfg.enable_kernel4 = false;
    cfg.enable_kernel5 = false;
    cfg.enable_ediv_k5 = false;
    cfg.enable_kernel6 = false;
    cfg.enable_kernel7 = false;
    cfg.enable_kernel8 = false;
    cfg.enable_kernel9 = true;
    cfg.enable_kernel10 = false;
    cfg.enable_async_pollard = false;
    GpuBilinearOracle oracle(cfg);

    std::vector<uint64_t> K = {3, 7, 13, 29, 59, 127, 257};
    const uint64_t L = (1ULL << 58) - 1ULL;
    oracle.build_bank(K, L, {}, WIN_BAND);

    const auto& d1 = oracle.host_D1();
    const auto& le2_v = oracle.host_le2_vals();
    const auto& le2_m = oracle.host_le2_meta();

    // Pick two distinct D2 values A, B
    uint64_t A = 0ULL, B = 0ULL;
    for (size_t i = le2_v.size() / 3; i < le2_v.size(); ++i) {
        if (meta_tier(le2_m[i]) != 2U) continue;
        if (A == 0ULL && le2_v[i] > 5000ULL) { A = le2_v[i]; continue; }
        if (A > 0ULL && le2_v[i] > A + 2000ULL && le2_v[i] < (1ULL << 30)) { B = le2_v[i]; break; }
    }
    // Pick m, r in D1 (m >= 2)
    uint64_t m = 0ULL, r = 0ULL;
    for (const auto& e : d1) {
        if (m == 0ULL && e.val >= 100ULL && e.val < 50000ULL) { m = e.val; continue; }
        if (m > 0ULL && e.val != m && e.val >= 50ULL && e.val < 50000ULL) { r = e.val; break; }
    }
    check(A > 0ULL && B > 0ULL && m >= 2ULL && r > 0ULL, "Found valid (A,B in D2, m,r in D1) tuple");

    uint64_t T = (A + B) * m + r;
    QueryStats qst{};
    auto cands = oracle.query_target(T, 9, &qst);
    bool found_k9 = false;
    bool all_valid = true;
    for (const auto& c : cands) {
        if (!verify_new_vals_constructs(K, L, T, c.new_vals)) all_valid = false;
        if (c.kernel_id == KERN_D2_ADD_D2_D1) found_k9 = true;
    }
    check(qst.k9_peels_found > 0, "K9A GPU FastDiv64 peel finder found exact (Q,m,r) peel(s)");
    check(!cands.empty(), "K9B found verified candidate(s) for T = (D2+D2)*D1 + D1");
    check(found_k9, "K9 hit attributed to KERN_D2_ADD_D2_D1");
    check(all_valid, "All K9 candidates verified exact & ceiling-safe");
    if (!cands.empty()) {
        std::cout << "  -> K9 found T=" << T << " in " << static_cast<int>(cands[0].net_ops)
                  << " ops (peels=" << qst.k9_peels_found << ")\n";
    }
}

// Test 5 (Upgrade 3): Kernel 10 (Exact-Division Target Scaling T' = T * b with b in K U D1)
void test_upgrade3_k10_exact_div_scale() {
    std::cout << "[Test 5] Upgrade 3: K10 (Exact-Div Target Scaling T' = T * b, b in D1)...\n";
    OracleConfig cfg{};
    cfg.bloom_mb = 512;
    cfg.enable_kernel1 = false;
    cfg.enable_kernel2 = false;
    cfg.enable_kernel3 = false;
    cfg.enable_kernel4 = false;
    cfg.enable_kernel5 = false;
    cfg.enable_ediv_k5 = false;
    cfg.enable_kernel6 = false;
    cfg.enable_kernel7 = false;
    cfg.enable_kernel8 = false;
    cfg.enable_kernel9 = false;
    cfg.enable_kernel10 = true;
    cfg.enable_async_pollard = false;
    GpuBilinearOracle oracle(cfg);

    std::vector<uint64_t> K = {3, 7, 17, 41, 97, 239, 577};
    const uint64_t L = (1ULL << 58) - 1ULL;
    oracle.build_bank(K, L, {}, WIN_LIVE);

    const auto& d1 = oracle.host_D1();
    const auto& le2_v = oracle.host_le2_vals();
    const auto& le2_m = oracle.host_le2_meta();

    // Pick a small divisor b in D1 (NOT in K!) so K10 must use D1 divisor scaling
    uint64_t b = 0ULL;
    for (const auto& e : d1) {
        if (e.val >= 4ULL && e.val <= 64ULL) { b = e.val; break; }
    }
    // Find A, B in D2 and C in le2 such that (A * B + C) is divisible by b and T = (A*B + C)/b is NOT in le2
    uint64_t T = 0ULL;
    for (size_t i = le2_v.size() / 2; i < le2_v.size() && T == 0ULL; ++i) {
        if (meta_tier(le2_m[i]) != 2U || le2_v[i] < 10000ULL || le2_v[i] > (1ULL << 26)) continue;
        uint64_t A = le2_v[i];
        for (size_t j = i + 1; j < std::min(le2_v.size(), i + 15) && T == 0ULL; ++j) {
            if (meta_tier(le2_m[j]) != 2U) continue;
            uint64_t B = le2_v[j];
            uint64_t P = 0ULL;
            if (!mul_le_limit(A, B, L - 1000000ULL, P)) continue;
            for (size_t c = 0; c < std::min<size_t>(200, le2_v.size()); ++c) {
                uint64_t Tp = P + le2_v[c];
                if (Tp <= L && (Tp % b) == 0ULL) {
                    uint64_t cand_T = Tp / b;
                    uint32_t dm = kMetaNone;
                    if (cand_T > 100000ULL && !oracle.debug_check_le2(cand_T, dm)) {
                        T = cand_T;
                        break;
                    }
                }
            }
        }
    }
    check(b >= 4ULL && T > 0ULL, "Constructed exact-div target T = (A*B + C) / b with b in D1");

    QueryStats qst{};
    auto cands = oracle.query_target(T, 9, &qst);
    bool found_k10 = false;
    bool all_valid = true;
    for (const auto& c : cands) {
        if (!verify_new_vals_constructs(K, L, T, c.new_vals)) all_valid = false;
        if (c.kernel_id == KERN_EXACT_DIV_SCALE && c.used_exact_div_scale) found_k10 = true;
    }
    check(qst.k10_div_goals > 0, "K10 generated exact-div goals T' = T * b");
    check(!cands.empty(), "K10 returned verified candidate(s) for T = (A*B + C) / b");
    check(found_k10, "K10 hit attributed to KERN_EXACT_DIV_SCALE with used_exact_div_scale==true");
    check(all_valid, "All K10 candidates verified exact & ceiling-safe");
    if (!cands.empty()) {
        std::cout << "  -> K10 found T=" << T << " (b=" << b << ") in "
                  << static_cast<int>(cands[0].net_ops) << " ops (goals=" << qst.k10_div_goals << ")\n";
    }
}

// Test 6 (Upgrade 4): Soft-Reg-Cap Beam/Priority Topological Re-Scheduler & Cheap-Node Remat
void test_upgrade4_soft_reg_cap_rescheduler() {
    std::cout << "[Test 6] Upgrade 4: Soft-Reg-Cap Beam/Topo Re-Scheduler & Cheap-Node Remat...\n";

    // Build an SSA DAG on R = 8 registers whose naive order has peak_live = 11 (R + 3, analogous to 51 on R=48),
    // yet re-schedules cleanly to peak_live <= 8 with 0 extra ops!
    santa2026::Puzzle puz;
    puz.id = "unit_soft_topo";
    puz.registers = 8;
    puz.starting_values = {2, 3};  // S = 2: node 0=2, node 1=3
    puz.value_limit = 1000000000LL;

    // 7 independent leaf chains produced early (naive breadth-first order forces peak_live = 10..11),
    // then summed sequentially at the end. Depth-first topo schedule needs only peak <= 5!
    std::vector<SsaOp> seq;
    // Create 7 intermediate values x0..x6 from starts (0,1)
    // x0=5, x1=6, x2=4, x3=9, x4=8, x5=7, x6=10
    seq.push_back(SsaOp{'+', 0, 1, 5});   // id 2
    seq.push_back(SsaOp{'*', 0, 1, 6});   // id 3
    seq.push_back(SsaOp{'+', 0, 0, 4});   // id 4
    seq.push_back(SsaOp{'*', 1, 1, 9});   // id 5
    seq.push_back(SsaOp{'+', 2, 1, 8});   // id 6 (uses id 2)
    seq.push_back(SsaOp{'+', 4, 1, 7});   // id 7 (uses id 4)
    seq.push_back(SsaOp{'+', 3, 4, 10});  // id 8 (uses id 3, 4)
    // Produce 10 distinct branch tops y0..y9 that ALL stay live simultaneously in bad order (peak = 11 > R=8):
    seq.push_back(SsaOp{'*', 2, 5, 45});   // id 9
    seq.push_back(SsaOp{'*', 3, 6, 48});   // id 10
    seq.push_back(SsaOp{'*', 4, 7, 28});   // id 11
    seq.push_back(SsaOp{'*', 5, 8, 90});   // id 12
    seq.push_back(SsaOp{'+', 6, 7, 15});   // id 13
    seq.push_back(SsaOp{'+', 7, 8, 17});   // id 14
    seq.push_back(SsaOp{'*', 6, 8, 80});   // id 15
    seq.push_back(SsaOp{'*', 2, 7, 35});   // id 16
    seq.push_back(SsaOp{'*', 3, 7, 42});   // id 17
    seq.push_back(SsaOp{'*', 4, 8, 40});   // id 18
    // Now reduce y0..y9 sequentially into one final target (naive order has peak >= 11, topo/beam <= 7!):
    seq.push_back(SsaOp{'+', 9, 10, 93});      // id 19
    seq.push_back(SsaOp{'+', 19, 11, 121});    // id 20
    seq.push_back(SsaOp{'+', 20, 12, 211});    // id 21
    seq.push_back(SsaOp{'+', 21, 13, 226});    // id 22
    seq.push_back(SsaOp{'+', 22, 14, 243});    // id 23
    seq.push_back(SsaOp{'+', 23, 15, 323});    // id 24
    seq.push_back(SsaOp{'+', 24, 16, 358});    // id 25
    seq.push_back(SsaOp{'+', 25, 17, 400});    // id 26
    seq.push_back(SsaOp{'+', 26, 18, 440});    // id 27 = target!
    puz.targets = {440};

    auto lv = compute_ssa_liveness(2, 8, seq);
    check(lv.peak > 8 && lv.peak <= 14, "Naive SSA schedule violates R=8 within soft_cap=14");

    SoftRegCapConfig scfg{};
    scfg.enable = true;
    scfg.soft_cap = 14;
    scfg.beam_width = 16;
    scfg.allow_reg_sched_fallback = false;

    std::vector<santa2026::Instruction> out_prog;
    int out_pk = 999, out_remats = 0;
    SoftRegCapResult sres{};
    bool ok = try_soft_reg_cap_reschedule(
        puz, seq, lv.peak, 0, static_cast<int>(seq.size()), 42ULL,
        scfg, out_prog, out_pk, out_remats, &sres);
    check(ok, "try_soft_reg_cap_reschedule rescued soft-cap DAG to peak <= R");
    check(sres.attempted && sres.succeeded && sres.rescue_kind == 1,
          "Rescued via Stage 4A 0-remat Topo/Beam Re-Scheduler (rescue_kind == 1)");
    check(out_remats == 0 && out_prog.size() <= seq.size(), "0 extra ops added by topo re-scheduler");
    if (ok) {
        auto vr = santa2026::verify_program(puz, out_prog, true);
        check(vr.valid && vr.peak_live_regs <= 8, "Re-scheduled program strictly passes verify_program with peak <= 8");
        std::cout << "  -> SoftRegCap Topo/Beam reduced peak_live " << lv.peak
                  << " -> " << vr.peak_live_regs << " (R=8) with " << out_remats << " remats\n";
    }
}

// Test 7a: BM v4-Lean mode config & end-to-end enforcement (Soft-Reg-Cap <= 54 ON; Windowed D3 & K8/K9/K10 OFF)
void test_lean_mode_config() {
    std::cout << "[Test 7a] BM v4-Lean mode config + runtime enforcement...\n";
    OracleConfig lcfg{};
    SolverOptions lopts{};
    apply_lean_mode(lcfg, lopts);

    check(!lopts.enable_windowed_d3, "Lean mode disables Windowed D3");
    check(!lcfg.enable_kernel8, "Lean mode disables K8");
    check(!lcfg.enable_kernel9, "Lean mode disables K9");
    check(!lcfg.enable_kernel10, "Lean mode disables K10");
    check(lopts.enable_soft_reg_cap && lopts.soft_reg_cap <= 54 && lopts.soft_reg_cap >= 48,
          "Lean mode keeps Soft-Reg-Cap <= 54 ON");
    check(lcfg.enable_d3_bloom && lcfg.enable_kernel1 && lcfg.enable_kernel2 &&
          lcfg.enable_kernel3 && lcfg.enable_kernel4 && lcfg.enable_kernel5 &&
          lcfg.enable_kernel6 && lcfg.enable_kernel7,
          "Lean mode preserves full Bloom + proven K0..K7");

    lcfg.bloom_mb = 512;
    lcfg.enable_async_pollard = false;
    GpuBilinearOracle lean_oracle(lcfg);

    santa2026::Puzzle puz;
    puz.id = "unit_lean_e2e";
    puz.registers = 48;
    puz.starting_values = {3, 7, 13};
    puz.value_limit = (1LL << 42);
    puz.targets = {123456789LL, 987654321LL, 1048576123LL, 2147483647LL};

    lopts.seconds_per_puzzle = 2.0;
    lopts.cold_restarts = 1;
    lopts.enable_warm_start = true;
    lopts.enable_cold_start = true;

    auto rep = solve_puzzle_bilinear_mitm(puz, {}, lean_oracle, lopts);
    check(rep.verified_ok, "Lean mode E2E solver output strictly verified");
    check(rep.windowed_d3_builds == 0, "Lean mode executes ZERO Windowed D3 builds");
    check(rep.total_k8_ms == 0.0 && rep.total_k9_ms == 0.0 && rep.total_k10_ms == 0.0,
          "Lean mode spends ZERO ms in K8/K9/K10");
}

// Test 7: End-to-end solve_puzzle_bilinear_mitm on synthetic 40-bit puzzle (Warm + Cold)
void test_end_to_end_solver(GpuBilinearOracle& oracle) {
    std::cout << "[Test 7] End-to-end solve_puzzle_bilinear_mitm verification...\n";
    santa2026::Puzzle puz;
    puz.id = "unit_e2e_v4";
    puz.registers = 48;
    puz.starting_values = {3, 7, 13};
    puz.value_limit = (1LL << 44);
    puz.targets = {
        123456789LL,
        987654321LL,
        1048576123LL,
        2147483647LL,
        34359738367LL,
        549755813881LL
    };

    SolverOptions opts{};
    opts.seconds_per_puzzle = 4.0;
    opts.cold_restarts = 2;
    opts.enable_warm_start = true;
    opts.enable_cold_start = true;
    opts.enable_windowed_d3 = true;
    opts.enable_soft_reg_cap = true;

    auto rep = solve_puzzle_bilinear_mitm(puz, {}, oracle, opts);
    check(rep.verified_ok, "End-to-end v4 solver output strictly verified");
    check(rep.final_peak_regs <= puz.registers, "End-to-end v4 final peak_regs <= 48");
    check(rep.final_len > 0 && rep.final_len < 120, "End-to-end v4 produced compact program");
    std::cout << "  -> End-to-end v4 solved 6x40b targets in " << rep.final_len
              << " ops (pk=" << rep.final_peak_regs << ", mode=" << rep.winning_mode << ")\n";
}

// Helper: build a valid Program from starting values K and ordered new_vals (strictly verified via verify_program)
bool build_program_from_new_vals(
    const santa2026::Puzzle& puz,
    const std::vector<uint64_t>& new_vals,
    std::vector<santa2026::Instruction>& out_prog) {
    out_prog.clear();
    const uint64_t L = static_cast<uint64_t>(puz.value_limit);
    std::vector<uint64_t> regs(static_cast<size_t>(puz.registers), 0ULL);
    int used = static_cast<int>(puz.starting_values.size());
    for (int i = 0; i < used; ++i) regs[i] = static_cast<uint64_t>(puz.starting_values[i]);

    for (uint64_t v : new_vals) {
        bool already = false;
        for (int i = 0; i < used; ++i) {
            if (regs[i] == v) { already = true; break; }
        }
        if (already) continue;
        if (used >= puz.registers) return false;
        bool found = false;
        for (int a = 0; a < used && !found; ++a) {
            for (int b = 0; b < used && !found; ++b) {
                uint64_t va = regs[a], vb = regs[b];
                if (va + vb == v && va <= L - vb) {
                    out_prog.push_back(santa2026::Instruction{'+', a, b, used});
                    regs[used++] = v;
                    found = true;
                } else if (va > vb && va - vb == v) {
                    out_prog.push_back(santa2026::Instruction{'-', a, b, used});
                    regs[used++] = v;
                    found = true;
                } else {
                    uint64_t p = 0ULL;
                    if (mul_le_limit(va, vb, L, p) && p == v) {
                        out_prog.push_back(santa2026::Instruction{'*', a, b, used});
                        regs[used++] = v;
                        found = true;
                    } else if (vb > 0ULL && (va % vb) == 0ULL && (va / vb) == v) {
                        out_prog.push_back(santa2026::Instruction{'/', a, b, used});
                        regs[used++] = v;
                        found = true;
                    }
                }
            }
        }
        if (!found) return false;
    }
    return true;
}

// Test 8 (v5 Upgrade 1): Dense-K5 (12M chunked streamed D2*D2 +- D1 + 2M wings) on 60-bit target, 0 false hits
void test_v5_upgrade1_dense_k5() {
    std::cout << "[Test 8] v5 Upgrade 1: Dense-K5 60-bit (D2 * D2 +- D1) streamed discovery...\n";
    OracleConfig cfg{};
    cfg.bloom_mb = 512;
    cfg.max_le2 = 16384;  // Force D2 subsampling like a real warm DAG so M is strictly outside sorted_le2
    cfg.enable_kernel1 = false;
    cfg.enable_kernel2 = false;
    cfg.enable_kernel3 = false;
    cfg.enable_kernel4 = false;
    cfg.enable_kernel5 = true;
    cfg.enable_k5_peels = false;
    cfg.k5_d2_samples = 12582912;
    cfg.k5_wing_samples = 2097152;
    cfg.enable_ediv_k5 = false;
    cfg.enable_kernel6 = false;
    cfg.enable_kernel7 = false;
    cfg.enable_kernel8 = false;
    cfg.enable_kernel9 = false;
    cfg.enable_kernel10 = false;
    cfg.enable_async_pollard = false;
    GpuBilinearOracle oracle(cfg);

    // 20 primes so |D1| ~ 750, |D2| ~ 60k >> max_le2=16384 (forced subsampling), densely covering 28..31b -> D2*D2 hits 59-60b!
    std::vector<uint64_t> K = {
        17, 37, 79, 131, 211, 317, 463, 641, 883, 1151,
        1487, 1877, 2333, 2851, 3461, 4127, 4877, 5693, 6571, 7507
    };
    const uint64_t L = (1ULL << 60) - 1ULL;
    oracle.build_bank(K, L, {}, WIN_FULL);

    const auto& d1 = oracle.host_D1();
    const auto& le2_v = oracle.host_le2_vals();
    const auto& le2_m = oracle.host_le2_meta();

    // Pick Q strictly in le2 (tier 2, 28..31 bits)
    uint64_t Q = 0ULL;
    for (size_t i = le2_v.size(); i > 0; --i) {
        size_t idx = i - 1;
        if (meta_tier(le2_m[idx]) == 2U && le2_v[idx] >= (1ULL << 28) && le2_v[idx] <= (1ULL << 31)) {
            Q = le2_v[idx];
            break;
        }
    }
    // Pick M = u * k (u in D1, k in K, 27..32 bits) NOT in le2_ht with Q*M in [2^58, L - 1e8],
    // so ONLY Dense-K5 streaming can find it!
    uint64_t M = 0ULL;
    for (size_t di = d1.size(); di > 0 && M == 0ULL; --di) {
        uint64_t u = d1[di - 1].val;
        for (uint64_t k : K) {
            uint64_t cand_m = 0ULL;
            if (!mul_le_limit(u, k, (1ULL << 32), cand_m)) continue;
            if (cand_m < (1ULL << 27)) continue;
            uint64_t prod = 0ULL;
            if (Q == 0ULL || !mul_le_limit(Q, cand_m, L - 100000000ULL, prod)) continue;
            if (prod < (1ULL << 58)) continue;
            uint32_t dm = kMetaNone;
            if (!oracle.debug_check_le2(cand_m, dm)) {
                M = cand_m;
                break;
            }
        }
    }
    // Pick R in D1
    uint64_t R = 0ULL;
    for (const auto& e : d1) {
        if (e.val >= 1000ULL && e.val <= 1000000ULL) { R = e.val; break; }
    }
    check(Q >= (1ULL << 28) && M >= (1ULL << 27) && R > 0ULL,
          "Constructed 60-bit D2*D2 + D1 tuple with M strictly outside sorted_le2");

    uint64_t T = Q * M + R;
    check(T >= (1ULL << 58) && T <= L, "Dense-K5 synthetic target is 59-60 bits and <= value_limit");

    QueryStats qst{};
    auto cands = oracle.query_target(T, 9, &qst);
    bool found_stream = false;
    bool all_valid = true;
    for (const auto& c : cands) {
        if (!verify_new_vals_constructs(K, L, T, c.new_vals)) all_valid = false;
        if (c.kernel_id == KERN_D2_MULT && c.k5_subkind == K5_SUB_STREAM) found_stream = true;
    }
    check(!cands.empty(), "Dense-K5 returned verified candidate(s) for 60-bit D2*D2 + D1");
    check(found_stream && qst.k5_stream_hits > 0, "Dense-K5 hit strictly attributed to K5_SUB_STREAM");
    check(all_valid, "Dense-K5 produced ZERO false hits (all candidates exact & ceiling-safe)");
    if (!cands.empty()) {
        std::cout << "  -> Dense-K5 solved 60b T=" << T << " in " << static_cast<int>(cands[0].net_ops)
                  << " ops (k5_stream_hits=" << qst.k5_stream_hits << ")\n";
    }
}

// Test 9 (v5 Upgrade 2): Exact-Div K5 Dual T = (D2 * D2 +- D1) / k (k in K) + strict verify_program
void test_v5_upgrade2_ediv_k5() {
    std::cout << "[Test 9] v5 Upgrade 2: Exact-Div K5 Dual T = (D2*D2 +- D1) / k...\n";
    OracleConfig cfg{};
    cfg.bloom_mb = 512;
    cfg.enable_kernel1 = false;
    cfg.enable_kernel2 = false;
    cfg.enable_kernel3 = false;
    cfg.enable_kernel4 = false;
    cfg.enable_kernel5 = true;
    cfg.enable_k5_peels = false;
    cfg.enable_ediv_k5 = true;
    cfg.ediv_k5_k = 8;
    cfg.ediv_k5_samples = 1048576;
    cfg.enable_kernel6 = false;
    cfg.enable_kernel7 = false;
    cfg.enable_kernel8 = false;
    cfg.enable_kernel9 = false;
    cfg.enable_kernel10 = false;
    cfg.enable_async_pollard = false;
    GpuBilinearOracle oracle(cfg);

    std::vector<uint64_t> K = {7, 13, 29, 61, 131, 281, 599, 1277};
    const uint64_t L = (1ULL << 58) - 1ULL;
    oracle.build_bank(K, L, {}, WIN_FULL);

    const auto& d1 = oracle.host_D1();
    const auto& le2_v = oracle.host_le2_vals();
    const auto& le2_m = oracle.host_le2_meta();

    const uint64_t k_div = 7ULL;
    uint64_t T = 0ULL;
    for (size_t i = le2_v.size() / 2; i < le2_v.size() && T == 0ULL; ++i) {
        if (meta_tier(le2_m[i]) != 2U || le2_v[i] < (1ULL << 18) || le2_v[i] > (1ULL << 25)) continue;
        uint64_t Q = le2_v[i];
        for (size_t j = i + 1; j < std::min(le2_v.size(), i + 40) && T == 0ULL; ++j) {
            if (meta_tier(le2_m[j]) != 2U || le2_v[j] < (1ULL << 18) || le2_v[j] > (1ULL << 25)) continue;
            uint64_t M = le2_v[j];
            uint64_t P = 0ULL;
            if (!mul_le_limit(Q, M, L - 10000000ULL, P)) continue;
            for (size_t ri = 0; ri < std::min<size_t>(200, d1.size()); ++ri) {
                uint64_t R = d1[ri].val;
                uint64_t Tp = P + R;
                if (Tp <= L && (Tp % k_div) == 0ULL) {
                    uint64_t cand_T = Tp / k_div;
                    uint32_t dm = kMetaNone;
                    if (cand_T >= (1ULL << 32) && !oracle.debug_check_le2(cand_T, dm)) {
                        T = cand_T;
                        break;
                    }
                }
            }
        }
    }
    check(T >= (1ULL << 32), "Constructed exact-div K5 target T = (D2*D2 + D1) / k");

    QueryStats qst{};
    auto cands = oracle.query_target(T, 9, &qst);
    bool found_ediv = false;
    bool all_valid = true;
    const VerifiedBilinearCandidate* ediv_cand = nullptr;
    for (const auto& c : cands) {
        if (!verify_new_vals_constructs(K, L, T, c.new_vals)) all_valid = false;
        if (c.kernel_id == KERN_D2_MULT && c.k5_subkind == K5_SUB_EDIV && c.used_exact_div_scale) {
            found_ediv = true;
            if (!ediv_cand || c.net_ops < ediv_cand->net_ops) ediv_cand = &c;
        }
    }
    check(qst.ediv_k5_goals > 0, "Exact-Div K5 generated T*k goals");
    check(found_ediv && qst.ediv_k5_hits > 0, "Exact-Div K5 hit attributed to K5_SUB_EDIV + used_exact_div_scale");
    check(all_valid, "All Exact-Div K5 candidates verified exact & ceiling-safe");

    if (ediv_cand != nullptr) {
        santa2026::Puzzle puz;
        puz.id = "unit_v5_ediv_k5";
        puz.registers = 48;
        puz.value_limit = static_cast<int64_t>(L);
        for (uint64_t kv : K) puz.starting_values.push_back(static_cast<int64_t>(kv));
        puz.targets = {static_cast<int64_t>(T)};
        std::vector<santa2026::Instruction> prog;
        bool built = build_program_from_new_vals(puz, ediv_cand->new_vals, prog);
        check(built, "Built concrete Instruction program from Exact-Div K5 candidate");
        if (built) {
            auto vr = santa2026::verify_program(puz, prog, true);
            check(vr.valid && vr.peak_live_regs <= 48,
                  "Exact-Div K5 program strictly passes verify_program (peak <= 48)");
            std::cout << "  -> Exact-Div K5 solved T=" << T << " in " << prog.size()
                      << " ops (goals=" << qst.ediv_k5_goals << ", hits=" << qst.ediv_k5_hits << ")\n";
        }
    }
}

// Test 10 (v5 Upgrade 3): GPU Pass C3 (cub::DeviceRadixSort 2-target & 3-target hub collision + joint splice)
void test_v5_upgrade3_gpu_pass_c3() {
    std::cout << "[Test 10] v5 Upgrade 3: GPU Pass C3 (cub::DeviceRadixSort 2t/3t collision + joint splice)...\n";
    OracleConfig cfg{};
    cfg.bloom_mb = 512;
    cfg.enable_kernel2 = false;
    cfg.enable_kernel3 = false;
    cfg.enable_kernel4 = false;
    cfg.enable_kernel5 = false;
    cfg.enable_ediv_k5 = false;
    cfg.enable_kernel6 = false;
    cfg.enable_kernel7 = false;
    cfg.enable_kernel8 = false;
    cfg.enable_kernel9 = false;
    cfg.enable_kernel10 = false;
    cfg.enable_async_pollard = false;
    GpuBilinearOracle oracle(cfg);

    // 9 starting values: K_bb = S (all locked in backbone)
    std::vector<uint64_t> K = {3, 7, 13, 29, 59, 127, 257, 521, 1031};
    const uint64_t L = (1ULL << 54) - 1ULL;
    oracle.build_bank(K, L, {}, WIN_FULL);

    // Construct a 4-op shared hub q = (257*127) * (257*59) + 13 = 494,905,170 (~28.9 bits),
    // NOT in K/D1/D2/D3, so Pass A1 (K1..K4) cannot find single-target T_i, while Pass C3 collides q on GPU
    // and synthesizes q via Tier-2 fast_hub_only K1 in 4 ops!
    const uint64_t u = 257ULL * 127ULL;    // 32639 (D1, 1 op)
    const uint64_t v = 257ULL * 59ULL;     // 15163 (D1, 1 op)
    const uint64_t q = u * v + 13ULL;      // 494905170 (4 ops from K)

    // 3 distinct D1 multipliers M0, M1, M2 in [T_i^0.35, T_i^0.65] (17-19 bits for 46-48 bit targets)
    const uint64_t M0 = 1031ULL * 521ULL;  // 537151
    const uint64_t M1 = 1031ULL * 257ULL;  // 264967
    const uint64_t M2 = 1031ULL * 127ULL;  // 130937
    const uint64_t T0 = q * M0 + 3ULL;
    const uint64_t T1 = q * M1 - 7ULL;
    const uint64_t T2 = q * M2 + 29ULL;

    // Part A1: 2-target collision via cub::DeviceRadixSort
    auto cres2 = oracle.collect_c3_bwd_hubs({T0, T1}, {8, 8}, 524288);
    check(cres2.tuples_collected > 0, "C3 2-target collected backward tuples on GPU");
    check(cres2.collided_hubs_2t > 0, "C3 2-target detected collided_hubs_2t > 0");
    bool saw_q_2t = false;
    for (const auto& h : cres2.hubs) {
        if (h.q_val == q && h.n_members == 2) saw_q_2t = true;
    }
    check(saw_q_2t, "C3 2-target radix sort detected exact shared hub q across {T0, T1}");

    // Part A2: 3-target collision via cub::DeviceRadixSort
    auto cres3 = oracle.collect_c3_bwd_hubs({T0, T1, T2}, {8, 8, 8}, 524288);
    check(cres3.tuples_collected > 0, "C3 3-target collected backward tuples on GPU");
    check(cres3.collided_hubs_3t > 0, "C3 3-target detected collided_hubs_3t > 0");
    bool saw_q_3t = false;
    for (const auto& h : cres3.hubs) {
        if (h.q_val == q && h.n_members == 3) saw_q_3t = true;
    }
    check(saw_q_3t, "C3 3-target radix sort detected exact shared hub q across {T0, T1, T2}");

    // Part B: End-to-end Pass C3 joint splice strictly reduces total ops & passes strict verify_program!
    // Build a valid 24-op warm program where each T_i has its own 8-op disjoint chain (q is never computed).
    santa2026::Puzzle puz;
    puz.id = "unit_v5_pass_c3";
    puz.registers = 48;
    puz.value_limit = static_cast<int64_t>(L);
    for (uint64_t kv : K) puz.starting_values.push_back(static_cast<int64_t>(kv));
    puz.targets = {static_cast<int64_t>(T0), static_cast<int64_t>(T1), static_cast<int64_t>(T2)};

    // reg indices for K: 0:3, 1:7, 2:13, 3:29, 4:59, 5:127, 6:257, 7:521, 8:1031
    std::vector<santa2026::Instruction> warm;
    int next_r = 9;
    struct ChainSpec { int c_reg; char r_op; int r_reg; };
    ChainSpec specs[3] = {
        {7, '+', 0},  // T0: M0=1031*521, +3
        {6, '-', 1},  // T1: M1=1031*257, -7
        {5, '+', 3},  // T2: M2=1031*127, +29
    };
    for (int i = 0; i < 3; ++i) {
        int r_m  = next_r++;  warm.push_back({'*', 8, specs[i].c_reg, r_m});   // M_i
        int r_p1 = next_r++;  warm.push_back({'*', r_m, 6, r_p1});             // M_i * 257
        int r_p2 = next_r++;  warm.push_back({'*', r_p1, 5, r_p2});            // M_i * u
        int r_p3 = next_r++;  warm.push_back({'*', r_p2, 6, r_p3});            // M_i * u * 257
        int r_p4 = next_r++;  warm.push_back({'*', r_p3, 4, r_p4});            // M_i * u * v
        int r_w  = next_r++;  warm.push_back({'*', r_m, 2, r_w});              // M_i * 13
        int r_qm = next_r++;  warm.push_back({'+', r_p4, r_w, r_qm});          // q * M_i
        int r_t  = next_r++;  warm.push_back({specs[i].r_op, r_qm, specs[i].r_reg, r_t});  // T_i
    }
    auto vr_init = santa2026::verify_program(puz, warm, true);
    check(vr_init.valid && warm.size() == 24, "Synthetic 3-target Pass C3 warm program is valid (24 ops)");

    SolverOptions opts{};
    opts.seconds_per_puzzle = 4.0;
    opts.enable_warm_start = true;
    opts.enable_cold_start = false;
    opts.enable_windowed_d3 = false;
    opts.enable_soft_reg_cap = true;
    opts.soft_reg_cap = 54;
    opts.enable_pass_c3 = true;
    opts.c3_max_targets = 24;
    opts.c3_samples_per_target = 524288;
    opts.enable_backbone_pass = false;
    opts.enable_joint_2target = false;
    opts.enable_pass_c2 = false;
    opts.enable_pass_e1 = false;
    opts.enable_pass_e2 = false;

    auto rep = solve_puzzle_bilinear_mitm(puz, warm, oracle, opts);
    check(rep.verified_ok, "Pass C3 end-to-end solution strictly verified");
    check(rep.c3_runs >= 1, "Pass C3 executed at least once");
    check(rep.c3_wins >= 1 && rep.c3_ops_saved >= 1,
          "Pass C3 achieved joint splice win(s) strictly reducing total ops");
    check(rep.final_len < rep.init_len && rep.final_len <= 16,
          "Pass C3 strictly reduced total ops (24 -> <= 16)");
    auto vr_fin = santa2026::verify_program(puz, rep.best_program, true);
    check(vr_fin.valid && vr_fin.peak_live_regs <= 48,
          "Pass C3 final program strictly passes verify_program (peak_live <= 48, val <= limit)");
    std::cout << "  -> Pass C3 reduced 3-target program " << rep.init_len << " -> " << rep.final_len
              << " ops (c3_wins=" << rep.c3_wins << ", c3_saved=" << rep.c3_ops_saved
              << ", pk=" << vr_fin.peak_live_regs << ")\n";
}

}  // namespace

int main() {
    int n_gpus = get_cuda_device_count();
    if (n_gpus <= 0) {
        std::cerr << "No CUDA GPU found.\n";
        return 1;
    }

    OracleConfig cfg{};
    cfg.bloom_mb = 2048;
    cfg.enable_async_pollard = false;
    GpuBilinearOracle oracle(cfg);
    std::cout << "Running Bilinear-MITM v5 unit tests on " << oracle.device_info().name
              << " (VRAM=" << oracle.device_info().total_vram_mb
              << " MiB, Bloom=" << oracle.device_info().alloc_bloom_mb << " MiB)\n";

    test_bloom_64bit_and_le2(oracle);
    test_upgrade1_windowed_d3_bloom(oracle);
    test_upgrade2a_k8_d3_d2_d1();
    test_upgrade2b_k9_d2_add_d2_d1();
    test_upgrade3_k10_exact_div_scale();
    test_upgrade4_soft_reg_cap_rescheduler();
    test_lean_mode_config();
    test_end_to_end_solver(oracle);
    test_v5_upgrade1_dense_k5();
    test_v5_upgrade2_ediv_k5();
    test_v5_upgrade3_gpu_pass_c3();

    std::cout << "\n=== Bilinear-MITM v5 Unit Tests: " << g_passed << " passed, " << g_failed << " failed ===\n";
    return (g_failed == 0) ? 0 : 1;
}
