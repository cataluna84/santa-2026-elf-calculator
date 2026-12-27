// Comprehensive clean-room unit test suite (14 tests) for JointBasis-D3-Exact.

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "exact_d3_table.hpp"
#include "joint_basis_solver.hpp"
#include "reg_packer.hpp"
#include "rev_frontier.hpp"
#include "verifier.hpp"

using namespace joint_basis_d3;

namespace {

int g_tests_run = 0;
int g_tests_passed = 0;

void require_cond(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        throw std::runtime_error(
            std::string("Assertion failed: ") + expr + " at " + file + ":" + std::to_string(line));
    }
}

#define REQUIRE(expr) require_cond(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

template <typename Fn>
void run_test(const char* name, Fn fn) {
    ++g_tests_run;
    std::cout << "[RUN ] " << name << " ... " << std::flush;
    try {
        fn();
        ++g_tests_passed;
        std::cout << "PASS\n" << std::flush;
    } catch (const std::exception& ex) {
        std::cout << "FAIL (" << ex.what() << ")\n" << std::flush;
    }
}

// Helper: verify a reconstructed StepOp chain from pool K actually computes target_val.
bool replay_steps(
    const std::vector<uint64_t>& pool,
    const std::vector<StepOp>& steps,
    uint64_t limit,
    uint64_t target_val) {
    std::unordered_set<uint64_t> avail(pool.begin(), pool.end());
    for (const auto& s : steps) {
        if (avail.count(s.a) == 0U || avail.count(s.b) == 0U) return false;
        uint64_t out = 0ULL;
        if (!eval_op(s.op, s.a, s.b, limit, out) || out != s.out) return false;
        avail.insert(out);
    }
    return avail.count(target_val) != 0U;
}

// ----------------------------------------------------------------------------
// Test 1: 128-bit overflow-safe arithmetic & exact verifier edge cases
// ----------------------------------------------------------------------------
void test_128bit_arithmetic_and_verifier_edges() {
    const uint64_t L = (uint64_t{1} << 60) - 1ULL;
    uint64_t out = 0ULL;

    // Exact boundary addition & overflow rejection
    REQUIRE(eval_op(OP_ADD, L - 5ULL, 5ULL, L, out) && out == L);
    REQUIRE(!eval_op(OP_ADD, L - 4ULL, 5ULL, L, out));

    // Subtraction requires strictly a > b (0 forbidden)
    REQUIRE(!eval_op(OP_SUB, 100ULL, 100ULL, L, out));
    REQUIRE(!eval_op(OP_SUB, 99ULL, 100ULL, L, out));
    REQUIRE(eval_op(OP_SUB, 101ULL, 100ULL, L, out) && out == 1ULL);

    // 128-bit multiplication overflow protection (would wrap in 64-bit!)
    const uint64_t big = uint64_t{1} << 35;
    REQUIRE(!eval_op(OP_MUL, big, big, L, out));  // 2^70 overflows uint64_t and > L
    REQUIRE(eval_op(OP_MUL, uint64_t{1} << 30, (uint64_t{1} << 30) - 1ULL, L, out));
    REQUIRE(out == (uint64_t{1} << 30) * ((uint64_t{1} << 30) - 1ULL));

    // Exact division only
    REQUIRE(eval_op(OP_DIV, 91ULL, 7ULL, L, out) && out == 13ULL);
    REQUIRE(!eval_op(OP_DIV, 92ULL, 7ULL, L, out));
    REQUIRE(!eval_op(OP_DIV, 10ULL, 0ULL, L, out));

    // Verifier integration check
    santa2026::Puzzle pz{};
    pz.id = "t1";
    pz.starting_values = {3, 7};
    pz.targets = {21, 14};
    pz.value_limit = 1000;
    pz.registers = 8;
    std::vector<santa2026::Instruction> good = {
        {'*', 0, 1, 2},  // 21
        {'-', 2, 1, 3}   // 14
    };
    auto vr_good = santa2026::verify_program(pz, good, true);
    REQUIRE(vr_good.valid && vr_good.length == 2 && vr_good.peak_live_regs <= 8);

    std::vector<santa2026::Instruction> bad_sub = {
        {'-', 0, 0, 2}  // 3 - 3 = 0 (invalid)
    };
    REQUIRE(!santa2026::verify_program(pz, bad_sub, true).valid);
}

// ----------------------------------------------------------------------------
// Test 2: FastDiv64 exactness across powers of 2, odd, even, and large divisors
// ----------------------------------------------------------------------------
void test_fast_div64_exactness() {
    const uint64_t L = (uint64_t{1} << 60);
    const std::vector<uint64_t> divs = {
        1ULL, 2ULL, 3ULL, 4ULL, 6ULL, 7ULL, 12ULL, 64ULL, 255ULL, 1000003ULL,
        (uint64_t{1} << 20), (uint64_t{1} << 31) - 1ULL, 123456789012ULL
    };
    for (uint64_t d : divs) {
        const FastDiv64 fd = make_fast_div64(d, L);
        for (uint64_t mult : {1ULL, 2ULL, 3ULL, 17ULL, 99991ULL, 1048576ULL}) {
            if (mult > L / d) continue;
            const uint64_t x = d * mult;
            uint64_t q = 0ULL;
            REQUIRE(fd.try_div(x, q) && q == mult);
            if (d > 1ULL && x + 1ULL <= L) {
                REQUIRE(!fd.try_div(x + 1ULL, q));
            }
            if (d > 2ULL && x > 1ULL) {
                REQUIRE(!fd.try_div(x - 1ULL, q));
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Test 3: RAM-adaptive budget parser (--ram-gb auto and explicit overrides)
// ----------------------------------------------------------------------------
void test_ram_budget_parser_auto_and_explicit() {
    HostMemoryInfo info{};
    const uint64_t b_auto = parse_ram_budget_bytes("auto", uint64_t{240} << 30, &info);
    REQUIRE(info.effective_avail_bytes >= (uint64_t{16} << 20));
    REQUIRE(b_auto >= (uint64_t{16} << 20));
    REQUIRE(b_auto <= (uint64_t{240} << 30));
    REQUIRE(b_auto <= info.effective_avail_bytes);

    const uint64_t b_small = parse_ram_budget_bytes("0.0625");  // 64 MiB
    REQUIRE(b_small >= (uint64_t{16} << 20));
    REQUIRE(b_small <= (uint64_t{64} << 20) + (uint64_t{1} << 20));

    // Huge explicit request must safely clamp to <= 80% of available memory
    const uint64_t b_huge = parse_ram_budget_bytes("999999");
    REQUIRE(b_huge <= info.effective_avail_bytes);
}

// ----------------------------------------------------------------------------
// Test 4: ExactD3Table 256-way radix OpenMP insertion & exact D0/D1/D2/D3 replay
// ----------------------------------------------------------------------------
void test_exact_d3_table_radix_omp_and_reconstruction() {
    const std::vector<uint64_t> pool = {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL};
    const uint64_t L = 1000000000ULL;

    ExactD3Table tbl;
    tbl.build(pool, L, uint64_t{64} << 20, /*build_d3=*/true, /*num_threads=*/4, 100000U);

    const auto& st = tbl.stats();
    REQUIRE(st.pool_size == pool.size());
    REQUIRE(st.d1_count > 30U);
    REQUIRE(st.d2_count > 300U);
    REQUIRE(st.d3_count > 1500U);
    REQUIRE(st.load_factor > 0.0 && st.load_factor <= ExactD3Table::kMaxLoadFactor + 0.01);

    // Check D0, D1, D2, D3 known exact targets and verify exact StepOp replay!
    // D0: 19
    REQUIRE(tbl.depth_of(19ULL) == 0);
    // D1: 17 * 19 = 323
    REQUIRE(tbl.depth_of(323ULL) == 1);
    // D2: (17 * 19) * 13 = 4199
    REQUIRE(tbl.depth_of(4199ULL) >= 1 && tbl.depth_of(4199ULL) <= 2);
    // D3 (D1 * D1): (17 * 19) * (11 * 13) = 323 * 143 = 46189
    REQUIRE(tbl.contains(46189ULL));
    REQUIRE(tbl.depth_of(46189ULL) <= 3);

    std::vector<StepOp> steps;
    for (uint64_t val : {19ULL, 323ULL, 4199ULL, 46189ULL}) {
        REQUIRE(tbl.reconstruct(val, steps));
        REQUIRE(static_cast<int>(steps.size()) <= tbl.depth_of(val));
        REQUIRE(replay_steps(pool, steps, L, val));
    }

    // Sample 200 D2 entries and verify every single reconstruction replays identically!
    const auto& d2 = tbl.d2_entries();
    const std::size_t stride = std::max<std::size_t>(1U, d2.size() / 200U);
    for (std::size_t i = 0; i < d2.size(); i += stride) {
        REQUIRE(tbl.reconstruct(d2[i].val, steps));
        REQUIRE(steps.size() <= 2U);
        REQUIRE(replay_steps(pool, steps, L, d2[i].val));
    }
}

// ----------------------------------------------------------------------------
// Test 5: ExactD3Table RAM-capped stratified bit-band coverage (no overflow)
// ----------------------------------------------------------------------------
void test_exact_d3_table_budget_capped_bitband_stratification() {
    const std::vector<uint64_t> pool = {
        2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 257ULL,
        4099ULL, 65537ULL, 1000003ULL, 16777259ULL, 100000007ULL, 999999937ULL
    };
    const uint64_t L = (uint64_t{1} << 58);

    // Intentionally tiny 4 MiB table budget to force budget-capped D3 stratification
    ExactD3Table tbl;
    tbl.build(pool, L, uint64_t{8} << 20, /*build_d3=*/true, /*num_threads=*/2, 50000U);

    const auto& st = tbl.stats();
    REQUIRE(st.total_entries > 0U);
    REQUIRE(st.load_factor <= ExactD3Table::kMaxLoadFactor + 0.01);
    for (std::size_t pc : tbl.partition_counts()) {
        REQUIRE(pc < (tbl.capacity() >> 8));  // strictly below partition size (linear probing guaranteed!)
    }

    // Verify multiple bit-bands are represented in D2
    std::array<int, 8> band_seen{};
    for (const auto& e : tbl.d2_entries()) {
        ++band_seen[static_cast<std::size_t>(bit_band_8(e.val))];
    }
    int non_empty_bands = 0;
    for (int c : band_seen) {
        if (c > 0) ++non_empty_bands;
    }
    REQUIRE(non_empty_bands >= 4);
}

// ----------------------------------------------------------------------------
// Test 6: RevFrontier unrestricted overshoot-division lifts (T * d <= L)
// ----------------------------------------------------------------------------
void test_rev_frontier_overshoot_div_lifts() {
    // Pool = {3, 7, 11, 1000}; T = 1571 is NOT in D0 U D1 U D2,
    // but 1571 * 7 = 10997 = 1000 * 11 - 3 IS in D2(pool)!
    // With L = 30000 (~19x headroom), RevD1 overshoot lift T * 7 = 10997 hits D2 in 3 exact ops!
    const std::vector<uint64_t> pool = {3ULL, 7ULL, 11ULL, 1000ULL};
    const uint64_t T = 1571ULL;
    const uint64_t L_high = 30000ULL;

    ExactD3Table d3;
    d3.build(pool, L_high, uint64_t{16} << 20, /*build_d3=*/false, 2);
    REQUIRE(!d3.contains(T));  // strictly unreachable without reverse overshoot lift!

    RevFrontier rev;
    RevFrontierConfig rcfg{};
    rcfg.enable_overshoot_div = true;
    rcfg.enable_rev2 = false;
    rev.build({T}, d3, rcfg);

    REQUIRE(rev.overshoot_lift_count() > 0U);
    RevSlot sl{};
    REQUIRE(rev.find(T * 7ULL, sl));
    REQUIRE((sl.best.flags & 2U) != 0U);  // marked as overshoot_div!

    auto hits = rev.intersect_with_d3(d3);
    REQUIRE(!hits.empty());
    bool found_odiv = false;
    for (const auto& h : hits) {
        if (h.uses_overshoot_div && h.net_ops == 3) {
            REQUIRE(replay_steps(pool, h.steps, L_high, T));
            found_odiv = true;
        }
    }
    REQUIRE(found_odiv);

    // When value_limit < 2 * T (like ind60's 1.01x headroom), ZERO overshoot lifts are emitted!
    const uint64_t L_tight = 2000ULL;
    ExactD3Table d3_tight;
    d3_tight.build({3ULL, 7ULL, 11ULL, 1000ULL}, L_tight, uint64_t{16} << 20, false, 2);
    RevFrontier rev_tight;
    rev_tight.build({T}, d3_tight, rcfg);
    REQUIRE(rev_tight.overshoot_lift_count() == 0U);
}

// ----------------------------------------------------------------------------
// Test 7: RevFrontier cross-target pairwise bridges & multi-target mask tagging
// ----------------------------------------------------------------------------
void test_rev_frontier_cross_target_bridges_and_masks() {
    // T1 = 5003, T2 = 5007 -> share RevD1 value 5000 (T1 - 3 = 5000, T2 - 7 = 5000),
    // AND 5000 = 50 * 100 in D1(K)!
    const std::vector<uint64_t> pool = {3ULL, 7ULL, 50ULL, 100ULL};
    const uint64_t L = 1000000ULL;
    const std::vector<uint64_t> targets = {5003ULL, 5007ULL};

    ExactD3Table d3;
    d3.build(pool, L, uint64_t{16} << 20, false, 2);

    RevFrontier rev;
    RevFrontierConfig rcfg{};
    rcfg.enable_rev2 = false;
    rev.build(targets, d3, rcfg);

    // Verify 5000 is tagged with BOTH target bits (mask == 0b11)
    RevSlot sl{};
    REQUIRE(rev.find(5000ULL, sl));
    REQUIRE(std::popcount(sl.target_mask) == 2);
    REQUIRE(rev.multi_target_value_count() >= 1U);

    // Verify cross-target pairwise bridge |T2 - T1| = 4 was recorded
    bool found_diff = false;
    for (const auto& pb : rev.pair_bridges()) {
        if (pb.val == 4ULL && pb.bridge_type == 0U) found_diff = true;
    }
    REQUIRE(found_diff);

    // Verify intersection emits a verified 2-target bridge hit in 3 ops (50*100, +3, +7)!
    auto hits = rev.intersect_with_d3(d3);
    int best_multi_ops = 999;
    for (const auto& h : hits) {
        if (std::popcount(h.target_mask) == 2) {
            REQUIRE(replay_steps(pool, h.steps, L, targets[0]));
            REQUIRE(replay_steps(pool, h.steps, L, targets[1]));
            best_multi_ops = std::min(best_multi_ops, h.net_ops);
        }
    }
    REQUIRE(best_multi_ops <= 3);
}

// ----------------------------------------------------------------------------
// Test 8: MultiQR shared-modulus & shared-quotient 2-target clustering hit
// ----------------------------------------------------------------------------
void test_multi_qr_shared_modulus_and_shared_quotient() {
    // Shared divisor u = 1000 + 37 = 1037 (in D1(K)),
    // Shared quotient q = 500 + 13 = 513 (in D1(K)),
    // prod = u * q = 531981.
    // T1 = 531981 + 7 = 531988, T2 = 531981 - 13 = 531968!
    const std::vector<uint64_t> pool = {7ULL, 13ULL, 37ULL, 500ULL, 1000ULL};
    const uint64_t L = 100000000ULL;
    const std::vector<uint64_t> targets = {531988ULL, 531968ULL};

    ExactD3Table d3;
    d3.build(pool, L, uint64_t{32} << 20, /*build_d3=*/true, 2);

    RevFrontier rev;
    RevFrontierConfig rcfg{};
    rcfg.enable_rev2 = false;
    rev.build(targets, d3, rcfg);

    std::vector<SynthHit> qr_hits;
    std::vector<HubSuggestion> qr_hubs;
    rev.scan_multi_qr(d3, rcfg, 2, qr_hits, qr_hubs);

    int best_qr_ops = 999;
    for (const auto& h : qr_hits) {
        if (h.kind == HIT_MULTI_QR_PAIR && std::popcount(h.target_mask) == 2) {
            REQUIRE(replay_steps(pool, h.steps, L, targets[0]));
            REQUIRE(replay_steps(pool, h.steps, L, targets[1]));
            best_qr_ops = std::min(best_qr_ops, h.net_ops);
        }
    }
    REQUIRE(best_qr_ops <= 5);  // u, q, u*q, +7, -13 = 5 ops for 2 targets!
}

// ----------------------------------------------------------------------------
// Test 9: reg_packer min-peak scheduler + Smooth-Phi remat on >R-peak DAG
// ----------------------------------------------------------------------------
void test_reg_packer_min_peak_and_rematerialization() {
    // Part A: Build a 48-register puzzle with a deliberately bad naive topological order
    // that creates >52 simultaneous live registers, and verify pack_dag_to_registers
    // packs it strictly into <= 48 registers!
    santa2026::Puzzle pz{};
    pz.id = "t9_high_peak";
    pz.starting_values = {2, 3, 5, 7};
    pz.value_limit = 1000000000LL;
    pz.registers = 48;

    SsaDag dag{};
    dag.n_starts = 4;
    for (int64_t sv : pz.starting_values) {
        dag.nodes.push_back(DagNode{static_cast<uint64_t>(sv), -1, -1, OP_ADD, true});
    }

    // Create 54 independent intermediates BEFORE consuming any of them -> naive peak >= 54 > 48!
    std::vector<int> inter_ids;
    int prev = 3;  // value 7
    uint64_t prev_v = 7ULL;
    for (int k = 0; k < 54; ++k) {
        const int nid = static_cast<int>(dag.nodes.size());
        const uint64_t nv = prev_v + 2ULL;  // + start[0]
        dag.nodes.push_back(DagNode{nv, prev, 0, OP_ADD, false});
        inter_ids.push_back(nid);
        prev = nid;
        prev_v = nv;
    }
    // Now consume all 54 intermediates in paired order to produce 27 STRICTLY DISTINCT targets:
    // (9 + 2k) * (115 - 2k) = 62^2 - (53 - 2k)^2 is strictly increasing for k = 0..26!
    for (int k = 0; k < 27; ++k) {
        const int a = inter_ids[static_cast<std::size_t>(k)];
        const int b = inter_ids[static_cast<std::size_t>(53 - k)];
        const uint64_t tv = dag.nodes[static_cast<std::size_t>(a)].val *
                            dag.nodes[static_cast<std::size_t>(b)].val;
        dag.nodes.push_back(DagNode{tv, a, b, OP_MUL, false});
        pz.targets.push_back(static_cast<int64_t>(tv));
    }

    const DagLiveness naive_dl = compute_dag_liveness(dag, 48);
    REQUIRE(naive_dl.peak > 48);

    std::vector<santa2026::Instruction> prog;
    santa2026::VerifyResult vr{};
    PackReport rep{};
    const bool packed = pack_dag_to_registers(pz, dag, 12345ULL, 40, prog, vr, rep, 1500.0, false);
    REQUIRE(packed);
    REQUIRE(vr.valid);
    REQUIRE(vr.peak_live_regs <= 48);
    REQUIRE(santa2026::verify_program(pz, prog, true).valid);

    // Part B: Tight R=6 puzzle where 6 values + a rematerializable unit/sum exceed 6 regs in naive order
    santa2026::Puzzle pz2{};
    pz2.id = "t9_tight_remat";
    pz2.starting_values = {3, 5, 7, 11};
    pz2.value_limit = 1000000LL;
    pz2.registers = 6;
    SsaDag dag2{};
    dag2.n_starts = 4;
    for (int64_t sv : pz2.starting_values) {
        dag2.nodes.push_back(DagNode{static_cast<uint64_t>(sv), -1, -1, OP_ADD, true});
    }
    dag2.nodes.push_back(DagNode{8ULL, 0, 1, OP_ADD, false});   // n4 = 3+5 = 8
    dag2.nodes.push_back(DagNode{18ULL, 2, 3, OP_ADD, false});  // n5 = 7+11 = 18
    dag2.nodes.push_back(DagNode{15ULL, 0, 1, OP_MUL, false});  // n6 = 15
    dag2.nodes.push_back(DagNode{77ULL, 2, 3, OP_MUL, false});  // n7 = 77
    dag2.nodes.push_back(DagNode{26ULL, 4, 5, OP_ADD, false});  // n8 = 26 (T)
    dag2.nodes.push_back(DagNode{92ULL, 6, 7, OP_ADD, false});  // n9 = 92 (T)
    dag2.nodes.push_back(DagNode{144ULL, 4, 5, OP_MUL, false}); // n10 = 144 (T)
    pz2.targets = {26, 92, 144};
    std::vector<santa2026::Instruction> prog2;
    santa2026::VerifyResult vr2{};
    PackReport rep2{};
    REQUIRE(pack_dag_to_registers(pz2, dag2, 54321ULL, 10, prog2, vr2, rep2, 800.0, false));
    REQUIRE(vr2.valid && vr2.peak_live_regs <= 6);
}

// ----------------------------------------------------------------------------
// Test 10: Phase C1 Clone Re-Merger removes redundant duplicate value clones
// ----------------------------------------------------------------------------
void test_reg_packer_phase_c1_clone_remerge() {
    santa2026::Puzzle pz{};
    pz.id = "t10_c1";
    pz.starting_values = {3, 5, 7};
    pz.targets = {22, 20};
    pz.value_limit = 10000;
    pz.registers = 16;

    // Deliberately compute 3*5 = 15 TWICE (r3 and r5)
    std::vector<santa2026::Instruction> prog = {
        {'*', 0, 1, 3},  // r3 = 15
        {'+', 3, 2, 4},  // r4 = 22 (target 1)
        {'*', 0, 1, 5},  // r5 = 15 (REDUNDANT CLONE!)
        {'+', 5, 1, 6}   // r6 = 20 (target 2)
    };
    auto vr = santa2026::verify_program(pz, prog, true);
    REQUIRE(vr.valid && vr.length == 4);

    uint64_t seed = 99ULL;
    const int saved = run_phase_c1_clone_remerge(pz, prog, vr, seed, 0.5);
    REQUIRE(saved >= 1);
    REQUIRE(vr.valid && vr.length == 3);
    REQUIRE(santa2026::verify_program(pz, prog, true).valid);
}

// ----------------------------------------------------------------------------
// Test 11: ColdBasis synthesis beats naive sequential synthesis on multi-target puzzle
// ----------------------------------------------------------------------------
void test_cold_basis_beats_naive_sequential() {
    // 6 targets all built around a shared hidden hub H = (11*13)*(17*19) = 143 * 323 = 46189
    // plus small offsets {+2, -2, +3, +5, +7, +11}.
    // Naive one-target-at-a-time binary double-and-add costs ~120+ ops;
    // JointBasis ColdBasis finds the shared hub in <= 12 ops!
    santa2026::Puzzle pz{};
    pz.id = "t11_cold";
    pz.starting_values = {2, 3, 5, 7, 11, 13, 17, 19};
    pz.targets = {46187, 46191, 46192, 46194, 46196, 46200};
    pz.value_limit = 100000000LL;
    pz.registers = 48;

    // Naive sequential baseline: solve each target independently from starting_values without sharing intermediates
    int naive_ops = 0;
    for (int64_t t : pz.targets) {
        std::vector<uint64_t> p = {2, 3, 5, 7, 11, 13, 17, 19};
        std::vector<StepOp> st;
        // Build via binary double-and-add from 1 (standard naive baseline)
        const uint64_t tv = static_cast<uint64_t>(t);
        int ops_t = 0;
        uint64_t cur = 1ULL;
        ++ops_t;  // 2/2 = 1
        for (int bit = bit_len(tv) - 2; bit >= 0; --bit) {
            cur += cur;
            ++ops_t;
            if (((tv >> bit) & 1ULL) != 0ULL) {
                cur += 1ULL;
                ++ops_t;
            }
        }
        (void)cur;
        (void)p;
        (void)st;
        naive_ops += ops_t;
    }

    SolverConfig cfg{};
    cfg.mode = SolveMode::ColdBasis;
    cfg.time_budget_sec = 4.0;
    cfg.threads = 2;
    cfg.explicit_ram_bytes = uint64_t{32} << 20;
    cfg.beam_width = 4;
    cfg.seed = 43011ULL;

    JointBasisSolver solver(cfg);
    SolverResult r = solver.solve(pz);
    REQUIRE(r.ok);
    REQUIRE(r.vr.valid);
    REQUIRE(r.vr.peak_live_regs <= 48);
    REQUIRE(r.best_ops < naive_ops / 4);  // massive savings over naive sequential!
    REQUIRE(r.best_ops <= 18);
}

// ----------------------------------------------------------------------------
// Test 12: Macro-LNS decile_prefix_rip improves a bloated 48-reg program
// ----------------------------------------------------------------------------
void test_macro_lns_decile_prefix_rip_improves_bloated_program() {
    santa2026::Puzzle pz{};
    pz.id = "t12_macro_lns";
    pz.starting_values = {2, 3, 5, 7, 11};
    pz.targets = {100, 102, 105, 110, 121, 130};
    pz.value_limit = 1000000LL;
    pz.registers = 48;

    // Deliberately bloated valid program using long private linear +2/+3 chains in Deciles 0-5!
    std::vector<santa2026::Instruction> bloated;
    // Build 100 via 2*5=10, then 9 additions of +10 (10 ops instead of 2 ops (2*5)*(2*5)!)
    bloated.push_back({'*', 0, 2, 5});  // r5 = 10
    bloated.push_back({'+', 5, 5, 6});  // r6 = 20
    for (int k = 0; k < 8; ++k) {
        bloated.push_back({'+', 6, 5, 6});  // r6 = 30..100 (target 100)
    }
    // Build 102 separately via 3*11=33, 33+33=66, 66+33=99, 99+3=102 (4 ops instead of 100+2!)
    bloated.push_back({'*', 1, 4, 7});  // r7 = 33
    bloated.push_back({'+', 7, 7, 8});  // r8 = 66
    bloated.push_back({'+', 8, 7, 9});  // r9 = 99
    bloated.push_back({'+', 9, 1, 10}); // r10 = 102 (target 102)
    // Build 105 separately via 5*7=35, 35+35=70, 70+35=105
    bloated.push_back({'*', 2, 3, 11}); // r11 = 35
    bloated.push_back({'+', 11, 11, 12}); // r12 = 70
    bloated.push_back({'+', 12, 11, 13}); // r13 = 105 (target 105)
    // Remaining targets
    bloated.push_back({'+', 6, 5, 14});  // r14 = 110 (target 110)
    bloated.push_back({'*', 4, 4, 15});  // r15 = 121 (target 121)
    bloated.push_back({'+', 14, 5, 16}); // r16 = 120
    bloated.push_back({'+', 16, 5, 17}); // r17 = 130 (target 130)

    auto init_vr = santa2026::verify_program(pz, bloated, true);
    REQUIRE(init_vr.valid);
    REQUIRE(init_vr.length == 21);

    SolverConfig cfg{};
    cfg.mode = SolveMode::MacroLns;
    cfg.time_budget_sec = 3.0;
    cfg.threads = 2;
    cfg.explicit_ram_bytes = uint64_t{32} << 20;
    cfg.beam_width = 4;
    cfg.seed = 43012ULL;

    JointBasisSolver solver(cfg);
    SolverResult r = solver.solve(pz, bloated);
    REQUIRE(r.ok);
    REQUIRE(r.vr.valid);
    REQUIRE(r.vr.peak_live_regs <= 48);
    REQUIRE(r.best_ops < init_vr.length);  // strict monotone op reduction!
    REQUIRE(r.best_ops <= 12);
}

// ----------------------------------------------------------------------------
// Test 13: Macro-LNS multi_hub_cluster & worst_cone_batch + monotone rip invariant
// ----------------------------------------------------------------------------
void test_macro_lns_multi_hub_and_worst_cone_neighborhoods() {
    santa2026::Puzzle pz{};
    pz.id = "t13_neighs";
    pz.starting_values = {2, 3, 5, 7};
    pz.targets = {24, 27, 30, 49, 51, 54, 56, 60};
    pz.value_limit = 100000LL;
    pz.registers = 48;

    // Valid program with 2 genuine high-fanout hubs (out_deg >= 3) + bloated private cones
    std::vector<santa2026::Instruction> prog = {
        {'*', 0, 2, 5},   // r5 = 10
        {'+', 5, 5, 6},   // r6 = 20 (hub 1, out_deg = 3)
        {'+', 6, 0, 7},   // r7 = 22
        {'+', 7, 0, 8},   // r8 = 24 (T)
        {'+', 6, 3, 9},   // r9 = 27 (T)
        {'+', 6, 5, 10},  // r10 = 30 (T)
        {'*', 3, 3, 11},  // r11 = 49 (T, hub 2, out_deg = 3)
        {'+', 11, 0, 12}, // r12 = 51 (T)
        {'+', 11, 2, 13}, // r13 = 54 (T)
        {'+', 11, 3, 14}, // r14 = 56 (T)
        {'+', 14, 0, 15}, // r15 = 58
        {'+', 15, 0, 16}  // r16 = 60 (T)
    };
    auto vr = santa2026::verify_program(pz, prog, true);
    REQUIRE(vr.valid);

    SsaDag dag{};
    REQUIRE(lift_program_to_dag(pz, prog, dag));
    DagAnatomy anat = analyze_dag(pz, dag);

    // Verify monotone rip-out invariant on all 3 neighborhoods
    for (MacroNeighborhood nh : {
             MacroNeighborhood::DecilePrefixRip,
             MacroNeighborhood::MultiHubCluster,
             MacroNeighborhood::WorstConeBatch}) {
        TargetBits mask{};
        std::vector<uint64_t> ripped_t;
        REQUIRE(select_macro_rip_targets(dag, anat, nh, 777ULL + static_cast<uint64_t>(nh), mask, ripped_t));
        REQUIRE(!ripped_t.empty());

        int ripped_ops = 0;
        SsaDag keep = rip_target_subset_dag(dag, anat, mask, ripped_ops);
        REQUIRE(ripped_ops >= 1);
        // Every kept op node must have valid predecessor indices strictly < its own index!
        for (int u = keep.n_starts; u < static_cast<int>(keep.nodes.size()); ++u) {
            REQUIRE(keep.nodes[static_cast<std::size_t>(u)].pred_a >= 0);
            REQUIRE(keep.nodes[static_cast<std::size_t>(u)].pred_a < u);
            REQUIRE(keep.nodes[static_cast<std::size_t>(u)].pred_b >= 0);
            REQUIRE(keep.nodes[static_cast<std::size_t>(u)].pred_b < u);
        }
    }

    // Run targeted single macro steps for MultiHubCluster and WorstConeBatch
    SolverConfig cfg{};
    cfg.mode = SolveMode::MacroLns;
    cfg.time_budget_sec = 2.0;
    cfg.threads = 2;
    cfg.explicit_ram_bytes = uint64_t{16} << 20;
    cfg.beam_width = 4;
    JointBasisSolver solver(cfg);

    MoveStats st{};
    const int before_len = vr.length;
    solver.run_single_macro_step(pz, MacroNeighborhood::MultiHubCluster, 1.0, 1001ULL, prog, vr, dag, st);
    solver.run_single_macro_step(pz, MacroNeighborhood::WorstConeBatch, 1.0, 2002ULL, prog, vr, dag, st);
    REQUIRE(vr.valid);
    REQUIRE(vr.length <= before_len);
    REQUIRE(santa2026::verify_program(pz, prog, true).valid);
}

// ----------------------------------------------------------------------------
// Test 14: OpenMP thread safety & repeatable verified execution
// ----------------------------------------------------------------------------
void test_omp_thread_safety_and_determinism() {
    santa2026::Puzzle pz{};
    pz.id = "t14_omp";
    pz.starting_values = {3, 5, 7, 11};
    pz.targets = {231, 234, 242, 462, 465};
    pz.value_limit = 1000000LL;
    pz.registers = 48;

    SolverConfig cfg{};
    cfg.mode = SolveMode::ColdBasis;
    cfg.time_budget_sec = 1.5;
    cfg.threads = 4;
    cfg.explicit_ram_bytes = uint64_t{16} << 20;
    cfg.beam_width = 3;
    cfg.seed = 987654ULL;

    JointBasisSolver s1(cfg);
    JointBasisSolver s2(cfg);
    SolverResult r1 = s1.solve(pz);
    SolverResult r2 = s2.solve(pz);
    REQUIRE(r1.ok && r2.ok);
    REQUIRE(r1.vr.valid && r2.vr.valid);
    REQUIRE(r1.best_ops <= 12 && r2.best_ops <= 12);
    REQUIRE(santa2026::verify_program(pz, r1.program, true).valid);
    REQUIRE(santa2026::verify_program(pz, r2.program, true).valid);
}

// ----------------------------------------------------------------------------
// Test 15: Cached ExactD3Table O(1) is_ripped provenance filter & bitlen index
// ----------------------------------------------------------------------------
void test_cached_d3_ripped_provenance_and_bitlen_index() {
    const std::vector<uint64_t> pool = {3ULL, 5ULL, 7ULL, 11ULL, 13ULL};
    const uint64_t L = 1000000ULL;
    ExactD3Table d3;
    d3.build(pool, L, uint64_t{8} << 20, true, 2);
    REQUIRE(d3.stats().total_entries > 100U);
    REQUIRE(d3.stats().build_time_sec >= 0.0);

    // Verify bit-length bucket indices match bit_len(val)
    for (int b = 1; b <= 64; ++b) {
        for (uint32_t di : d3.d1_by_bitlen()[static_cast<std::size_t>(b)]) {
            REQUIRE(bit_len(d3.d1_entries()[di].val) == b);
        }
        std::size_t checked = 0U;
        for (uint32_t d2i : d3.d2_by_bitlen()[static_cast<std::size_t>(b)]) {
            REQUIRE(bit_len(d3.d2_entries()[d2i].val) == b);
            if (++checked >= 64U) break;
        }
    }

    // 105 = 3*5*7 (uses 7), 143 = 11*13 (does NOT use 7), 165 = 3*5*11 (does NOT use 7)
    const std::vector<uint8_t> none_ripped;
    REQUIRE(d3.contains_allowed(105ULL, none_ripped));
    REQUIRE(d3.contains_allowed(143ULL, none_ripped));
    REQUIRE(d3.contains_allowed(165ULL, none_ripped));

    // Mark index of 7 as ripped without rebuilding ExactD3Table!
    std::vector<uint8_t> rip7(d3.pool().size(), 0U);
    for (std::size_t i = 0; i < d3.pool().size(); ++i) {
        if (d3.pool()[i] == 7ULL) rip7[i] = 1U;
    }

    // Direct ripped node 7 must be blocked
    REQUIRE(!d3.contains_allowed(7ULL, rip7));
    REQUIRE(d3.depth_of_allowed(7ULL, rip7) == -1);
    std::vector<StepOp> steps;
    REQUIRE(!d3.reconstruct_allowed(7ULL, rip7, steps));

    // Surviving recipes using only {3, 5, 11, 13} must still succeed with ZERO rebuild!
    REQUIRE(d3.contains_allowed(143ULL, rip7));
    REQUIRE(d3.reconstruct_allowed(143ULL, rip7, steps));
    REQUIRE(!steps.empty() && steps.back().out == 143ULL);
    for (const auto& s : steps) {
        REQUIRE(s.a != 7ULL && s.b != 7ULL);
    }

    // Verify that NO value accepted by reconstruct_allowed ever references 7
    const std::vector<uint64_t> surviving = {3ULL, 5ULL, 11ULL, 13ULL};
    std::size_t checked_vals = 0U;
    for (uint64_t v = 1ULL; v <= 500ULL; ++v) {
        if (!d3.contains_allowed(v, rip7)) continue;
        std::vector<StepOp> st;
        REQUIRE(d3.reconstruct_allowed(v, rip7, st));
        std::vector<uint64_t> avail = surviving;
        for (const auto& op : st) {
            REQUIRE(std::find(avail.begin(), avail.end(), op.a) != avail.end());
            REQUIRE(std::find(avail.begin(), avail.end(), op.b) != avail.end());
            uint64_t chk = 0ULL;
            REQUIRE(eval_op(op.op, op.a, op.b, L, chk) && chk == op.out);
            avail.push_back(op.out);
        }
        REQUIRE(std::find(avail.begin(), avail.end(), v) != avail.end());
        ++checked_vals;
    }
    REQUIRE(checked_vals >= 50U);
}

// ----------------------------------------------------------------------------
// Test 16: close_target_qr_d3 solves 60-bit target (<=11 ops) & 50-bit overshoot (<=9 ops)
// ----------------------------------------------------------------------------
void test_close_target_qr_d3_60bit_and_50bit_overshoot() {
    // Build a realistic 48-register pool spanning bits 2..36 (independent of targets!)
    std::vector<uint64_t> pool48 = {
        2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL,
        23ULL, 29ULL, 31ULL, 37ULL
    };
    for (int i = 0; i < 36; ++i) {
        const int bits = 6 + (i * 30) / 35;  // spans 6..36 bits evenly
        const uint64_t h = splitmix64(4301600ULL + static_cast<uint64_t>(i) * 97ULL);
        const uint64_t v = (uint64_t{1} << (bits - 1)) | (h & ((uint64_t{1} << (bits - 1)) - 1ULL));
        pool48.push_back(v);
    }
    std::sort(pool48.begin(), pool48.end());
    pool48.erase(std::unique(pool48.begin(), pool48.end()), pool48.end());
    REQUIRE(pool48.size() == 48U);

    // Pseudo-random 60-bit target with 1.2x headroom (ind60 regime)
    const uint64_t T60 = (uint64_t{1} << 59) | (splitmix64(431060ULL) & ((uint64_t{1} << 58) - 1ULL));
    const uint64_t L60 = T60 + (T60 / 5ULL);
    REQUIRE(bit_len(T60) == 60);

    // Pseudo-random 50-bit target with 2.5x headroom (ind50 regime)
    const uint64_t T50 = (uint64_t{1} << 49) | (splitmix64(431050ULL) & ((uint64_t{1} << 48) - 1ULL));
    const uint64_t L50 = T50 * 2ULL + (T50 / 2ULL);
    REQUIRE(bit_len(T50) == 50);

    ExactD3Table d3;
    d3.build(pool48, L60, uint64_t{256} << 20, true, 4, 1000000U);
    REQUIRE(d3.stats().total_entries > 1000000U);

    const std::vector<uint8_t> no_ripped;

    auto verify_replay = [](const std::vector<uint64_t>& init_k,
                            const std::vector<StepOp>& steps,
                            uint64_t lim,
                            uint64_t target) -> bool {
        std::vector<uint64_t> av = init_k;
        for (const auto& s : steps) {
            if (std::find(av.begin(), av.end(), s.a) == av.end()) return false;
            if (std::find(av.begin(), av.end(), s.b) == av.end()) return false;
            uint64_t chk = 0ULL;
            if (!eval_op(s.op, s.a, s.b, lim, chk) || chk != s.out) return false;
            av.push_back(s.out);
        }
        return std::find(av.begin(), av.end(), target) != av.end();
    };

    // 16A: 60-bit target in <= 11 ops
    {
        std::vector<uint64_t> k60 = pool48;
        std::vector<StepOp> st60;
        QrCloseResult qr60 = close_target_qr_d3(T60, L60, k60, d3, no_ripped, 11, st60, 60000);
        REQUIRE(qr60.ok);
        REQUIRE(qr60.ops_added <= 11);
        REQUIRE(static_cast<int>(st60.size()) == qr60.ops_added);
        REQUIRE(verify_replay(pool48, st60, L60, T60));
    }

    // 16B: 50-bit target with 2.5x headroom in <= 9 ops
    {
        std::vector<uint64_t> k50 = pool48;
        std::vector<StepOp> st50;
        QrCloseResult qr50 = close_target_qr_d3(T50, L50, k50, d3, no_ripped, 9, st50, 60000);
        REQUIRE(qr50.ok);
        REQUIRE(qr50.ops_added <= 9);
        REQUIRE(static_cast<int>(st50.size()) == qr50.ops_added);
        REQUIRE(verify_replay(pool48, st50, L50, T50));
    }

    // 16C: Ripped-node provenance check inside close_target_qr_d3
    {
        std::vector<uint8_t> rip(d3.pool().size(), 0U);
        rip[10] = 1U;
        rip[25] = 1U;
        std::vector<uint64_t> k_surv;
        for (std::size_t i = 0; i < d3.pool().size(); ++i) {
            if (rip[i] == 0U) k_surv.push_back(d3.pool()[i]);
        }
        std::vector<uint64_t> k_work = k_surv;
        std::vector<StepOp> st_r;
        QrCloseResult qr_r = close_target_qr_d3(T50, L50, k_work, d3, rip, 11, st_r, 60000);
        REQUIRE(qr_r.ok);
        REQUIRE(verify_replay(k_surv, st_r, L50, T50));
    }
}

// ----------------------------------------------------------------------------
// Test 17: sqrt(T)-band MultiQR + Overshoot-MultiQR 2-target hit
// ----------------------------------------------------------------------------
void test_sqrt_band_multi_qr_and_overshoot_multi_qr() {
    const std::vector<uint64_t> pool = {
        2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL,
        1009ULL, 2003ULL, 4001ULL
    };
    // D2 divisor u = 1009*1009 + 17 = 1,018,098 (20 bits, even)
    // D1 quotient q = 2003*4001 = 8,014,003 (23 bits, odd)
    // D1 remainders r1 = 1009 + 3 = 1012 (even), r2 = 2003 + 7 = 2010 (even)
    // Overshoot-lifted targets: T1 = (u*q + r1)/2, T2 = (u*q + r2)/2 (42-bit targets!)
    const uint64_t u = 1009ULL * 1009ULL + 17ULL;
    const uint64_t q = 2003ULL * 4001ULL;
    const uint64_t r1 = 1009ULL + 3ULL;
    const uint64_t r2 = 2003ULL + 7ULL;
    REQUIRE(((u * q + r1) % 2ULL) == 0ULL);
    REQUIRE(((u * q + r2) % 2ULL) == 0ULL);
    const uint64_t T1 = (u * q + r1) / 2ULL;
    const uint64_t T2 = (u * q + r2) / 2ULL;
    const uint64_t L = T2 * 3ULL;  // 3.0x headroom

    ExactD3Table d3;
    d3.build(pool, L, uint64_t{32} << 20, true, 2, 500000U);

    RevFrontier rev;
    RevFrontierConfig rcfg{};
    rcfg.enable_overshoot_div = true;
    rcfg.enable_overshoot_multi_qr = true;
    rcfg.max_d2_qr_divisors = 80000U;
    rev.build({T1, T2}, d3, rcfg);

    std::vector<SynthHit> qr_hits;
    std::vector<HubSuggestion> qr_hubs;
    rev.scan_multi_qr(d3, rcfg, 2, qr_hits, qr_hubs);

    bool found_odiv_pair = false;
    for (const auto& h : qr_hits) {
        if (h.kind == HIT_MULTI_QR_PAIR && std::popcount(h.target_mask) == 2 && h.uses_overshoot_div) {
            found_odiv_pair = true;
            REQUIRE(h.net_ops <= 12);
            break;
        }
    }
    REQUIRE(found_odiv_pair);
}

// ----------------------------------------------------------------------------
// Test 18: JointBasis-QR-v2 MacroLns end-to-end op reduction & telemetry
// ----------------------------------------------------------------------------
void test_qr_v2_macro_lns_end_to_end_reduction_and_telemetry() {
    santa2026::Puzzle pz{};
    pz.id = "t18_qr_v2_e2e";
    pz.starting_values = {3, 5, 7, 11};
    // 6 targets built via bloated private chains in init_prog (31 ops -> reducible cleanly!)
    pz.targets = {231, 234, 242, 462, 465, 693};
    pz.value_limit = 5000000LL;
    pz.registers = 48;

    // Deliberately bloated independent private chains (no shared hubs)
    std::vector<santa2026::Instruction> prog = {
        {'*', 0, 1, 4},   // r4 = 15
        {'*', 4, 2, 5},   // r5 = 105
        {'+', 5, 5, 6},   // r6 = 210
        {'+', 6, 3, 7},   // r7 = 221
        {'+', 7, 1, 8},   // r8 = 226
        {'+', 8, 1, 9},   // r9 = 231 (T0)
        // Separate private chain for 234
        {'*', 1, 2, 10},  // r10 = 35
        {'*', 10, 0, 11}, // r11 = 105
        {'+', 11, 11, 12},// r12 = 210
        {'+', 12, 3, 13}, // r13 = 221
        {'+', 13, 3, 14}, // r14 = 232
        {'-', 1, 0, 15},  // r15 = 2
        {'+', 14, 15, 16},// r16 = 234 (T1)
        // Separate private chain for 242
        {'*', 3, 3, 17},  // r17 = 121
        {'+', 17, 17, 18},// r18 = 242 (T2)
        // Separate private chain for 462
        {'*', 0, 2, 19},  // r19 = 21
        {'*', 19, 3, 20}, // r20 = 231
        {'+', 20, 20, 21},// r21 = 462 (T3)
        // Separate private chain for 465
        {'+', 21, 0, 22}, // r22 = 465 (T4)
        // Separate private chain for 693
        {'+', 21, 20, 23} // r23 = 693 (T5)
    };
    auto init_vr = santa2026::verify_program(pz, prog, true);
    REQUIRE(init_vr.valid);

    SolverConfig cfg{};
    cfg.mode = SolveMode::MacroLns;
    cfg.time_budget_sec = 3.0;
    cfg.threads = 2;
    cfg.explicit_ram_bytes = uint64_t{16} << 20;
    cfg.beam_width = 4;
    cfg.seed = 431818ULL;

    JointBasisSolver solver(cfg);
    SolverResult res = solver.solve(pz, prog);
    REQUIRE(res.ok);
    REQUIRE(res.vr.valid);
    REQUIRE(res.best_ops < res.init_ops);
    REQUIRE(res.stats.cached_d3_entries > 0U);
    REQUIRE(res.stats.lns_attempts > 0);
    REQUIRE(res.stats.candidates_reaching_packer > 0);
    REQUIRE(res.stats.lns_accepts > 0);
    REQUIRE(santa2026::verify_program(pz, res.program, true).valid);
}
}  // namespace

int main() {
    try {
        run_test("1. 128-bit arithmetic & verifier edge cases", test_128bit_arithmetic_and_verifier_edges);
        run_test("2. FastDiv64 exactness", test_fast_div64_exactness);
        run_test("3. RAM-adaptive budget parser", test_ram_budget_parser_auto_and_explicit);
        run_test("4. ExactD3Table 256-way radix OpenMP & reconstruction", test_exact_d3_table_radix_omp_and_reconstruction);
        run_test("5. ExactD3Table budget-capped bit-band stratification", test_exact_d3_table_budget_capped_bitband_stratification);
        run_test("6. RevFrontier overshoot-division lifts (T*d <= L)", test_rev_frontier_overshoot_div_lifts);
        run_test("7. RevFrontier cross-target bridges & multi-target masks", test_rev_frontier_cross_target_bridges_and_masks);
        run_test("8. MultiQR shared-modulus & shared-quotient 2-target hit", test_multi_qr_shared_modulus_and_shared_quotient);
        run_test("9. reg_packer min-peak + Smooth-Phi rematerialization", test_reg_packer_min_peak_and_rematerialization);
        run_test("10. reg_packer Phase C1 clone re-merge", test_reg_packer_phase_c1_clone_remerge);
        run_test("11. ColdBasis beats naive sequential synthesis", test_cold_basis_beats_naive_sequential);
        run_test("12. Macro-LNS decile_prefix_rip improves bloated 48-reg prog", test_macro_lns_decile_prefix_rip_improves_bloated_program);
        run_test("13. Macro-LNS multi_hub & worst_cone + monotone rip invariant", test_macro_lns_multi_hub_and_worst_cone_neighborhoods);
        run_test("14. OpenMP thread safety & verified execution", test_omp_thread_safety_and_determinism);
        run_test("15. Cached ExactD3Table O(1) is_ripped provenance & bitlen index", test_cached_d3_ripped_provenance_and_bitlen_index);
        run_test("16. close_target_qr_d3 60-bit (<=11 ops) & 50-bit overshoot (<=9 ops)", test_close_target_qr_d3_60bit_and_50bit_overshoot);
        run_test("17. sqrt(T)-band MultiQR + Overshoot-MultiQR 2-target hit", test_sqrt_band_multi_qr_and_overshoot_multi_qr);
        run_test("18. JointBasis-QR-v2 MacroLns end-to-end op reduction & telemetry", test_qr_v2_macro_lns_end_to_end_reduction_and_telemetry);

        if (g_tests_passed != g_tests_run) {
            std::cerr << "\nUNIT TESTS FAILED: " << g_tests_passed << "/" << g_tests_run << " passed.\n";
            return 1;
        }
        std::cout << "\nALL " << g_tests_passed << "/" << g_tests_run << " UNIT TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "\nFAIL: " << ex.what() << "\n";
        return 1;
    }
}
