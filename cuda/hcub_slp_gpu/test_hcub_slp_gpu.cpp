#include <cassert>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include "common.hpp"
#include "gpu_hcub.cuh"
#include "hcub_solver.hpp"

using namespace hcub_slp;

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

// Test 1: Arithmetic invariants (__int128 overflow, exact division, a > b, <= value_limit)
void test_arithmetic_invariants() {
    uint64_t limit = 1000000000000000000ULL;  // 10^18
    uint64_t out = 0;

    // Addition overflow & value_limit enforcement
    require(eval_op(OP_ADD, limit - 5ULL, 5ULL, limit, out) && out == limit, "add exact limit");
    require(!eval_op(OP_ADD, limit - 5ULL, 6ULL, limit, out), "add over limit rejected");
    require(!eval_op(OP_ADD, ~0ULL - 1ULL, 5ULL, ~0ULL, out), "add u64 overflow rejected");

    // Subtraction strictly requires a > b
    require(eval_op(OP_SUB, 100ULL, 99ULL, limit, out) && out == 1ULL, "sub 100-99=1");
    require(!eval_op(OP_SUB, 100ULL, 100ULL, limit, out), "sub equal rejected");
    require(!eval_op(OP_SUB, 99ULL, 100ULL, limit, out), "sub underflow rejected");

    // Multiplication __int128 overflow protection
    require(eval_op(OP_MUL, 1000000000ULL, 1000000000ULL, limit, out) && out == limit, "mul 1e9*1e9=1e18");
    require(!eval_op(OP_MUL, 1000000001ULL, 1000000000ULL, limit, out), "mul over limit rejected");
    require(!eval_op(OP_MUL, (1ULL << 40), (1ULL << 40), limit, out), "mul u64 wraparound rejected");

    // Exact division & FastDiv64
    require(eval_op(OP_DIV, 144ULL, 12ULL, limit, out) && out == 12ULL, "div 144/12=12");
    require(!eval_op(OP_DIV, 145ULL, 12ULL, limit, out), "non-exact div rejected");
    require(!eval_op(OP_DIV, 10ULL, 0ULL, limit, out), "div by 0 rejected");

    for (uint64_t d : {1ULL, 2ULL, 3ULL, 7ULL, 12ULL, 17ULL, 1000003ULL, 999999937ULL}) {
        FastDiv64 fd = make_fast_div64(d, limit);
        uint64_t q = 0;
        require(fd.try_div(d * 1234567ULL, q) && q == 1234567ULL, "FastDiv64 exact hit");
        if (d > 1ULL) {
            require(!fd.try_div(d * 1234567ULL + 1ULL, q), "FastDiv64 non-multiple rejected");
        }
    }
    std::printf("[PASS] Test 1: Arithmetic invariants (__int128, a>b, exact div, FastDiv64)\n");
}

// Test 2: Exact replay verifier & <= 48 live register / liveness enforcement
void test_verifier_and_regs() {
    Puzzle p;
    p.id = "unit_verify";
    p.starting_values = {3, 7};
    p.targets = {21, 14};
    p.value_limit = 1000000ULL;
    p.registers = 48;

    std::vector<Instruction> ok_prog = {
        {OP_MUL, 0, 1, 2},  // r2 = 21
        {OP_SUB, 2, 1, 3},  // r3 = 14
    };
    auto d1 = verify_program_exact(p, ok_prog);
    require(d1.valid && d1.length == 2 && d1.peak_live_regs == 2, "valid 2-op prog verified (peak_live=2)");

    // Bad subtraction (a <= b)
    std::vector<Instruction> bad_sub = {
        {OP_SUB, 0, 1, 2},  // 3 - 7 illegal
    };
    require(!verify_program_exact(p, bad_sub).valid, "illegal sub rejected");

    // Bad register index >= 48
    std::vector<Instruction> bad_reg = {
        {OP_MUL, 0, 1, 48},
    };
    require(!verify_program_exact(p, bad_reg).valid, "reg >= 48 rejected");

    // Bad non-exact division
    std::vector<Instruction> bad_div = {
        {OP_DIV, 1, 0, 2},  // 7 / 3 illegal
    };
    require(!verify_program_exact(p, bad_div).valid, "non-exact div rejected");

    std::printf("[PASS] Test 2: Exact replay verifier & <= 48 register enforcement\n");
}

// Test 3: GPU D1 hash table, Full D2 Blocked Bloom (0% FN), D3 Bloom, and Multi-Pattern Target Scan
void test_gpu_tables_and_patterns(GpuHcubEngine& gpu) {
    uint64_t limit = 1000000000000000000ULL;
    std::vector<uint64_t> pool = {3, 7, 11, 19, 31, 53, 97, 131, 257, 509};
    auto st = gpu.build_tables(pool, limit);
    require(st.n_d1 > 100, "D1 populated on GPU");
    require(st.n_d2_mat > 1000, "D2_mat populated on GPU");

    // Verify 0% false negatives on D2 Bloom for ground-truth D2 values
    std::vector<uint64_t> gt_d2;
    const auto& d1 = gpu.host_d1();
    for (size_t i = 0; i < std::min<size_t>(d1.size(), 50); ++i) {
        for (uint64_t p : pool) {
            uint64_t v = 0;
            if (eval_op(OP_ADD, d1[i].val, p, limit, v)) gt_d2.push_back(v);
            if (eval_op(OP_MUL, d1[i].val, p, limit, v)) gt_d2.push_back(v);
        }
    }
    std::vector<uint8_t> hits;
    gpu.probe_d2_bloom(gt_d2, hits);
    int fn = 0;
    for (uint8_t h : hits) if (!h) ++fn;
    require(fn == 0, "D2 Bloom has 0 false negatives");

    // Test Multi-Pattern Target Scan across non-bilinear & exact-division targets:
    // T0 = (19 + 31) * (53 + 97) + 131 = 50 * 150 + 131 = 7631 (4-op (a+b)*(c+d)+e)
    // T1 = ((509 * 257) - 31) / 3  -> check exact div: 509*257 = 130813, 130813 - 31 = 130782, 130782 % 3 == 0 -> 43594!
    // T2 = (257 * 131) + (509 * 97) = 33667 + 49373 = 83040 (3-op D1 + D1)
    uint64_t T0 = (19ULL + 31ULL) * (53ULL + 97ULL) + 131ULL;
    uint64_t T1 = (509ULL * 257ULL - 31ULL) / 3ULL;
    require((509ULL * 257ULL - 31ULL) % 3ULL == 0ULL, "T1 exact div setup");
    uint64_t T2 = 257ULL * 131ULL + 509ULL * 97ULL;

    std::vector<uint64_t> targets = {T0, T1, T2};
    std::vector<std::vector<TargetChain>> out_chains;
    gpu.scan_targets(targets, 5, out_chains);

    require(!out_chains[0].empty() && out_chains[0][0].net_ops <= 4, "Found <=4-op (a+b)*(c+d)+e");
    require(!out_chains[1].empty() && out_chains[1][0].net_ops <= 3, "Found <=3-op exact division (a*b-c)/d");
    require(!out_chains[2].empty() && out_chains[2][0].net_ops <= 3, "Found <=3-op D1+D1");

    std::printf("[PASS] Test 3: GPU tables (D1=%zu, D2_mat=%zu, 0 FN) & non-bilinear/exact-div targets (ops=%d,%d,%d)\n",
                st.n_d1, st.n_d2_mat, out_chains[0][0].net_ops, out_chains[1][0].net_ops, out_chains[2][0].net_ops);
}

// Test 4: GPU Backward Cone Intersection & Forward Hcub Scoring on shared bridge targets
void test_gpu_hcub_bridges(GpuHcubEngine& gpu) {
    uint64_t limit = 1000000000000000000ULL;
    std::vector<uint64_t> pool = {5, 13, 29, 61, 127, 251, 503, 997};
    gpu.build_tables(pool, limit);

    // Construct a shared 2-op bridge v = 997 * 503 + 251 = 501742
    // And 3 targets sharing v via 2-op legs:
    //   T0 = v * 127 + 61
    //   T1 = v * 251 - 29
    //   T2 = v * 503 + 13
    uint64_t v = 997ULL * 503ULL + 251ULL;
    uint64_t T0 = v * 127ULL + 61ULL;
    uint64_t T1 = v * 251ULL - 29ULL;
    uint64_t T2 = v * 503ULL + 13ULL;

    std::vector<uint64_t> targets = {T0, T1, T2};
    std::vector<int> cur_dists = {4, 4, 4};

    std::vector<MultiBridgeProposal> bridges;
    gpu.find_backward_bridges(targets, cur_dists, bridges);
    bool found_v = false;
    for (const auto& b : bridges) {
        if (b.bridge_val == v && b.legs.size() == 3U && b.bridge_ops == 2) {
            found_v = true;
            break;
        }
    }
    require(found_v, "GPU Backward Cone Intersection discovered 3-target shared bridge v");

    // Also test Forward Hcub D1 scoring: shared 1-op bridge u = 997 * 503 = 501491
    uint64_t u = 997ULL * 503ULL;
    std::vector<uint64_t> t_fwd = {u * 127ULL + 61ULL, u * 251ULL - 29ULL, u * 503ULL + 13ULL};
    std::vector<int> cd_fwd = {4, 4, 4};
    std::vector<ForwardBridgeProposal> fwd_props;
    gpu.score_d1_hcub(t_fwd, cd_fwd, fwd_props);
    bool found_u = false;
    for (const auto& fp : fwd_props) {
        if (fp.bridge_val == u && fp.targets_helped == 3) {
            found_u = true;
            break;
        }
    }
    require(found_u, "GPU Forward Hcub Scoring promoted 3-target D1 bridge u");

    std::printf("[PASS] Test 4: GPU Backward Cone Intersection (%zu bridges) & Forward Hcub (%zu D1 proposals)\n",
                bridges.size(), fwd_props.size());
}

// Test 5: End-to-End Warm Cluster Block-LNS compressing a synthetic 4-target suboptimal DAG
void test_end_to_end_cluster_lns(GpuHcubEngine& gpu) {
    Puzzle p;
    p.id = "unit_cluster_lns";
    p.starting_values = {7, 13, 29, 61, 127, 251};
    p.value_limit = 1000000000000000000ULL;
    p.registers = 48;

    // Shared optimal hub: v = 251 * 127 + 61 = 31938 (2 ops)
    // Targets:
    //   T0 = v * 29 + 7  = 926209
    //   T1 = v * 61 + 13 = 1948231
    //   T2 = v * 127 - 29 = 4056097
    //   T3 = v * 251 + 61 = 8016499
    // Optimal total = 2 + 2*4 = 10 ops!
    // Build a suboptimal warm program that computes v separately 4 times (4 * 4 = 16 ops)!
    uint64_t v = 251ULL * 127ULL + 61ULL;
    p.targets = {
        v * 29ULL + 7ULL,
        v * 61ULL + 13ULL,
        v * 127ULL - 29ULL,
        v * 251ULL + 61ULL
    };

    // Starting regs: r0=7, r1=13, r2=29, r3=61, r4=127, r5=251
    // Suboptimal program: computes v via 4 redundant paths (16 ops total)
    std::vector<Instruction> init_prog = {
        // T0: ((251*127)+61)*29 + 7 (4 ops) -> r6..r9
        {OP_MUL, 5, 4, 6}, {OP_ADD, 6, 3, 7}, {OP_MUL, 7, 2, 8}, {OP_ADD, 8, 0, 9},
        // T1: ((251*127)*61 + 61*61) + 13 (5 ops) -> r10..r14
        {OP_MUL, 5, 4, 10}, {OP_MUL, 10, 3, 11}, {OP_MUL, 3, 3, 12}, {OP_ADD, 11, 12, 13}, {OP_ADD, 13, 1, 14},
        // T2: ((251*127)*127 + 61*127) - 29 (5 ops) -> r15..r19
        {OP_MUL, 5, 4, 15}, {OP_MUL, 15, 4, 16}, {OP_MUL, 3, 4, 17}, {OP_ADD, 16, 17, 18}, {OP_SUB, 18, 2, 19},
        // T3: ((251*127)*251 + 61*251) + 61 (5 ops) -> r20..r24
        {OP_MUL, 5, 4, 20}, {OP_MUL, 20, 5, 21}, {OP_MUL, 3, 5, 22}, {OP_ADD, 21, 22, 23}, {OP_ADD, 23, 3, 24},
    };
    auto d0 = verify_program_exact(p, init_prog);
    require(d0.valid && d0.length == 19, "suboptimal 19-op warm program valid");

    SolverConfig cfg;
    cfg.time_budget_sec = 8.0;
    cfg.seed = 42;
    cfg.verbose = false;
    auto out = solve_puzzle_warm(p, init_prog, gpu, cfg);
    auto d1 = verify_program_exact(p, out.best_program);
    require(d1.valid, "compressed program valid");
    require(d1.length <= 10, "Hcub-SLP compressed 19-op 4-target DAG down to <= 10 ops");
    require(out.stats.hcub_bridge_hits + out.stats.single_target_hits >= 1,
            "recorded cluster LNS accepted win (bridge or merged warm/peel chain)");

    std::printf("[PASS] Test 5: End-to-End Warm 4-Target Cluster LNS compressed %d -> %d ops (pk=%d, bridge=%d single=%d)\n",
                d0.length, d1.length, d1.peak_live_regs, out.stats.hcub_bridge_hits,
                out.stats.single_target_hits);
}

// Test 6: 4-Layer GPU Backward Peel Beam (60-bit 6-op Horner target) +
//         Multi-Target Peel-Cone Near-Collision Bridge (v1 = v0 + p, hub cost = 4 ops!)
void test_backward_peel_and_near_collision(GpuHcubEngine& gpu) {
    uint64_t limit = (1ULL << 62);
    // Pool P with primes up to ~10^5
    std::vector<uint64_t> P = {1, 7, 19, 43, 97, 211, 509, 1009, 4093, 16381, 65521, 131071};
    gpu.build_tables(P, limit);

    // Build a 60-bit 6-op Horner target:
    //   d1 = 65521 * 131071 (33b) -> op 1 (D1)
    //   d2 = d1 + 16381           -> op 2 (D2)
    //   x3 = d2 * 4093 + 509      -> ops 3,4 (45b)
    //   T_60 = x3 * 16381 - 97    -> ops 5,6 (59b!)
    uint64_t d1 = 65521ULL * 131071ULL;
    uint64_t d2 = d1 + 16381ULL;
    uint64_t x3 = d2 * 4093ULL + 509ULL;
    uint64_t T60 = x3 * 16381ULL - 97ULL;

    std::vector<TargetChain> chains;
    gpu.run_backward_peel_beam(T60, 0, 7, 2048, chains, nullptr, 0);
    require(!chains.empty() && chains[0].net_ops <= 6, "60-bit 6-op Horner target found by GPU backward peel beam");

    // Near-collision multi-target hub test:
    //   v0 = (65521 * 131071 + 16381) * 4093 + 509  (4-op hub! NOT in D1..D3!)
    //   v1 = v0 + 19                                (near-collision: v1 - v0 == 19 in P!)
    //   Ta = v0 * 16381 + 97                        (2-op Horner leg from v0)
    //   Tb = v1 * 4093  - 43                        (2-op Horner leg from v1)
    uint64_t v0 = x3;
    uint64_t v1 = v0 + 19ULL;
    uint64_t Ta = v0 * 16381ULL + 97ULL;
    uint64_t Tb = v1 * 4093ULL - 43ULL;
    std::vector<uint64_t> C = {Ta, Tb};
    std::vector<int> cur_dists = {7, 7};
    std::vector<PeelConeNode> cones;
    std::vector<TargetChain> ca, cb;
    gpu.run_backward_peel_beam(Ta, 0, 7, 2048, ca, &cones, 1024);
    gpu.run_backward_peel_beam(Tb, 1, 7, 2048, cb, &cones, 1024);

    std::vector<MultiBridgeProposal> pbridges;
    gpu.find_peel_cone_bridges(C, cur_dists, cones, pbridges);
    require(!pbridges.empty(), "peel-cone near-collision bridge discovered across 60b targets");
    require(pbridges[0].legs.size() == 2U, "near-collision bridge covers both targets");

    std::printf("[PASS] Test 6: 60b Backward Peel Beam (ops=%d) & Peel-Cone Near-Collision Bridge (bridges=%zu, hub_ops=%d, gain=%d)\n",
                chains[0].net_ops, pbridges.size(), pbridges[0].bridge_ops, pbridges[0].total_gain);
}
}  // namespace

int main() {
    try {
        test_arithmetic_invariants();
        test_verifier_and_regs();
        GpuHcubEngine gpu(0);
        test_gpu_tables_and_patterns(gpu);
        test_gpu_hcub_bridges(gpu);
        test_end_to_end_cluster_lns(gpu);
        test_backward_peel_and_near_collision(gpu);
        std::printf("=== ALL 6 HCUB-SLP-GPU UNIT TESTS PASSED ===\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[FATAL] %s\n", ex.what());
        return 1;
    }
}
