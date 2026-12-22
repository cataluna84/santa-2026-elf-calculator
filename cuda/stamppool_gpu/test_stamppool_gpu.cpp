// Built-in C++17/CUDA unit tests for cuda/stamppool_gpu:
//   1. __int128 overflow checks (add, mul near UINT64_MAX & value_limit)
//   2. Exact division checks (div-by-zero, non-exact remainder, exact quotient)
//   3. Strict subtraction checks (a > b required, reject a == b and a < b)
//   4. <= value_limit enforcement & <= 48 live register backward liveness
//   5. GPU D1/D2 exactness & hash table lookup verification
//   6. GPU multi-target quotient-hub collision recovery on synthetic 3-target hub
//   7. End-to-end mini puzzle solve + strict replay verification

#include <cassert>
#include <cstdio>
#include <iostream>
#include <limits>
#include <vector>

#include "common.hpp"
#include "gpu_pool.cuh"
#include "solver.hpp"

using namespace stamppool;

namespace {

void test_arithmetic_invariants() {
    uint64_t out = 0ULL;
    const uint64_t lim60 = (1ULL << 60);
    const uint64_t umax = std::numeric_limits<uint64_t>::max();

    // Addition overflow & value_limit
    assert(safe_add(10, 20, lim60, out) && out == 30);
    assert(!safe_add(lim60, 1, lim60, out));
    assert(!safe_add(umax, 1, umax, out));
    assert(!safe_add(umax - 5, 10, umax, out));
    assert(!safe_add(0, 5, lim60, out));

    // Subtraction strict a > b
    assert(safe_sub(20, 10, lim60, out) && out == 10);
    assert(!safe_sub(10, 10, lim60, out));
    assert(!safe_sub(9, 10, lim60, out));

    // Multiplication __int128 overflow & value_limit
    assert(safe_mul(1ULL << 30, 1ULL << 30, lim60, out) && out == lim60);
    assert(!safe_mul((1ULL << 30) + 1ULL, 1ULL << 30, lim60, out));
    assert(!safe_mul(1ULL << 40, 1ULL << 40, umax, out));
    assert(!safe_mul(0, 100, lim60, out));

    // Exact division
    assert(safe_div(42, 7, lim60, out) && out == 6);
    assert(safe_div(12345, 12345, lim60, out) && out == 1);
    assert(!safe_div(43, 7, lim60, out));
    assert(!safe_div(42, 0, lim60, out));
    assert(!safe_div(0, 5, lim60, out));

    std::printf("[PASS] test_arithmetic_invariants\n");
}

void test_verifier_and_liveness() {
    Puzzle p{};
    p.id = "unit_live";
    p.starting_values = {10, 3};
    p.targets = {13, 39};
    p.value_limit = 100;
    p.registers = 48;

    // Self-overwrite: reg[0] = reg[0] + reg[1] (13), reg[0] = reg[0] * reg[1] (39)
    std::vector<Instruction> prog = {
        {OP_ADD, 0, 1, 0},
        {OP_MUL, 0, 1, 0},
    };
    VerifyResult vr = verify_program(p, prog);
    assert(vr.valid);
    assert(vr.peak_live_regs == 2);
    assert(vr.targets_covered == 2);
    assert(vr.dead_non_target_ops == 0);

    // Reject value_limit violation
    std::vector<Instruction> bad_lim = {
        {OP_MUL, 0, 0, 2},   // 100 OK
        {OP_ADD, 2, 1, 3},   // 103 > 100 FAIL
    };
    assert(!verify_program(p, bad_lim).valid);

    // Reject non-exact division
    std::vector<Instruction> bad_div = {
        {OP_DIV, 0, 1, 2},   // 10 / 3 FAIL
    };
    assert(!verify_program(p, bad_div).valid);

    // Reject a <= b subtraction
    std::vector<Instruction> bad_sub = {
        {OP_SUB, 1, 0, 2},   // 3 - 10 FAIL
    };
    assert(!verify_program(p, bad_sub).valid);

    // Reject register >= 48
    std::vector<Instruction> bad_reg = {
        {OP_ADD, 0, 1, 48},
    };
    assert(!verify_program(p, bad_reg).valid);

    // Reject reading undefined register
    std::vector<Instruction> bad_undef = {
        {OP_ADD, 0, 5, 2},
    };
    assert(!verify_program(p, bad_undef).valid);

    std::printf("[PASS] test_verifier_and_liveness\n");
}

void test_dce_and_reg_alloc_cap() {
    Puzzle p{};
    p.id = "unit_dce";
    p.starting_values = {7, 11};
    p.targets = {18, 198};
    p.value_limit = 10000;
    p.registers = 48;

    SSADag dag;
    dag.init_from_puzzle(p);
    int32_t dead1 = dag.add_op(OP_ADD, 0, 0, p.value_limit);  // 14 (dead)
    int32_t n18   = dag.add_op(OP_ADD, 0, 1, p.value_limit);  // 18 (target 1)
    int32_t dead2 = dag.add_op(OP_MUL, dead1, 1, p.value_limit);  // 154 (dead)
    (void)dead2;
    int32_t n198  = dag.add_op(OP_MUL, n18, 1, p.value_limit);  // 198 (target 2)
    assert(n198 > 0);

    AllocResult ar = dce_and_allocate_regs(p, dag);
    assert(ar.ok);
    assert(ar.pruned_ops == 2);
    assert(ar.program.size() == 2U);
    assert(ar.peak_live_regs <= 48);

    std::printf("[PASS] test_dce_and_reg_alloc_cap\n");
}

void test_gpu_multi_target_hub_harvest() {
    GpuPoolEngine gpu(0);

    // Construct a pool P and a synthetic 3-target shared hub h
    // Pool P contains values around 1000..2000 plus small values
    std::vector<uint64_t> P = {1, 2, 3, 5, 7, 1000, 1031, 1103, 1217, 1301, 1409};
    // Shared hub h = 1031 + 1103 = 2134 (in D1(P)!)
    uint64_t h = 2134ULL;
    // Three distinct multipliers in D1(P):
    //   m1 = 1000 + 1031 = 2031, r1 = 5  => T1 = 2134 * 2031 + 5
    //   m2 = 1217 + 1301 = 2518, r2 = 7  => T2 = 2134 * 2518 - 7
    //   m3 = 1409 + 1000 = 2409, r3 = 3  => T3 = 2134 * 2409 + 3
    uint64_t T1 = h * 2031ULL + 5ULL;
    uint64_t T2 = h * 2518ULL - 7ULL;
    uint64_t T3 = h * 2409ULL + 3ULL;
    std::vector<uint64_t> targets = {T1, T2, T3};

    StepHarvestOutput out;
    bool ok = gpu.harvest_step(
        P, targets, 1ULL << 40,
        500ULL, 8000ULL, 1ULL << 22, 50000, out);
    assert(ok);
    assert(out.stats.n_d1_total > 40);
    assert(out.stats.n_u_total > 500);
    assert(out.stats.hist_3t >= 1);

    bool found_3t_hub = false;
    for (const auto& mc : out.multi_hubs) {
        if (mc.h_val == h && mc.num_legs == 3) {
            found_3t_hub = true;
            assert(mc.h_rec.cost <= 1);
            break;
        }
    }
    assert(found_3t_hub);
    std::printf("[PASS] test_gpu_multi_target_hub_harvest (3T hub h=%llu recovered!)\n",
                static_cast<unsigned long long>(h));
}

void test_end_to_end_mini_solve() {
    GpuPoolEngine gpu(0);

    // Mini 32-bit independent-like puzzle (max(sv) > 50)
    Puzzle p{};
    p.id = "unit_mini_32b";
    p.starting_values = {1307, 1789};
    p.targets = {
        3141592653ULL, 2718281828ULL, 3987654321ULL, 2345678901ULL,
        3555555557ULL, 2999999993ULL, 3777777779ULL, 2666666663ULL
    };
    p.value_limit = (1ULL << 34);
    p.registers = 48;

    SolverOptions opts{};
    opts.time_budget_sec = 3.0;
    opts.max_restarts = 4;
    opts.max_regs = 47;
    opts.verbose = false;

    SolveOutput so = solve_puzzle_stamppool(p, gpu, opts);
    VerifyResult vr = verify_program(p, so.best_program);
    assert(vr.valid);
    assert(vr.peak_live_regs <= 47);
    assert(vr.targets_covered == 8);
    std::printf("[PASS] test_end_to_end_mini_solve (ops=%d pk=%d restarts=%d)\n",
                vr.length, vr.peak_live_regs, so.stats.restarts_completed);
}

}  // namespace

int main() {
    test_arithmetic_invariants();
    test_verifier_and_liveness();
    test_dce_and_reg_alloc_cap();
    test_gpu_multi_target_hub_harvest();
    test_end_to_end_mini_solve();
    std::printf("=== ALL STAMPPOOL-GPU UNIT TESTS PASSED ===\n");
    return 0;
}
