// Clean-room C++20 ASan+UBSan unit tests for Struct-LNS v2 (Modules 1, 2, 3, Prefix-Lock & Engine).

#include "engine.hpp"
#include "io.hpp"

#include <cassert>
#include <iostream>
#include <vector>

using namespace struct_lns;

static PuzzleRecord make_puzzle(const std::string& id,
                                const std::vector<u64>& starts,
                                const std::vector<u64>& targets,
                                u64 vlim = 1000000000000000000ULL,
                                int regs = 48) {
    PuzzleRecord pz;
    pz.id = id;
    pz.spec.starting_values = starts;
    pz.spec.targets = targets;
    pz.spec.value_limit = vlim;
    pz.spec.num_registers = regs;

    pz.verifier_puzzle.id = id;
    for (u64 s : starts) pz.verifier_puzzle.starting_values.push_back(static_cast<i64>(s));
    for (u64 t : targets) pz.verifier_puzzle.targets.push_back(static_cast<i64>(t));
    pz.verifier_puzzle.value_limit = static_cast<i64>(vlim);
    pz.verifier_puzzle.registers = regs;
    return pz;
}

// Build a valid warm baseline program from a list of values (guaranteed acyclic via FastSynth)
static std::vector<reg_sched::Instruction> build_bloated_program(
    const PuzzleRecord& pz,
    const std::vector<u64>& values) {
    reg_sched::ScheduleOptions opts;
    opts.mode = reg_sched::Mode::Fast;
    opts.target_registers = pz.spec.num_registers;
    opts.allow_cross_recipes = false;
    opts.prune_dead_nodes = true;
    opts.time_budget_ms = 50.0;
    auto sr = reg_sched::schedule_value_set(pz.spec, values, opts);
    assert(sr.feasible && sr.valid_program);
    return sr.program;
}

static void test_arithmetic_and_nt() {
    u64 out = 0;
    assert(safe_add(10, 20, 100, out) && out == 30);
    assert(!safe_add(90, 20, 100, out));
    assert(safe_sub(20, 5, 100, out) && out == 15);
    assert(!safe_sub(5, 5, 100, out));
    assert(!safe_sub(4, 5, 100, out));
    assert(safe_mul(7, 8, 100, out) && out == 56);
    assert(!safe_mul(20, 6, 100, out));
    assert(safe_div(56, 7, 100, out) && out == 8);
    assert(!safe_div(56, 5, 100, out));

    assert(is_prime64(1000000007ULL));
    assert(!is_prime64(1000000007ULL * 3ULL));
    auto facs = factorize_u64(2ULL * 2 * 3 * 5 * 101 * 997);
    u64 prod = 1;
    for (auto [p, e] : facs) {
        assert(is_prime64(p));
        for (int k = 0; k < e; ++k) prod *= p;
    }
    assert(prod == 2ULL * 2 * 3 * 5 * 101 * 997);

    auto convs = cf_convergents(355, 113, 128);
    assert(!convs.empty());
    std::cout << "[PASS] test_arithmetic_and_nt\n";
}

// Module 1 test: warm program builds 5 targets separately without the hidden hub H = 1000003;
// Module 1 must discover & splice H and strictly reduce op count with dual verification!
static void test_module1_warm_hub_splice() {
    const u64 H = 1000003ULL;  // 20-bit hub = 1000^2 + 3
    std::vector<u64> starts{2, 3, 5, 7};
    std::vector<u64> targets{
        H + 2,
        2 * H + 5,
        3 * H - 7,
        5 * H + 3,
        7 * H - 2,
    };
    auto pz = make_puzzle("unit_m1_hub", starts, targets);

    // Construct a deliberately suboptimal warm program that builds each target independently
    // via binary doubling chains (zero shared hub H!)
    std::vector<u64> init_vals = starts;
    std::unordered_set<u64> seen(starts.begin(), starts.end());
    auto emit_bin = [&](u64 target) {
        if (seen.insert(1ULL).second) init_vals.push_back(1ULL);
        int bits = bit_length64(target);
        u64 acc = 1ULL;
        for (int b = bits - 2; b >= 0; --b) {
            acc <<= 1;
            if (seen.insert(acc).second) init_vals.push_back(acc);
            if ((target >> b) & 1ULL) {
                acc += 1ULL;
                if (seen.insert(acc).second) init_vals.push_back(acc);
            }
        }
    };
    for (u64 t : targets) emit_bin(t);
    auto init_prog = build_bloated_program(pz, init_vals);
    auto init_v = dual_verify(pz, init_prog);
    assert(init_v.valid);

    EngineConfig cfg;
    cfg.seconds_per_puzzle = 5.0;
    cfg.enable_m1_hub = true;
    cfg.enable_m2_jvasc = false;
    cfg.enable_m3_window = false;

    PuzzleHints hints;
    hints.id = pz.id;
    hints.hubs.push_back(HubHint{H, 45.0, "absent", {0, 1, 2, 3, 4}});

    auto res = solve_puzzle_struct_lns_v2(pz, init_prog, &hints, cfg);
    assert(res.valid);
    assert(res.final_ops < res.init_ops);
    assert(res.final_peak <= pz.spec.num_registers);
    std::cout << "[PASS] test_module1_warm_hub_splice: " << res.init_ops
              << " -> " << res.final_ops << " (saved " << (res.init_ops - res.final_ops) << " ops)\n";
}

// Module 2 test: smooth & rational-ratio multiplicative targets where warm program does NOT use exact `/`
// or shared vector chain; Module 2 must strictly compress and pass dual verification!
static void test_module2_jvasc_and_ratio() {
    std::vector<u64> starts{2, 3, 5};
    // Targets = 2^a * 3^b * 5^c with exact-division & shared exponent shortcuts:
    // Notice 2^6*3^6*5^6 = 30^6 = 729000000; dividing by 2, 3, 5 gives 3 targets in 1 op each!
    u64 p30_6 = 729000000ULL;
    std::vector<u64> targets{
        p30_6,
        p30_6 / 2,
        p30_6 / 3,
        p30_6 / 5,
        (p30_6 / 6) + 2,
    };
    auto pz = make_puzzle("unit_m2_jvasc", starts, targets);

    // Bloated warm program via independent binary chains
    std::vector<u64> init_vals = starts;
    std::unordered_set<u64> seen(starts.begin(), starts.end());
    for (u64 t : targets) {
        if (seen.insert(1ULL).second) init_vals.push_back(1ULL);
        int bits = bit_length64(t);
        u64 acc = 1ULL;
        for (int b = bits - 2; b >= 0; --b) {
            acc <<= 1;
            if (seen.insert(acc).second) init_vals.push_back(acc);
            if ((t >> b) & 1ULL) {
                acc += 1ULL;
                if (seen.insert(acc).second) init_vals.push_back(acc);
            }
        }
    }
    auto init_prog = build_bloated_program(pz, init_vals);
    auto init_v = dual_verify(pz, init_prog);
    assert(init_v.valid);

    EngineConfig cfg;
    cfg.seconds_per_puzzle = 5.0;
    cfg.enable_m1_hub = false;
    cfg.enable_m2_jvasc = true;
    cfg.enable_m3_window = false;

    PuzzleHints hints;
    hints.id = pz.id;
    hints.basis_primes = {2, 3, 5};

    auto res = solve_puzzle_struct_lns_v2(pz, init_prog, &hints, cfg);
    assert(res.valid);
    assert(res.final_ops < res.init_ops);
    assert(res.final_peak <= pz.spec.num_registers);
    std::cout << "[PASS] test_module2_jvasc_and_ratio: " << res.init_ops
              << " -> " << res.final_ops << " (saved " << (res.init_ops - res.final_ops) << " ops)\n";
}

// Module 3 test: warm DAG has a bloated 8-op internal window computing two boundary outputs
// (144 and 149) from starts {3, 5, 7}, replaceable in 4 ops (12=5+7, 144=12*12, 149=144+5)!
static void test_module3_window_rewriter() {
    std::vector<u64> starts{3, 5, 7};
    std::vector<u64> targets{144, 149};
    auto pz = make_puzzle("unit_m3_window", starts, targets);

    // Deliberately bloated 9-op explicit program computing 144 and 149 slowly:
    // r3=3+5=8, r4=8+8=16, r5=16+16=32, r6=32+32=64, r7=64+64=128, r8=128+16=144,
    // r9=3+3=6, r10=6+144=150, r11=5-3=2, r12=3-2=1, r13=150-1=149  (11 ops!)
    std::vector<reg_sched::Instruction> init_prog{
        {reg_sched::Op::Add, 0, 1, 3},   // 8
        {reg_sched::Op::Add, 3, 3, 4},   // 16
        {reg_sched::Op::Add, 4, 4, 5},   // 32
        {reg_sched::Op::Add, 5, 5, 6},   // 64
        {reg_sched::Op::Add, 6, 6, 7},   // 128
        {reg_sched::Op::Add, 7, 4, 8},   // 144 [T]
        {reg_sched::Op::Add, 0, 0, 9},   // 6
        {reg_sched::Op::Add, 9, 8, 10},  // 150
        {reg_sched::Op::Sub, 1, 0, 11},  // 2
        {reg_sched::Op::Sub, 0, 11, 12}, // 1
        {reg_sched::Op::Sub, 10, 12, 13} // 149 [T]
    };
    auto init_v = dual_verify(pz, init_prog);
    assert(init_v.valid && init_v.ops == 11);

    EngineConfig cfg;
    cfg.seconds_per_puzzle = 4.0;
    cfg.enable_m1_hub = false;
    cfg.enable_m2_jvasc = false;
    cfg.enable_m3_window = true;

    auto res = solve_puzzle_struct_lns_v2(pz, init_prog, nullptr, cfg);
    assert(res.valid);
    assert(res.final_ops <= 4);  // 12=5+7, 144=12*12, 149=144+5 => 3 ops!
    std::cout << "[PASS] test_module3_window_rewriter: " << res.init_ops
              << " -> " << res.final_ops << " (saved " << (res.init_ops - res.final_ops) << " ops)\n";
}

// Test full engine monotonicity on already-optimal 1-op puzzle + hints JSON parser round-trip
static void test_monotonicity_and_hints_io() {
    auto pz = make_puzzle("unit_opt", {2, 3}, {5, 6});
    std::vector<reg_sched::Instruction> init_prog{
        {reg_sched::Op::Add, 0, 1, 2},
        {reg_sched::Op::Mul, 0, 1, 3},
    };
    EngineConfig cfg;
    cfg.seconds_per_puzzle = 1.0;
    auto res = solve_puzzle_struct_lns_v2(pz, init_prog, nullptr, cfg);
    assert(res.valid && res.final_ops == 2);

    // Hints JSON round-trip test via temp file
    const std::string tmp = "/tmp/test_struct_lns_v2_hints.json";
    {
        std::ofstream ofs(tmp);
        ofs << "{\"scored_0263\":{\"id\":\"scored_0263\",\"atoms\":[12345,67890],"
            << "\"basis_primes\":[2,3,5,7],\"hubs\":[{\"d\":33476501817,\"mdl\":36.4,"
            << "\"status\":\"absent\",\"targets\":[0,1,5,11]}]}}\n";
    }
    auto hm = load_hints_json(tmp);
    assert(hm.count("scored_0263") == 1);
    assert(hm["scored_0263"].atoms.size() == 2);
    assert(hm["scored_0263"].basis_primes.size() == 4);
    assert(hm["scored_0263"].hubs.size() == 1);
    assert(hm["scored_0263"].hubs[0].d == 33476501817ULL);
    std::filesystem::remove(tmp);
    std::cout << "[PASS] test_monotonicity_and_hints_io\n";
}

int main() {
    test_arithmetic_and_nt();
    test_module1_warm_hub_splice();
    test_module2_jvasc_and_ratio();
    test_module3_window_rewriter();
    test_monotonicity_and_hints_io();
    std::cout << "ALL STRUCT_LNS_V2 UNIT TESTS PASSED!\n";
    return 0;
}
