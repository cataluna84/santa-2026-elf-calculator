#include "d3_table.hpp"
#include "exact_verify.hpp"
#include "mitm_search.hpp"
#include "rolling_engine.hpp"
#include "types.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <unordered_set>
#include <vector>

namespace {

using namespace d3rs;

void test_arithmetic_rules() {
    uint64_t out = 0;
    const uint64_t vl = 1000000000000000000ULL;  // 10^18

    assert(try_apply(Op::Add, 10, 20, vl, out) && out == 30);
    assert(!try_apply(Op::Add, vl, 1, vl, out));
    assert(!try_apply(Op::Add, UINT64_MAX - 5, 10, UINT64_MAX, out));

    assert(try_apply(Op::Sub, 20, 10, vl, out) && out == 10);
    assert(!try_apply(Op::Sub, 10, 10, vl, out));
    assert(!try_apply(Op::Sub, 5, 10, vl, out));

    assert(try_apply(Op::Mul, 1000000000ULL, 1000000000ULL, vl, out) && out == vl);
    assert(!try_apply(Op::Mul, 1000000001ULL, 1000000000ULL, vl, out));
    assert(!try_apply(Op::Mul, (1ULL << 40), (1ULL << 40), UINT64_MAX, out));

    assert(try_apply(Op::Div, 42, 7, vl, out) && out == 6);
    assert(!try_apply(Op::Div, 42, 8, vl, out));
    assert(!try_apply(Op::Div, 0, 5, vl, out));
    assert(!try_apply(Op::Div, 5, 0, vl, out));

    std::cout << "[PASS] test_arithmetic_rules\n";
}

void test_factorization() {
    assert(factor::is_prime(2));
    assert(factor::is_prime(1000000007ULL));
    assert(factor::is_prime(999999999999999989ULL));  // prime near 10^18
    assert(!factor::is_prime(1000000007ULL * 1000000009ULL));

    uint64_t comp = 1000003ULL * 1000033ULL * 997ULL;  // ~10^15
    auto divs = factor::enumerate_divisors(comp, 1024);
    assert(divs.size() == 8);  // 3 distinct primes -> 2^3 = 8 divisors
    for (uint64_t d : divs) {
        assert(comp % d == 0);
    }
    std::cout << "[PASS] test_factorization\n";
}

uint64_t replay_snippet(
    const std::vector<uint64_t>& bank_vals,
    const std::vector<int>& bank_regs,
    uint64_t value_limit,
    const std::vector<Instruction>& ins,
    int result_reg) {
    std::array<uint64_t, kMaxRegisters> regs{};
    std::array<bool, kMaxRegisters> def{};
    for (std::size_t i = 0; i < bank_vals.size(); ++i) {
        regs[static_cast<std::size_t>(bank_regs[i])] = bank_vals[i];
        def[static_cast<std::size_t>(bank_regs[i])] = true;
    }
    for (const auto& op : ins) {
        assert(op.i >= 0 && op.i < 48);
        assert(op.j >= 0 && op.j < 48);
        assert(op.d >= 0 && op.d < 48);
        assert(def[static_cast<std::size_t>(op.i)]);
        assert(def[static_cast<std::size_t>(op.j)]);
        uint64_t out = 0;
        bool ok = try_apply(op.op, regs[static_cast<std::size_t>(op.i)],
                            regs[static_cast<std::size_t>(op.j)], value_limit, out);
        assert(ok);
        regs[static_cast<std::size_t>(op.d)] = out;
        def[static_cast<std::size_t>(op.d)] = true;
    }
    // Verify bank registers were NEVER overwritten!
    for (std::size_t i = 0; i < bank_vals.size(); ++i) {
        assert(regs[static_cast<std::size_t>(bank_regs[i])] == bank_vals[i]);
    }
    assert(def[static_cast<std::size_t>(result_reg)]);
    return regs[static_cast<std::size_t>(result_reg)];
}

void test_d3_table_and_recipes() {
    Puzzle p;
    p.id = "unit_table";
    p.starting_values = {17, 251, 997};
    p.targets = {1234567890123ULL};
    p.value_limit = 10000000000000000ULL;  // 10^16
    p.registers = 48;

    std::vector<uint64_t> b_vals;
    std::vector<int> b_regs, scratch;
    std::array<uint64_t, kMaxRegisters> shadow{};
    std::unordered_set<uint64_t> cov;
    RollingEngine::build_multiscale_bank(p, 16, 123, b_vals, b_regs, scratch, shadow, cov);
    assert(b_vals.size() == 16);
    assert(scratch.size() == 32);

    D3Table tbl;
    tbl.build(b_vals, b_regs, p.value_limit, 2000000, true, 2);
    assert(!tbl.d1.empty());
    assert(!tbl.d2.empty());
    assert(!tbl.d3.empty());

    // Strict sorting & uniqueness & Bloom zero-FN check.
    for (std::size_t i = 1; i < tbl.d1.size(); ++i) assert(tbl.d1[i - 1].val < tbl.d1[i].val);
    for (std::size_t i = 1; i < tbl.d2.size(); ++i) assert(tbl.d2[i - 1].val < tbl.d2[i].val);
    for (std::size_t i = 1; i < tbl.d3.size(); ++i) assert(tbl.d3[i - 1].val < tbl.d3[i].val);

    // Exact replay on ALL D1, sampled D2, and sampled D3 (including both kind=0 and kind=1).
    for (std::size_t i = 0; i < tbl.d1.size(); ++i) {
        assert(tbl.find_bank(tbl.d1[i].val) < 0);
        assert(tbl.find_d1(tbl.d1[i].val) == static_cast<int>(i));
        std::vector<Instruction> ins;
        int r = tbl.emit_expr({ExprLevel::D1, static_cast<uint32_t>(i), tbl.d1[i].val}, scratch[0], scratch[1], ins);
        assert(ins.size() == 1);
        assert(replay_snippet(b_vals, b_regs, p.value_limit, ins, r) == tbl.d1[i].val);
    }

    const std::size_t d2_step = std::max<std::size_t>(1, tbl.d2.size() / 1000);
    for (std::size_t i = 0; i < tbl.d2.size(); i += d2_step) {
        assert(tbl.find_bank(tbl.d2[i].val) < 0);
        assert(tbl.find_d1(tbl.d2[i].val) < 0);
        assert(tbl.find_d2(tbl.d2[i].val) == static_cast<int>(i));
        std::vector<Instruction> ins;
        int r = tbl.emit_expr({ExprLevel::D2, static_cast<uint32_t>(i), tbl.d2[i].val}, scratch[0], scratch[1], ins);
        assert(ins.size() == 2);
        assert(replay_snippet(b_vals, b_regs, p.value_limit, ins, r) == tbl.d2[i].val);
    }

    const std::size_t d3_step = std::max<std::size_t>(1, tbl.d3.size() / 3000);
    int seen_k0 = 0, seen_k1 = 0;
    for (std::size_t i = 0; i < tbl.d3.size(); i += d3_step) {
        assert(tbl.find_bank(tbl.d3[i].val) < 0);
        assert(tbl.find_d1(tbl.d3[i].val) < 0);
        assert(tbl.find_d2(tbl.d3[i].val) < 0);
        assert(tbl.find_d3(tbl.d3[i].val) == static_cast<int64_t>(i));
        if (tbl.d3[i].is_d1_d1()) ++seen_k1;
        else ++seen_k0;
        std::vector<Instruction> ins;
        int r = tbl.emit_expr({ExprLevel::D3, static_cast<uint32_t>(i), tbl.d3[i].val}, scratch[0], scratch[1], ins);
        assert(ins.size() == 3);
        assert(replay_snippet(b_vals, b_regs, p.value_limit, ins, r) == tbl.d3[i].val);
    }
    assert(seen_k0 > 0 && seen_k1 > 0);
    std::cout << "[PASS] test_d3_table_and_recipes (|D1|=" << tbl.d1.size()
              << " |D2|=" << tbl.d2.size() << " |D3|=" << tbl.d3.size()
              << " k0=" << seen_k0 << " k1=" << seen_k1 << ")\n";
}

void test_mitm_templates() {
    Puzzle p;
    p.id = "unit_mitm";
    p.starting_values = {13, 37, 101};
    p.targets = {1};
    p.value_limit = 1000000000000000000ULL;
    p.registers = 48;

    std::vector<uint64_t> b_vals;
    std::vector<int> b_regs, scratch;
    std::array<uint64_t, kMaxRegisters> shadow{};
    std::unordered_set<uint64_t> cov;
    RollingEngine::build_multiscale_bank(p, 18, 7, b_vals, b_regs, scratch, shadow, cov);

    D3Table tbl;
    tbl.build(b_vals, b_regs, p.value_limit, 3000000, true, 2);
    SearchParams sp;

    // Pick synthetic targets guaranteed to be reachable by specific templates & verify replay!
    const uint64_t x3 = tbl.d3[tbl.d3.size() / 2].val;
    const uint64_t y3 = tbl.d3[tbl.d3.size() / 3].val;
    const uint64_t y2 = tbl.d2[tbl.d2.size() / 2].val;
    const uint64_t bm = b_vals[5];

    std::vector<uint64_t> probe_targets;
    if (x3 + y3 <= p.value_limit) probe_targets.push_back(x3 + y3);  // D3 + D3
    if (static_cast<u128>(x3) * bm + y2 <= p.value_limit) probe_targets.push_back(x3 * bm + y2);  // (D3*B)+D2
    if (static_cast<u128>(x3) * bm + y3 <= p.value_limit) probe_targets.push_back(x3 * bm + y3);  // (D3*B)+D3
    // Also test a random 55-bit target via full tiered search + Horner fallback!
    probe_targets.push_back(29384756192837465ULL);

    for (uint64_t T : probe_targets) {
        TargetSolution sol;
        for (int tier = 0; tier <= 10; ++tier) {
            sol = search_target_at_cost(tbl, T, tier, scratch, sp);
            if (sol.found) break;
        }
        if (!sol.found) {
            sol = solve_horner_d3_fallback(tbl, T, scratch);
        }
        assert(sol.found);
        uint64_t got = replay_snippet(b_vals, b_regs, p.value_limit, sol.instructions, sol.result_reg);
        assert(got == T);
        if (sol.bonus_reg >= 0 && sol.bonus_val > 0) {
            uint64_t got_b = replay_snippet(b_vals, b_regs, p.value_limit, sol.instructions, sol.bonus_reg);
            assert(got_b == sol.bonus_val);
        }
    }

    // Explicitly test Horner fallback directly on a 60-bit prime!
    uint64_t prime60 = 999999999999999989ULL;
    auto hsol = solve_horner_d3_fallback(tbl, prime60, scratch);
    assert(hsol.found);
    assert(replay_snippet(b_vals, b_regs, p.value_limit, hsol.instructions, hsol.result_reg) == prime60);

    std::cout << "[PASS] test_mitm_templates\n";
}

void test_end_to_end_puzzles() {
    // 1. Tiny tight-register puzzle (12 registers!)
    {
        Puzzle p;
        p.id = "tiny_12reg";
        p.starting_values = {3, 7};
        p.targets = {101, 257, 997, 4093, 8191, 9999};
        p.value_limit = 10000;
        p.registers = 12;
        EngineConfig cfg;
        cfg.k_init = 8;
        cfg.k_max = 9;
        cfg.max_d3 = 500000;
        cfg.threads = 2;
        auto r = RollingEngine::solve(p, cfg);
        assert(r.valid);
        assert(r.peak_live_regs <= 12);
        auto vr = verify_exact(p, r.program);
        assert(vr.valid && vr.peak_live_regs <= 12);
        std::cout << "[PASS] end_to_end tiny_12reg ops=" << r.total_ops << " pk=" << r.peak_live_regs << "\n";
    }

    // 2. Medium 32-bit puzzle with 1 starting value
    {
        Puzzle p;
        p.id = "med_32b_1sv";
        p.starting_values = {73};
        p.value_limit = (1ULL << 32) - 1;
        p.registers = 48;
        std::mt19937_64 rng(2026);
        for (int i = 0; i < 10; ++i) {
            p.targets.push_back(1000000000ULL + (rng() % 3000000000ULL));
        }
        EngineConfig cfg;
        cfg.k_init = 20;
        cfg.k_max = 26;
        cfg.max_d3 = 1000000;
        cfg.threads = 2;
        auto r = RollingEngine::solve(p, cfg);
        assert(r.valid);
        assert(r.peak_live_regs <= 48);
        auto vr = verify_exact(p, r.program);
        assert(vr.valid && vr.peak_live_regs <= 48);
        std::cout << "[PASS] end_to_end med_32b_1sv ops=" << r.total_ops << " pk=" << r.peak_live_regs << "\n";
    }

    // 3. Hard 60-bit puzzle with 1 starting value and tight value_limit == max(targets)!
    {
        Puzzle p;
        p.id = "hard_60b_tight";
        p.starting_values = {1569};
        p.value_limit = 999888777666555444ULL;
        p.registers = 48;
        std::mt19937_64 rng(9999);
        p.targets.push_back(p.value_limit);  // exact ceiling hit!
        for (int i = 0; i < 7; ++i) {
            p.targets.push_back(100000000000000000ULL + (rng() % 890000000000000000ULL));
        }
        EngineConfig cfg;
        cfg.k_init = 22;
        cfg.k_max = 28;
        cfg.max_d3 = 1500000;
        cfg.threads = 2;
        cfg.search_params.d3_b_d2_window = 4000;
        cfg.search_params.d3_b_d3_window = 2000;
        auto r = RollingEngine::solve(p, cfg);
        assert(r.valid);
        assert(r.peak_live_regs <= 48);
        auto vr = verify_exact(p, r.program);
        assert(vr.valid && vr.peak_live_regs <= 48);
        std::cout << "[PASS] end_to_end hard_60b_tight ops=" << r.total_ops << " pk=" << r.peak_live_regs << "\n";
    }
}

}  // namespace

int main() {
    test_arithmetic_rules();
    test_factorization();
    test_d3_table_and_recipes();
    test_mitm_templates();
    test_end_to_end_puzzles();
    std::cout << "ALL D3-ROLLING-SYNTH TESTS PASSED!\n";
    return 0;
}
