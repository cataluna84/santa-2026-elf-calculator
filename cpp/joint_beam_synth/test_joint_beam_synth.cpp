#include "beam_solver.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

void test_fast_log2() {
    require(jbs::fast_log2_u64(0) == 0.0f, "log2(0)");
    require(jbs::fast_log2_u64(1) == 0.0f, "log2(1)");
    require(jbs::fast_log2_p1(0) == 0.0f, "log2_p1(0)");
    require(std::abs(jbs::fast_log2_p1(std::numeric_limits<uint64_t>::max()) - 64.0f) < 1e-4f, "log2_p1(MAX)");

    uint64_t samples[] = {2, 3, 7, 15, 16, 1000, 1234567, (1ULL << 30) + 12345,
                          (1ULL << 50) + 987654321ULL, (1ULL << 60) - 1, std::numeric_limits<uint64_t>::max()};
    for (uint64_t x : samples) {
        double exact = std::log2(static_cast<double>(x));
        double approx = static_cast<double>(jbs::fast_log2_u64(x));
        require(std::abs(exact - approx) < 0.03, "fast_log2 accuracy");
    }
    std::cout << "[PASS] test_fast_log2\n";
}

void test_d_uni_properties() {
    const uint64_t T = (1ULL << 58) + 123456789ULL;
    require(jbs::d_uni(T, T, 1.25f) == 0.0f, "exact hit == 0");

    float d10 = jbs::d_uni(T, 1ULL << 10, 1.25f);
    float d25 = jbs::d_uni(T, 1ULL << 25, 1.25f);
    float d40 = jbs::d_uni(T, 1ULL << 40, 1.25f);
    float d55 = jbs::d_uni(T, 1ULL << 55, 1.25f);
    require(d10 > d25 && d25 > d40 && d40 > d55, "scale-climbing monotonicity");

    uint64_t div30 = (1ULL << 29) + 12345ULL;
    uint64_t T_mul = div30 * ((1ULL << 28) + 777ULL);
    float d_exact_div = jbs::d_uni(T_mul, div30, 1.25f);
    float d_non_div = jbs::d_uni(T_mul, div30 + 13ULL, 1.25f);
    require(d_exact_div + 15.0f < d_non_div, "exact divisor strongly preferred");

    uint64_t T_small = (1ULL << 50) + 17ULL;
    float d_mult3 = jbs::d_uni(T_small, T_small * 3ULL, 1.25f);
    require(d_mult3 < 3.0f, "exact multiple above T");

    uint64_t T_huge = std::numeric_limits<uint64_t>::max() - 5ULL;
    float d_huge = jbs::d_uni(T_huge, T_huge - 10ULL, 1.25f);
    require(d_huge > 0.0f && d_huge < 5.0f, "overflow safety near UINT64_MAX");
    std::cout << "[PASS] test_d_uni_properties\n";
}

void test_flat_val_map() {
    jbs::FlatValMap m;
    m.clear();
    require(m.insert(42, jbs::PackedRecipe{jbs::OP_ADD, 1, 2}), "insert 42");
    require(!m.insert(42, jbs::PackedRecipe{jbs::OP_MUL, 0, 1}), "dup ignored");
    jbs::PackedRecipe r{};
    require(m.find(42, r), "find 42");
    require(r.op == jbs::OP_ADD && r.i == 1 && r.j == 2, "recipe intact");
    require(!m.find(999, r), "missing 999");

    m.clear();
    require(!m.find(42, r), "cleared 42");
    require(m.insert(42, jbs::PackedRecipe{jbs::OP_SUB, 3, 1}), "reinsert 42");
    require(m.find(42, r) && r.op == jbs::OP_SUB && r.i == 3 && r.j == 1, "reinsert recipe");
    std::cout << "[PASS] test_flat_val_map\n";
}

void test_dce_and_dag_metrics() {
    jbs::Puzzle pz;
    pz.id = "synth_dag";
    pz.starting_values = {3, 5};
    pz.targets = {18, 75};
    pz.value_limit = 10000;
    pz.registers = 12;

    std::vector<jbs::Instr> prog = {
        {jbs::OP_MUL, 0, 1, 2}, // 15
        {jbs::OP_ADD, 0, 1, 5}, // 8 (dead)
        {jbs::OP_ADD, 2, 0, 3}, // 18
        {jbs::OP_MUL, 2, 1, 4}, // 75
    };
    auto vr0 = jbs::verify_program_strict(pz, prog);
    require(vr0.valid && vr0.dead_non_target_ops == 1, "vr0 dead op");

    auto pruned = jbs::eliminate_dead_code(pz, prog);
    require(pruned.size() == 3, "pruned len 3");
    auto vr1 = jbs::verify_program_strict(pz, pruned);
    require(vr1.valid && vr1.dead_non_target_ops == 0, "vr1 clean");

    auto dm = jbs::compute_dag_metrics(pz, pruned);
    require(dm.ops == 3 && dm.max_depth == 2 && dm.shared_computed_nodes == 1, "dag metrics exact");
    std::cout << "[PASS] test_dce_and_dag_metrics\n";
}

void test_d1_d2_harvest_exact() {
    jbs::Puzzle pz;
    pz.id = "d1_d2_exact";
    pz.starting_values = {6, 10, 15};
    // D1: 16 (6+10), 60 (6*10), 4 (10-6)
    // D2: 31 (16+15), 45 (60-15), 11 (15-4), 900 (60*15), 4 (60/15 already D1), 240 (16*15)
    pz.targets = {16, 60, 31, 45, 11, 900, 240};
    pz.value_limit = 100000;
    pz.registers = 48;

    jbs::SolverConfig cfg;
    cfg.pot.mode = jbs::ScoringMode::DeepHubBonus;
    cfg.beam_width = 16;
    cfg.max_steps = 30;
    cfg.seconds_budget = 5.0;
    cfg.threads = 2;
    cfg.run_portfolio = false;

    auto res = jbs::solve_puzzle_joint_beam(pz, cfg);
    auto vr = jbs::verify_program_strict(pz, res.program);
    require(res.valid && vr.valid, "d1_d2 valid");
    require(res.stats.beam_solved_targets == 7 && res.stats.fallback_targets == 0, "d1_d2 100% beam solved");
    require(res.stats.final_ops <= 9, "d1_d2 compact ops");
    std::cout << "[PASS] test_d1_d2_harvest_exact ops=" << res.stats.final_ops
              << " d1=" << res.stats.d1_harvests << " d2=" << res.stats.d2_harvests << "\n";
}

void test_shared_trunk_end_to_end() {
    jbs::Puzzle pz;
    pz.id = "synth_shared_46b";
    pz.starting_values = {7, 13, 19};
    uint64_t a = 7ULL * 19ULL;             // 133
    uint64_t b = a * a;                    // 17689
    uint64_t c = b * b;                    // 312900721
    uint64_t trunk = c * 13ULL;            // 4067709373 (~32b)
    uint64_t trunk2 = trunk * b;           // ~7.19e13 (~46b)
    pz.targets = {
        trunk + 7,
        trunk + 13,
        trunk - 19,
        trunk * 19,
        trunk2 + 13,
        trunk2 - 7,
        trunk2 + a,
        trunk2 + b,
    };
    pz.value_limit = (1ULL << 52);
    pz.registers = 48;

    for (auto mode : {jbs::ScoringMode::AddMulJoint, jbs::ScoringMode::DeepHubBonus}) {
        jbs::SolverConfig cfg;
        cfg.pot.mode = mode;
        cfg.beam_width = 24;
        cfg.max_steps = 120;
        cfg.seconds_budget = 8.0;
        cfg.threads = 2;
        cfg.run_portfolio = false;

        auto res = jbs::solve_puzzle_joint_beam(pz, cfg);
        auto vr = jbs::verify_program_strict(pz, res.program);
        require(res.valid && vr.valid, "shared trunk valid");
        require(vr.peak_live_regs <= 48, "shared trunk peak <= 48");
        require(res.stats.dag.max_depth >= 4, "shared trunk depth >= 4");
        require(res.stats.dag.shared_computed_nodes >= 1, "shared trunk has shared nodes");
        std::cout << "[PASS] test_shared_trunk ("
                  << (mode == jbs::ScoringMode::DeepHubBonus ? "deep_hub_bonus" : "add_mul_joint")
                  << ") ops=" << res.stats.final_ops
                  << " beam=" << res.stats.beam_solved_targets << "/" << pz.targets.size()
                  << " depth=" << res.stats.dag.max_depth
                  << " shared=" << res.stats.dag.shared_computed_pct << "%\n";
    }
}

void test_tight_registers_and_60b_ceiling() {
    jbs::Puzzle pz12;
    pz12.id = "tight_12reg";
    pz12.starting_values = {11, 29};
    pz12.targets = {
        11ULL,
        98765432101ULL,
        1234567890123ULL,
        5555555555555ULL,
    };
    pz12.value_limit = 10000000000000ULL;
    pz12.registers = 12;

    jbs::SolverConfig cfg12;
    cfg12.beam_width = 16;
    cfg12.active_cap = 44;
    cfg12.max_steps = 15;
    cfg12.seconds_budget = 4.0;
    cfg12.threads = 2;
    cfg12.run_portfolio = false;

    auto r12 = jbs::solve_puzzle_joint_beam(pz12, cfg12);
    auto vr12 = jbs::verify_program_strict(pz12, r12.program);
    require(r12.valid && vr12.valid, "tight 12reg valid");
    require(vr12.peak_live_regs <= 12, "tight 12reg peak <= 12");
    std::cout << "[PASS] test_tight_12reg ops=" << r12.stats.final_ops
              << " pk=" << vr12.peak_live_regs << " fb=" << r12.stats.fallback_targets << "\n";

    jbs::Puzzle pz60;
    pz60.id = "ceil_60b";
    pz60.starting_values = {7};
    const uint64_t vl = (1ULL << 60) - 1ULL;
    pz60.targets = {
        vl,
        vl - 123456789ULL,
        (1ULL << 59) + 31415926535897ULL,
        1ULL,
    };
    pz60.value_limit = vl;
    pz60.registers = 48;

    jbs::SolverConfig cfg60;
    cfg60.pot.mode = jbs::ScoringMode::DeepHubBonus;
    cfg60.beam_width = 16;
    cfg60.max_steps = 40;
    cfg60.seconds_budget = 5.0;
    cfg60.threads = 2;
    cfg60.run_portfolio = false;

    auto r60 = jbs::solve_puzzle_joint_beam(pz60, cfg60);
    auto vr60 = jbs::verify_program_strict(pz60, r60.program);
    require(r60.valid && vr60.valid, "ceil 60b valid");
    require(vr60.peak_live_regs <= 48, "ceil 60b peak <= 48");
    std::cout << "[PASS] test_60b_ceiling ops=" << r60.stats.final_ops
              << " pk=" << vr60.peak_live_regs << " fb=" << r60.stats.fallback_targets << "\n";
}

} // namespace

int main() {
    test_fast_log2();
    test_d_uni_properties();
    test_flat_val_map();
    test_dce_and_dag_metrics();
    test_d1_d2_harvest_exact();
    test_shared_trunk_end_to_end();
    test_tight_registers_and_60b_ceiling();
    std::cout << "ALL JOINT_BEAM_SYNTH TESTS PASSED!\n";
    return 0;
}
