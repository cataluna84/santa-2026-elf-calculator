// Clean-room C++20 unit tests for Wave 45B SM-Hub-LNS.

#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "sm_beam.hpp"
#include "sm_dag.hpp"
#include "sm_engine.hpp"
#include "sm_algebra.hpp"
#include "sm_arith.hpp"
#include "sm_matcher.hpp"
#include "verifier.hpp"

namespace {

int g_fail = 0;
int g_pass = 0;

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            ++g_fail;                                                  \
            std::cerr << "FAIL line " << __LINE__ << ": " #cond "\n"; \
        } else {                                                       \
            ++g_pass;                                                  \
        }                                                              \
    } while (0)

void test_eval_op() {
    uint64_t out = 0;
    CHECK(sm_hub::eval_op(sm_hub::OP_ADD, 5, 7, 100, out) && out == 12);
    CHECK(!sm_hub::eval_op(sm_hub::OP_ADD, 100, 1, 100, out));       // 101 > limit
    CHECK(sm_hub::eval_op(sm_hub::OP_SUB, 10, 3, 100, out) && out == 7);
    CHECK(!sm_hub::eval_op(sm_hub::OP_SUB, 3, 3, 100, out));          // requires a > b
    CHECK(sm_hub::eval_op(sm_hub::OP_MUL, 10, 10, 100, out) && out == 100);
    CHECK(!sm_hub::eval_op(sm_hub::OP_MUL, 1000000000000ULL, 1000000000000ULL,
                          1000000000000000000ULL, out));  // 128-bit overflow check
    CHECK(sm_hub::eval_op(sm_hub::OP_MUL, 1000000000ULL, 1000000000ULL,
                         1000000000000000000ULL, out) && out == 1000000000000000000ULL);
    CHECK(sm_hub::eval_op(sm_hub::OP_DIV, 12, 4, 100, out) && out == 3);
    CHECK(!sm_hub::eval_op(sm_hub::OP_DIV, 13, 4, 100, out));        // inexact division
    CHECK(!sm_hub::eval_op(sm_hub::OP_DIV, 4, 0, 100, out));         // zero divisor
    CHECK(sm_hub::u64_gcd(2 * 3 * 5 * 7, 3 * 5 * 11) == 15);
    CHECK(sm_hub::isqrt_u64(99) == 9);
    CHECK(sm_hub::isqrt_u64(100) == 10);
    CHECK(sm_hub::isqrt_u64(1000000000000000000ULL) == 1000000000ULL);
    CHECK(sm_hub::bit_len(255) == 8);
}

void test_flat_map() {
    sm_hub::FlatU64Map<int> m;
    m.init_capacity(16);
    CHECK(m.empty());
    CHECK(m.insert_if_absent(42, 1));
    CHECK(!m.insert_if_absent(42, 2));  // duplicate rejected
    const int* v = m.find(42);
    CHECK(v != nullptr && *v == 1);
    CHECK(m.size() == 1);
    m.insert_or_assign(42, 7);
    v = m.find(42);
    CHECK(v != nullptr && *v == 7);
    // Force repeated rehash growth with distinct keys
    for (uint64_t k = 1U; k <= 5000U; ++k) {
        m.insert_if_absent(k * 1000003ULL, static_cast<int>(k));
    }
    CHECK(m.size() == 5001);
    CHECK(m.contains(42));
    for (uint64_t k = 1U; k <= 5000U; ++k) {
        const int* vv = m.find(k * 1000003ULL);
        CHECK(vv != nullptr && *vv == static_cast<int>(k));
    }
    CHECK(m.find(999999999999ULL) == nullptr);
    m.clear();
    CHECK(m.empty() && !m.contains(42));
}

// Synthetic shared-style puzzle: starts {2,3}, targets {5,35,77}, wasteful 7-op Head.
//   op1: 5  = 2+3        (target)
//   op2: 6  = 2*3
//   op3: 30 = 6*5
//   op4: 35 = 30+5       (target)
//   op5: 7  = 5+2
//   op6: 11 = 6+5
//   op7: 77 = 11*7       (target)
santa2026::Puzzle make_test_puzzle() {
    santa2026::Puzzle p{};
    p.id = "sm_test";
    p.starting_values = {2, 3};
    p.targets = {5, 35, 77};
    p.value_limit = 100000;
    p.registers = 48;
    return p;
}

std::vector<santa2026::Instruction> make_test_head() {
    using I = santa2026::Instruction;
    return {
        I{'+', 0, 1, 2},   // 5  = 2+3
        I{'*', 0, 1, 3},   // 6  = 2*3
        I{'*', 3, 2, 4},   // 30 = 6*5
        I{'+', 4, 2, 5},   // 35 = 30+5
        I{'+', 2, 0, 6},   // 7  = 5+2
        I{'+', 3, 2, 7},   // 11 = 6+5
        I{'*', 7, 6, 8},   // 77 = 11*7
    };
}

void test_value_dag_and_dce() {
    const santa2026::Puzzle p = make_test_puzzle();
    const auto head = make_test_head();
    santa2026::VerifyResult hv = santa2026::verify_program(p, head, true);
    CHECK(hv.valid);
    CHECK(hv.length == 7);

    sm_hub::ValueDag dag;
    CHECK(sm_hub::build_value_dag(p, head, dag));
    CHECK(dag.num_ops() == 7);
    CHECK(dag.num_missing_targets() == 3);
    CHECK(dag.missing_targets.size() == 3U);

    // Exclusive ops per target: 5 -> 0, 35 -> {30,35} = 2, 77 -> {7,11,77} = 3
    int e5 = -1, e35 = -1, e77 = -1;
    for (std::size_t i = 0U; i < dag.missing_targets.size(); ++i) {
        if (dag.missing_targets[i] == 5ULL) e5 = dag.target_excl_ops[i];
        if (dag.missing_targets[i] == 35ULL) e35 = dag.target_excl_ops[i];
        if (dag.missing_targets[i] == 77ULL) e77 = dag.target_excl_ops[i];
    }
    CHECK(e5 == 0);
    CHECK(e35 == 2);
    CHECK(e77 == 3);

    // Ripping {35,77} must free exactly 6 ops (all but op1) and keep exactly op1.
    uint64_t rip_mask = 0ULL;
    for (std::size_t i = 0U; i < dag.missing_targets.size(); ++i) {
        if (dag.missing_targets[i] == 35ULL || dag.missing_targets[i] == 77ULL) {
            rip_mask |= (uint64_t{1} << i);
        }
    }
    CHECK(dag.count_freed_ops(rip_mask) == 6);
    const sm_hub::KeptDag kept = sm_hub::dce_rip_targets(dag, rip_mask);
    CHECK(kept.num_ops() == 1);
    CHECK(kept.freed_ops == 6);
    CHECK(kept.ripped_targets.size() == 2U);
    // 5 must remain available in the kept value pool
    bool has5 = false;
    for (uint64_t v : kept.kept_values) has5 = has5 || (v == 5ULL);
    CHECK(has5);

    // Ripping everything frees all 7 ops
    const uint64_t all_mask = (uint64_t{1} << 3U) - 1ULL;
    CHECK(dag.count_freed_ops(all_mask) == 7);
}

void test_pool_index_recipes() {
    // Pool {2,3,5}: D1 = {1,4,6,7,8,9,10,15,25}
    {
        sm_hub::ExactPoolIndex idx;
        idx.build({2, 3, 5}, {}, {}, 100000U, 28U, 90000U, true);
        CHECK(idx.d1_map.contains(6));    // 2*3
        CHECK(idx.d1_map.contains(15));   // 3*5
        CHECK(idx.d1_map.contains(1));    // v/v
        CHECK(idx.d1_map.contains(7));     // 2+5
        CHECK(!idx.d1_map.contains(5));    // in V
        std::vector<sm_hub::OpStep> s;
        int c = 99;
        CHECK(idx.find_best_recipe(12, 5, s, c) && c == 2);   // 12 = 6*2
        CHECK(idx.find_best_recipe(30, 5, s, c) && c == 2);  // 30 = 15*2
        CHECK(idx.find_best_recipe(50, 5, s, c) && c == 2);   // 50 = 25*2
        CHECK(idx.find_best_recipe(49, 5, s, c) && c == 2);   // 49 = 7*7
        CHECK(idx.find_best_recipe(75, 5, s, c) && c == 2);   // 75 = 15*5
    }
    // Pool {13,17}: 222 = 221+1 (D1 op D1 -> cost 3), 3783 = 3757+26 (D2 op D1 -> 4),
    // 3809 = 3757+52 (D2 op D2 -> 5)
    {
        sm_hub::ExactPoolIndex idx;
        idx.build({13, 17}, {}, {}, 1000000U, 28U, 90000U, true);
        std::vector<sm_hub::OpStep> s;
        int c = 99;
        CHECK(idx.find_best_recipe(222, 5, s, c) && c == 3);
        CHECK(idx.find_best_recipe(3783, 5, s, c) && c == 4);
        CHECK(idx.find_best_recipe(3809, 5, s, c) && c == 5);
    }
    // QR overshoot: pool {7,11,3}: 80 = 77+3, 74 = 77-3 (both cost 2)
    {
        sm_hub::ExactPoolIndex idx;
        idx.build({3, 7, 11}, {}, {}, 1000000U, 28U, 90000U, true);
        std::vector<sm_hub::OpStep> s;
        int c = 99;
        CHECK(idx.find_best_recipe(80, 5, s, c) && c == 2);
        CHECK(idx.find_best_recipe(74, 5, s, c) && c == 2);
        // Div lift: 25 = 125/5 with 125 = 25*5 -> cost 2
        sm_hub::ExactPoolIndex idx2;
        idx2.build({2, 5}, {}, {}, 1000000U, 28U, 90000U, true);
        CHECK(idx2.find_best_recipe(25, 5, s, c) && c == 1);   // 25 = 5*5 (D1)
        CHECK(idx2.find_best_recipe(125, 5, s, c) && c == 2);  // 125 = 25*5
    }
}

void test_algebraic_anchors() {
    sm_hub::ExactPoolIndex idx;
    idx.build({2, 5}, {}, {100, 150, 250}, 1000000U, 28U, 90000U, true);
    uint64_t tested = 0;
    const auto anchors = sm_hub::discover_algebraic_anchors(idx, {100, 150, 250}, 5U, 3, &tested);
    CHECK(!anchors.empty());
    CHECK(anchors[0].val == 50);             // gcd(100,150,250-pairs) = 50
    CHECK(anchors[0].targets_helped >= 2);
    CHECK(anchors[0].build_cost <= 3);
    CHECK(tested > 0);
}

void test_beam_and_packer() {
    const santa2026::Puzzle p = make_test_puzzle();
    const auto head = make_test_head();
    sm_hub::ValueDag dag;
    CHECK(sm_hub::build_value_dag(p, head, dag));

    uint64_t rip_mask = 0ULL;
    for (std::size_t i = 0U; i < dag.missing_targets.size(); ++i) {
        if (dag.missing_targets[i] == 35ULL || dag.missing_targets[i] == 77ULL) {
            rip_mask |= (uint64_t{1} << i);
        }
    }
    const sm_hub::KeptDag kept = sm_hub::dce_rip_targets(dag, rip_mask);
    CHECK(kept.freed_ops == 6);

    sm_hub::ExactPoolIndex idx;
    idx.build(kept.kept_values, kept.ripped_targets, {}, dag.limit, 28U, 90000U, true);
    const auto anchors = sm_hub::discover_algebraic_anchors(idx, kept.ripped_targets, 5U, 3, nullptr);
    CHECK(!anchors.empty());  // gcd(35,77) = 7 must be discoverable

    sm_hub::BeamConfig bcfg{};
    bcfg.budget_ops = kept.freed_ops - 1;  // 5
    bcfg.beam_width = 32;
    bcfg.max_recipe_ops = 6;
    std::mt19937_64 rng(12345);
    const sm_hub::BeamResult br =
        sm_hub::run_multi_target_beam(idx, anchors, kept.ripped_targets, bcfg, rng, nullptr);
    CHECK(br.complete);
    CHECK(br.ops_used <= 5);  // 35 = 7*5 (2 ops) + 77 = 15*5+2 (3 ops)

    std::vector<santa2026::Instruction> prog;
    santa2026::VerifyResult vr;
    CHECK(sm_hub::pack_dag_with_steps(p, kept, br.steps, 4242, prog, vr));
    CHECK(vr.valid);
    CHECK(vr.peak_live_regs <= p.registers);
    CHECK(vr.length <= 6);  // 1 kept op + at most 5 new ops
    CHECK(vr.targets_covered == vr.targets_total);
}

void test_engine_end_to_end() {
    const santa2026::Puzzle p = make_test_puzzle();
    const auto head = make_test_head();

    sm_hub::EngineConfig cfg{};
    cfg.seconds = 5.0;
    cfg.threads = 1;
    cfg.beam_width = 32;
    cfg.max_recipe_ops = 6;
    cfg.attempts_per_round = 6;
    cfg.seed = 777;

    std::vector<santa2026::Instruction> best;
    santa2026::VerifyResult vr;
    sm_hub::EngineReport rep;
    CHECK(sm_hub::run_sm_hub_lns(p, head, cfg, best, vr, rep));
    CHECK(vr.valid);
    CHECK(vr.targets_covered == vr.targets_total);
    CHECK(vr.peak_live_regs <= p.registers);
    // Head is 7 ops; 6 is provably achievable via any of the three rip kinds.
    CHECK(vr.length <= 6);
    CHECK(rep.rounds > 0);
    CHECK(rep.rip_attempts[0] + rep.rip_attempts[1] + rep.rip_attempts[2] > 0);
    std::cout << "  engine e2e: head=7 -> best=" << vr.length
              << " (pk=" << vr.peak_live_regs << ") rounds=" << rep.rounds
              << " improves=" << rep.improves
              << " anchors=" << rep.anchors_discovered << " anchor_wins=" << rep.anchor_wins
              << "\n";
}

void test_engine_no_regression_on_optimal() {
    // A puzzle whose Head is already optimal must return a valid, no-worse program.
    santa2026::Puzzle p{};
    p.id = "sm_opt";
    p.starting_values = {2, 3};
    p.targets = {5, 6};
    p.value_limit = 1000;
    p.registers = 48;
    using I = santa2026::Instruction;
    const std::vector<I> head = {
        I{'+', 0, 1, 2},  // 5 = 2+3
        I{'*', 0, 1, 3},  // 6 = 2*3
    };
    sm_hub::EngineConfig cfg{};
    cfg.seconds = 2.0;
    cfg.threads = 1;
    cfg.beam_width = 16;
    cfg.attempts_per_round = 4;
    cfg.seed = 99;
    std::vector<santa2026::Instruction> best;
    santa2026::VerifyResult vr;
    sm_hub::EngineReport rep;
    CHECK(sm_hub::run_sm_hub_lns(p, head, cfg, best, vr, rep));
    CHECK(vr.valid);
    CHECK(vr.length <= 2);
    CHECK(vr.targets_covered == vr.targets_total);
}

}  // namespace

int main() {
    test_eval_op();
    test_flat_map();
    test_value_dag_and_dce();
    test_pool_index_recipes();
    test_algebraic_anchors();
    test_beam_and_packer();
    test_engine_end_to_end();
    test_engine_no_regression_on_optimal();

    std::cout << "SM-Hub-LNS unit tests: " << g_pass << " passed, " << g_fail << " failed\n";
    return (g_fail == 0) ? 0 : 1;
}
