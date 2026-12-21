#include "collapse_engine.hpp"
#include "cone_search.hpp"
#include "d3_table.hpp"
#include "exact_verify.hpp"
#include "io.hpp"
#include "types.hpp"
#include "warm_dag.hpp"

#include <cstdlib>
#include <iostream>
#include <vector>

using namespace d3wc;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_arithmetic_and_table() {
    std::cout << "[test] arithmetic, divisors, D1/D2/D3 table & bank_mask...\n";
    uint64_t out = 0;
    check(try_apply(Op::Add, 10, 20, 100, out) && out == 30, "add");
    check(!try_apply(Op::Add, 90, 20, 100, out), "add overflow");
    check(!try_apply(Op::Sub, 10, 10, 100, out), "sub equal rejected");
    check(try_apply(Op::Sub, 15, 10, 100, out) && out == 5, "sub");
    check(try_apply(Op::Mul, 1000000000ULL, 1000000000ULL, 1000000000000000000ULL, out) &&
          out == 1000000000000000000ULL, "mul 1e18 exact");
    check(!try_apply(Op::Mul, 1000000001ULL, 1000000000ULL, 1000000000000000000ULL, out), "mul overflow");
    check(!try_apply(Op::Div, 10, 3, 100, out), "div inexact");
    check(try_apply(Op::Div, 12, 3, 100, out) && out == 4, "div exact");

    // Pollard-Rho 60-bit composite
    uint64_t comp = 1000000007ULL * 1000000009ULL;
    auto divs = factor::enumerate_divisors(comp);
    check(divs.size() == 4, "semiprime has 4 divisors");

    // Build D3Table on small bank and verify sortedness, disjointness, and recipe replay.
    std::vector<uint64_t> bvals = {2, 3, 5, 7, 11, 13};
    std::vector<int> bnodes = {0, 1, 2, 3, 4, 5};
    D3Table tbl;
    tbl.build(bvals, bnodes, 1000000ULL, true, 5000000, true, 2);
    check(!tbl.d1.empty() && !tbl.d2.empty() && !tbl.d3.empty(), "tables non-empty");
    for (std::size_t i = 1; i < tbl.d1.size(); ++i) check(tbl.d1[i - 1].val < tbl.d1[i].val, "d1 sorted");
    for (std::size_t i = 1; i < tbl.d2.size(); ++i) check(tbl.d2[i - 1].val < tbl.d2[i].val, "d2 sorted");
    for (std::size_t i = 1; i < tbl.d3.size(); ++i) check(tbl.d3[i - 1].val < tbl.d3[i].val, "d3 sorted");

    // Verify D3 recipe replay & bank_mask on first 500 entries.
    for (std::size_t i = 0; i < std::min<std::size_t>(500, tbl.d3.size()); ++i) {
        ReplacementDag rd;
        int root = rd.emit_d3(tbl, static_cast<uint32_t>(i));
        check(root >= 0 && rd.nodes[static_cast<std::size_t>(root)].val == tbl.d3[i].val, "d3 replay val");
        check(tbl.find_d3(tbl.d3[i].val) == static_cast<int64_t>(i), "find_d3 exact");
        uint64_t m = tbl.mask_d3(static_cast<uint32_t>(i));
        check(m != 0ULL && (m >> bvals.size()) == 0ULL, "mask_d3 in range");
    }
}

void test_planted_target_and_hub_collapse() {
    std::cout << "[test] planted target cone collapse (D3, D3+-D2, D3+-D3, (D3*B)+-D2, (D3*B)+-D3) & hub collapse...\n";
    // Start values: {2, 3, 5, 7, 11, 13, 17, 19} -> registers 0..7
    Puzzle p;
    p.id = "unit_planted";
    p.starting_values = {2, 3, 5, 7, 11, 13, 17, 19};
    p.value_limit = 1000000000000000000ULL;
    p.registers = 48;

    // Planted target T1 = 19 * 17 * 13 * 11 = 46189 (reachable in 3 ops = D3!).
    // Bloated warm cone for T1: compute via 7 wasteful ops (cone size 7 -> should collapse to 3 ops!).
    // Planted internal hub H = 19 * 17 * 13 = 4199 (reachable in 2 ops = D2!), bloated into 6 ops,
    // then consumed by TWO targets T2 = H + 5 = 4204 and T3 = H + 7 = 4206!
    // Collapsing internal hub H saves 4 ops while preserving BOTH T2 and T3!
    const uint64_t T1 = 46189ULL;
    const uint64_t H = 4199ULL;
    const uint64_t T2 = H + 5ULL;
    const uint64_t T3 = H + 7ULL;
    p.targets = {T1, T2, T3};

    // Build valid bloated program for (T1, T2, T3):
    // regs: r0=2, r1=3, r2=5, r3=7, r4=11, r5=13, r6=17, r7=19
    std::vector<Instruction> init_prog = {
        // Bloated cone for H = 4199 (6 ops: 19*17=323, 323*13=4199 -> bloat via +2,+2,+2,+2 then -8):
        {Op::Mul, 7, 6, 8},   // r8 = 323
        {Op::Mul, 8, 5, 9},   // r9 = 4199
        {Op::Add, 9, 0, 10},  // r10 = 4201
        {Op::Add, 10, 0, 11}, // r11 = 4203
        {Op::Add, 11, 0, 12}, // r12 = 4205
        {Op::Sub, 12, 1, 13}, // r13 = 4202
        {Op::Sub, 13, 1, 14}, // r14 = 4199 (H! exclusive cone size 7!)
        // Consumers of H (r14):
        {Op::Add, 14, 2, 15}, // r15 = 4204 (T2)
        {Op::Add, 14, 3, 16}, // r16 = 4206 (T3)
        // Bloated cone for T1 = 46189 (exclusive cone size 7, independent of r14):
        {Op::Mul, 7, 6, 17},  // r17 = 323
        {Op::Mul, 17, 5, 18}, // r18 = 4199
        {Op::Mul, 18, 4, 19}, // r19 = 46189
        {Op::Add, 19, 0, 20}, // r20 = 46191
        {Op::Add, 20, 0, 21}, // r21 = 46193
        {Op::Sub, 21, 0, 22}, // r22 = 46191
        {Op::Sub, 22, 0, 23}, // r23 = 46189 (T1!)
    };
    auto iv = verify_exact(p, init_prog);
    check(iv.valid && iv.length == 16, "planted init valid");

    CollapseConfig cfg;
    cfg.max_bank = 44;
    cfg.min_cone = 3;
    cfg.seconds_per_puzzle = 30.0;
    cfg.num_threads = 2;

    auto res = run_warm_collapse(p, init_prog, cfg);
    check(res.valid, "collapsed program valid");
    std::cout << "  planted collapse: " << res.init_ops << " -> " << res.final_ops
              << " (delta=" << res.delta_ops << ", hub_wins=" << res.hub_wins
              << ", target_wins=" << res.target_wins << ")\n";
    // Optimal for {4199, 4204, 4206, 46189} from starts: 323, 4199, 4204, 4206, 46189 = 5 ops!
    check(res.final_ops <= 6, "collapsed both bloated target and bloated hub!");
    auto fv = verify_exact(p, res.program);
    check(fv.valid && fv.peak_live_regs <= p.registers, "final verify_exact ok");
}

void test_d3_addsub_d3_and_affine_templates() {
    std::cout << "[test] exact D3+-D3 and (D3*B)+-D2/D3 template firing...\n";
    Puzzle p;
    p.id = "unit_templates";
    p.starting_values = {3, 5, 7, 11, 13, 17, 19, 23};
    p.value_limit = 1000000000000000000ULL;
    p.registers = 48;

    // Build D3Table on starting values directly and craft targets guaranteed to be in D3+D3 and (D3*B)+D2!
    std::vector<int> bnodes = {0, 1, 2, 3, 4, 5, 6, 7};
    D3Table tbl;
    tbl.build(p.starting_values, bnodes, p.value_limit, true, 5000000, true, 2);
    check(tbl.d3.size() > 1000, "d3 big enough");

    // Pick a target T_7 = d3[a] + d3[b] where T_7 is NOT in B, D1, D2, D3:
    uint64_t T_7 = 0;
    for (std::size_t k = tbl.d3.size() - 1; k > 10; --k) {
        uint64_t x = tbl.d3[k].val;
        uint64_t y = tbl.d3[k - 7].val;
        if (static_cast<u128>(x) + y > p.value_limit) continue;
        uint64_t s = x + y;
        if (tbl.find_bank(s) < 0 && tbl.find_d1(s) < 0 && tbl.find_d2(s) < 0 && tbl.find_d3(s) < 0) {
            T_7 = s;
            break;
        }
    }
    check(T_7 > 0, "found T_7");

    // Build a dummy WarmDag with just starts + dummy 10-op cone for T_7 and run search_cone_replacements!
    WarmDag dummy;
    dummy.n_starts = 8;
    dummy.num_nodes = 9;
    dummy.value_limit = p.value_limit;
    dummy.vals = p.starting_values;
    dummy.vals.push_back(T_7);
    dummy.is_start.assign(9, 0);
    for (int i = 0; i < 8; ++i) dummy.is_start[static_cast<std::size_t>(i)] = 1;
    ConeInfo cone;
    cone.root = 8;
    cone.root_val = T_7;
    cone.cone_nodes = {8, 8, 8, 8, 8, 8, 8, 8, 8};  // pretend cone size 9
    cone.avail_nodes = {0, 1, 2, 3, 4, 5, 6, 7};

    ConeSearchConfig scfg;
    scfg.num_threads = 2;
    auto cands = search_cone_replacements(dummy, cone, tbl, 7, 0ULL, scfg);
    check(!cands.empty(), "found <=7-op replacement for T_7");
    // Verify candidate actually computes T_7!
    const auto& best = cands.front();
    check(best.root_ref >= 0 && best.nodes[static_cast<std::size_t>(best.root_ref)].val == T_7, "T_7 value exact");
    std::cout << "  T_7=" << T_7 << " matched by " << template_name(best.kind)
              << " with " << best.nodes.size() << " ops!\n";

    // Also exercise cost-8 OpenMP parallel affine search ((D3*B)+-D3) under ASan+UBSan!
    uint64_t T_8 = tbl.d3[tbl.d3.size() / 2].val * 19ULL + tbl.d3[tbl.d3.size() / 3].val;
    cone.root_val = T_8;
    cone.cone_nodes.assign(10, 8);
    auto cands8 = search_cone_replacements(dummy, cone, tbl, 8, 0ULL, scfg);
    check(!cands8.empty(), "found <=8-op replacement for T_8");
    check(cands8.front().root_ref >= 0 &&
          cands8.front().nodes[static_cast<std::size_t>(cands8.front().root_ref)].val == T_8,
          "T_8 value exact");
    std::cout << "  T_8=" << T_8 << " matched by " << template_name(cands8.front().kind)
              << " with " << cands8.front().nodes.size() << " ops!\n";

    // Also test 60-bit near-ceiling value_limit boundary!
    uint64_t vl60 = (1ULL << 60) - 1ULL;
    uint64_t a60 = vl60 - 12345ULL;
    uint64_t b60 = 12345ULL;
    uint64_t r60 = 0;
    check(try_apply(Op::Add, a60, b60, vl60, r60) && r60 == vl60, "60b exact ceiling add");
    check(!try_apply(Op::Add, a60, b60 + 1, vl60, r60), "60b ceiling + 1 rejected");
}

void test_tight_register_rejection() {
    std::cout << "[test] tight register-cap rejection safety...\n";
    // 6 starting values, registers = 6 (ZERO free scratch registers unless a start value dies!).
    // All 6 starting values are used AFTER a bloated chain, except start 0 is used only inside the chain.
    // Verify solver NEVER accepts an invalid program violating registers=6!
    Puzzle p;
    p.id = "unit_reg_cap";
    p.starting_values = {2, 3, 5, 7, 11, 13};
    p.value_limit = 1000000ULL;
    p.registers = 7;

    // r0..r5 are starts; r6 is the ONLY spare register!
    // Target 1 = 2+3+5+7+11+13 = 41 (uses all starts at end, keeping r0..r5 live until after r6 chain!)
    // Target 2 = (((2*2)*2)*2)*2 = 32 (bloated 5 ops using only r0 and r6!)
    p.targets = {32ULL, 41ULL};
    std::vector<Instruction> prog = {
        {Op::Add, 0, 0, 6},  // 4
        {Op::Add, 6, 6, 6},  // 8
        {Op::Add, 6, 6, 6},  // 16
        {Op::Add, 6, 6, 6},  // 32 (Target 2! 4-op exclusive cone)
        {Op::Add, 0, 1, 6},  // 5
        {Op::Add, 6, 2, 6},  // 10
        {Op::Add, 6, 3, 6},  // 17
        {Op::Add, 6, 4, 6},  // 28
        {Op::Add, 6, 5, 6},  // 41 (Target 1!)
    };
    auto iv = verify_exact(p, prog);
    check(iv.valid && iv.peak_live_regs <= 7, "reg-cap init valid");

    CollapseConfig cfg;
    cfg.max_bank = 44;
    cfg.min_cone = 3;
    cfg.seconds_per_puzzle = 10.0;
    cfg.num_threads = 2;

    auto res = run_warm_collapse(p, prog, cfg);
    check(res.valid, "reg-cap result valid");
    auto fv = verify_exact(p, res.program);
    check(fv.valid && fv.peak_live_regs <= 7 && fv.length <= iv.length, "reg-cap strictly respected");
    std::cout << "  reg-cap test: " << iv.length << " -> " << fv.length
              << " peak=" << fv.peak_live_regs << "/7 reg_rej=" << res.reg_rejects_total << "\n";
}

}  // namespace

int main() {
    test_arithmetic_and_table();
    test_planted_target_and_hub_collapse();
    test_d3_addsub_d3_and_affine_templates();
    test_tight_register_rejection();
    std::cout << "ALL D3 WARM-DAG CONE-COLLAPSE UNIT TESTS PASSED!\n";
    return 0;
}
