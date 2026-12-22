// Clean-room unit tests for cpp/struct_decomp_v2 (Stages 1 and 3).
// Executed remotely on private Kaggle CPU kernel with -Wall -Wextra -Wpedantic -Werror.

#include "common.hpp"
#include "hypergraph_extract.hpp"
#include "tail_compress.hpp"

#include <cassert>
#include <iostream>
#include <unordered_set>

static void test_stage1_monomial_and_rational() {
    // Synthetic structured puzzle combining:
    //   - 2 latent atoms A = 12345, B = 23457
    //   - degree-2 & degree-3 monomials A^2, A*B, B^2, A^2*B
    //   - rational relations q * T_j - p * T_i = r
    sd2::PuzzleData pz;
    pz.id = "synth_struct_1";
    pz.starts = {5, 11, 17};
    uint64_t A = 12345ULL;
    uint64_t B = 23457ULL;
    pz.targets = {
        A * A + 13ULL,
        A * B - 7ULL,
        B * B + 21ULL,
        3ULL * A * A + 5ULL,
        5ULL * A * B - 11ULL,
        2ULL * (A * A * B) + 17ULL,
        (7ULL * (A * B)) / 3ULL + 4ULL,
        12ULL * A * A - 11ULL,
    };
    std::sort(pz.targets.begin(), pz.targets.end());
    pz.raw_targets = pz.targets;
    pz.value_limit = 1000000000000000ULL;
    pz.registers = 48;

    auto hg = sd2::extract_puzzle_hypergraph(pz, 42ULL);
    assert(hg.nodes.size() > pz.starts.size() + pz.targets.size());
    assert(hg.edges.size() > pz.targets.size() * 2);
    assert(hg.rat_pairs_found >= 1);

    // Check that atom A or B or monomial A*A was discovered as a candidate hub!
    std::unordered_set<uint64_t> nvals;
    for (const auto& n : hg.nodes) nvals.insert(n.val);
    assert(nvals.count(A) || nvals.count(B) || nvals.count(A * A));

    std::cout << "[PASS] test_stage1_monomial_and_rational: nodes=" << hg.nodes.size()
              << " edges=" << hg.edges.size()
              << " rat=" << hg.rat_pairs_found
              << " d2m=" << hg.deg2_monomials
              << " d3m=" << hg.deg3_monomials << "\n";
}

static void test_stage3_compile_and_d4_tail_compress() {
    sd2::PuzzleData pz;
    pz.id = "synth_tail_1";
    pz.starts = {4, 7, 13};
    // Targets reachable cleanly, plus one target intentionally constructed via a bloated path
    // that admits a 3-op balanced (a+b)*(c+d) rewrite!
    uint64_t t0 = 1001ULL;     // 7 * 11 * 13
    uint64_t t1 = 10010ULL;    // 10 * t0
    uint64_t t2 = (1001ULL + 13ULL) * (10010ULL - 7ULL);  // balanced d=3 from {1001, 10010, 13, 7}!
    uint64_t t3 = (1001ULL * 4ULL + 10010ULL) / 2ULL;     // exact-div d<=3
    pz.targets = {t0, t1, t2, t3};
    std::sort(pz.targets.begin(), pz.targets.end());
    pz.raw_targets = pz.targets;
    pz.value_limit = 1000000000000ULL;
    pz.registers = 48;

    // Build a valid but bloated initial value set (fallback synthesis for t2)
    sd2::SelectedBasin b;
    b.tag = "unit_test_basin";
    b.consts = {10, 2, 11};
    // Only give fallback edges so t2 gets binary-synthesized (~24 ops) before d<=4 tail compression!
    for (uint64_t t : pz.targets) {
        sd2::SelectedEdge e;
        e.dst_val = t;
        e.kind = sd2::EdgeKind::Fallback;
        b.edges.push_back(e);
    }

    auto co = sd2::compile_selected_basin(pz, b);
    assert(co.valid);
    int pre_ops = co.ops;

    int sh = 0, ph = 0;
    auto comp = sd2::compress_tails_d4(pz, co, sh, ph);
    assert(comp.valid);
    assert(comp.ops < pre_ops);  // d<=4 exact tail compression MUST strictly compress bloated t2!

    std::cout << "[PASS] test_stage3_compile_and_d4_tail_compress: pre=" << pre_ops
              << " post=" << comp.ops << " single_hits=" << sh << " pair_hits=" << ph << "\n";
}

int main() {
    test_stage1_monomial_and_rational();
    test_stage3_compile_and_d4_tail_compress();
    std::cout << "ALL STRUCT_DECOMP_V2 UNIT TESTS PASSED!\n";
    return 0;
}
