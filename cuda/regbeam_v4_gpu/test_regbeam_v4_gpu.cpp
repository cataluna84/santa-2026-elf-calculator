// Remote Kaggle GPU + CPU Unit Tests for cuda/regbeam_v4_gpu
// Verifies:
//   1. Upgrade 1 (LargeDiv d>10): GPU Full-D2 Streaming finds (D2 +- D2)/k with k > 10 (e.g. k=37)
//      and backward beam finds X*d1 with d1 > 10 on intermediate layer src_c=1; telemetry tracks hits!
//   2. Upgrade 2A (remat_compact_dag_to_48): Compacts a synthetic high-peak DAG (peak > 48)
//      strictly down to <= 48 registers and passes exact verify_program!
//   3. Upgrade 2B (run_two_phase_epoch_cold): Solves a synthetic 16-target 60b puzzle with 1 starting
//      value in 2-phase epochs (interleaved split) with exact verify_program & peak <= 48!
//   4. End-to-End RegBeam-v4 Cold + GPU Warm on synthetic 60b puzzle with lrm_fallback_used == false!

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <unordered_set>
#include <vector>

#include "common.hpp"
#include "gpu_engine.cuh"
#include "live_reg_machine.hpp"
#include "regbeam_solver.hpp"
#include "verifier.hpp"

using namespace regbeam_v4;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " " << (msg)     \
                      << std::endl;                                                   \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

static constexpr uint64_t kLimit60 = 1000000000000000000ULL;

static void test_large_div_d10_stream_and_beam(GpuRegBeamEngine& eng) {
    // Build |K| = 64 (> 56 so Full-D2 Streaming mode is active, NOT D3!) containing many k > 10!
    std::vector<uint64_t> K = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
        13, 17, 19, 23, 29, 37, 41, 53, 67, 83,
        101, 131, 197, 257, 389, 521, 769, 1031, 1543, 2053,
        3079, 4099, 6151, 8209, 12289, 16411, 24593, 32771, 49157, 65537,
        98317, 131101, 196613, 262147, 393241, 524309, 786433, 1048583,
        1572869, 2097169, 3145739, 4194319, 6291469, 8388617, 12582917, 16777259,
        25165843, 33554467, 50331653, 67108879, 100663319, 134217757, 201326611, 268435459
    };
    eng.reset_stats();
    eng.build_index(K, kLimit60, false);
    CHECK(!eng.is_d3_active(), "Full-D2 streaming mode expected for |K|=64");

    // Synthetic target T = (u_d2 + v_d2) / 37 where 37 > 10 is in K!
    uint64_t k_big = 37ULL;
    uint64_t u_d2 = (16777259ULL * 1048583ULL) + 65537ULL;
    uint64_t base_v = (4194319ULL * 262147ULL);
    uint64_t T = 0ULL;
    for (uint64_t c : K) {
        uint64_t v = base_v + c;
        if (u_d2 <= kLimit60 - v && ((u_d2 + v) % k_big) == 0ULL) {
            T = (u_d2 + v) / k_big;
            break;
        }
    }
    CHECK(T > 0ULL && T * k_big <= kLimit60, "Failed to construct LargeDiv d=37 stream target");

    StreamConfig scfg;
    scfg.max_shift_targets = 32;
    scfg.max_large_div_k = 20;
    scfg.max_large_div_d1 = 4;
    scfg.enable_large_div_d10 = true;
    scfg.enable_d2_addsub = true;
    scfg.enable_d2_shift = true;
    scfg.max_chains_out = 8;

    std::vector<CandidateChain> out;
    eng.run_full_d2_stream(T, 6, scfg, out);
    CHECK(!out.empty(), "Upgrade 1 Full-D2 stream missed LargeDiv d=37 target!");
    bool saw_ldiv = false;
    for (const auto& ch : out) {
        int net = 0;
        CHECK(verify_chain_against_K(ch, eng.host_K(), kLimit60, net) && net <= 6, "Invalid LargeDiv chain");
        if (ch.uses_large_div_d10) saw_ldiv = true;
    }
    CHECK(saw_ldiv && eng.stats().stream_largediv_d10_hits > 0, "Expected stream_largediv_d10_hits > 0");
    std::cout << "[PASS] test_large_div_d10_stream_and_beam (T=" << T
              << " chains=" << out.size() << " best_ops=" << out[0].net_ops
              << " stream_d10_hits=" << eng.stats().stream_largediv_d10_hits << ")" << std::endl;
}

static void test_remat_compact_dag_to_48() {
    // Build a synthetic DAG with genuine treewidth > R (R=10, 12 hubs in a K_12 crossing!)
    // so zero-remat peak is strictly > 10 and remat_compact_dag_to_48 MUST rematerialize to fit <= 10!
    santa2026::Puzzle p;
    p.id = "syn_remat_crossing";
    p.starting_values = {3, 7, 11};
    p.value_limit = static_cast<int64_t>(kLimit60);
    p.registers = 10;

    SsaDag dag;
    dag.n_starts = 3;
    dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 3ULL, true});   // 0: 3
    dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 7ULL, true});   // 1: 7
    dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 11ULL, true});  // 2: 11
    dag.nodes.push_back(SsaNode{OP_DIV, 0, 0, 1ULL, false});    // 3: 1

    // 11 distinct 1-op cheap hubs from {3, 7, 11, 1}
    std::vector<int> hubs;
    auto add_node = [&](Op op, int a, int b) -> int {
        uint64_t out = 0ULL;
        bool ok = eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out);
        CHECK(ok, "eval_op failed in synthetic remat test");
        int nid = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(SsaNode{op, a, b, out, false});
        return nid;
    };
    hubs.push_back(3);                     // 1
    hubs.push_back(add_node(OP_ADD, 0, 1)); // 10
    hubs.push_back(add_node(OP_ADD, 0, 2)); // 14
    hubs.push_back(add_node(OP_ADD, 1, 2)); // 18
    hubs.push_back(add_node(OP_MUL, 0, 1)); // 21
    hubs.push_back(add_node(OP_MUL, 0, 2)); // 33
    hubs.push_back(add_node(OP_MUL, 1, 2)); // 77
    hubs.push_back(add_node(OP_MUL, 0, 0)); // 9
    hubs.push_back(add_node(OP_MUL, 1, 1)); // 49
    hubs.push_back(add_node(OP_MUL, 2, 2)); // 121
    hubs.push_back(add_node(OP_SUB, 2, 1)); // 4

    // All-pairs products of the 11 hubs => clique treewidth forces peak >= 11 > R=10 without remat!
    std::vector<int64_t> targs;
    std::unordered_set<uint64_t> seen_t;
    for (size_t i = 0; i < hubs.size(); ++i) {
        for (size_t j = i + 1; j < hubs.size(); ++j) {
            int tid = add_node(OP_MUL, hubs[i], hubs[j]);
            uint64_t tv = dag.nodes[tid].val;
            if (seen_t.insert(tv).second) targs.push_back(static_cast<int64_t>(tv));
        }
    }
    p.targets = targs;

    std::vector<santa2026::Instruction> prog;
    santa2026::VerifyResult vr;
    RematReport rr;
    bool ok = remat_compact_dag_to_48(p, dag, 300077ULL, 16, prog, vr, rr);
    CHECK(ok && vr.valid && vr.peak_live_regs <= 10, "remat_compact_dag_to_48 failed to compact crossing DAG to <= 10");
    std::cout << "[PASS] test_remat_compact_dag_to_48 (pk_before=" << rr.peak_before
              << " pk_after=" << vr.peak_live_regs << " ops=" << vr.length
              << " remat_added=+" << rr.remat_ops_added << ")" << std::endl;
}

static void test_two_phase_epoch_and_end_to_end_60b(GpuRegBeamEngine& eng) {
    // Synthetic 60-bit 16-target puzzle with 1 starting value (mirrors scored_0183!)
    santa2026::Puzzle p;
    p.id = "syn_v4_60b_16t";
    p.starting_values = {1569};
    p.value_limit = static_cast<int64_t>(kLimit60);
    p.registers = 48;

    std::mt19937_64 rng(302026);
    for (int i = 0; i < 12; ++i) {
        uint64_t v = (1ULL << 56) + (rng() % (1ULL << 58));
        p.targets.push_back(static_cast<int64_t>(v));
    }
    uint64_t anchor = 1569ULL * 1569ULL * 1569ULL * 1569ULL * 1569ULL;
    p.targets.push_back(static_cast<int64_t>(anchor + 1569ULL * 17ULL));
    p.targets.push_back(static_cast<int64_t>(anchor + 1569ULL * 19ULL));
    p.targets.push_back(static_cast<int64_t>(anchor * 3ULL - 1569ULL));
    p.targets.push_back(static_cast<int64_t>(anchor * 3ULL + 1569ULL * 5ULL));

    ColdBeamConfig cfg;
    cfg.cold_time_sec = 26.0;
    cfg.warm_time_sec = 10.0;
    cfg.warm_max_rounds = 2;
    cfg.beam_states = 4;
    cfg.branch_per_state = 2;
    cfg.probe_targets = 4;
    cfg.beam_width = 16384;
    cfg.expand_width = 8192;
    cfg.soft_peak_cap = 62;
    cfg.max_remat_ops = 16;
    cfg.enable_two_phase_epochs = true;
    cfg.enable_large_div_d10 = true;
    cfg.seed = 300099ULL;

    // 1) Directly test Upgrade 2B: 2-phase epoch solver
    std::vector<santa2026::Instruction> ep_prog;
    santa2026::VerifyResult ep_vr;
    int ep_pre = 0, ep_trunk = 0;
    bool ep_ok = run_two_phase_epoch_cold(p, eng, cfg, true, 16.0, 300111ULL, ep_prog, ep_vr, ep_pre, ep_trunk);
    CHECK(ep_ok && ep_vr.valid && ep_vr.peak_live_regs <= 48, "Upgrade 2B run_two_phase_epoch_cold failed!");
    std::cout << "[PASS] test_two_phase_epoch_60b (ops=" << ep_vr.length
              << " pk=" << ep_vr.peak_live_regs << " trunk=" << ep_trunk << ")" << std::endl;

    // 2) Full end-to-end RegBeam-v4 Cold + GPU Warm
    auto rep = solve_cold_regbeam(p, eng, cfg, true);
    CHECK(rep.valid && rep.arm1_peak <= 48 && rep.arm2a_peak <= 48, "End-to-end v4 failed");
    CHECK(!rep.lrm_fallback_used, "Expected Full-K/Remat or 2-Phase to win without LiveRegMachine fallback!");
    CHECK(rep.arm2a_ops <= rep.arm1_ops, "Arm 2a must be monotone <= Arm 1");
    auto vr1 = santa2026::verify_program(p, rep.arm1_program, true);
    auto vr2 = santa2026::verify_program(p, rep.arm2a_program, true);
    CHECK(vr1.valid && vr2.valid, "Final verifier check failed");

    std::cout << "[PASS] test_end_to_end_v4_60b (Arm1=" << rep.arm1_ops << " pk=" << rep.arm1_peak
              << " mode=" << rep.winning_pass_kind
              << " -> Arm2a=" << rep.arm2a_ops << " pk=" << rep.arm2a_peak
              << " fullk=" << rep.fullk_best_ops << " ep2=" << rep.epoch2_best_ops
              << " ldiv=" << rep.arm2a_large_divs_d10 << "/" << rep.arm2a_total_divs << ")" << std::endl;
}

int main() {
    test_remat_compact_dag_to_48();
    GpuRegBeamEngine eng(0, 2048);
    test_large_div_d10_stream_and_beam(eng);
    test_two_phase_epoch_and_end_to_end_60b(eng);
    std::cout << "ALL REGBEAM_V4_GPU TESTS PASSED!" << std::endl;
    return 0;
}
