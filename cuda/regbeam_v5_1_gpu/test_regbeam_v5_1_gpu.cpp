// Remote Kaggle GPU + CPU Unit Tests for cuda/regbeam_v5_gpu (5/5 suites)
// Verifies:
//   1. Upgrade 2A (remat_compact_dag_to_48): Compacts synthetic high-peak crossing DAG to <= R.
//   2. Upgrade 1 (LargeDiv d>10): GPU Full-D2 Streaming finds (D2 +- D2)/k with k > 10 (k=37).
//   3. Upgrade 3 (v5 QR-Product-MITM T = u * q +- r):
//        - k_stream_qr_d1 finds 60-bit T1 = u_d1 * q_d2 + r_d1 (net <= 6, 0 FP)
//        - k_stream_qr_d2 finds 60-bit T2 = u_d2 * q_d2 - r_d1 (net <= 7, 0 FP)
//        - Shared-parent dedup finds 60-bit T3 = u_d2 * q_d2 + r_d2 sharing D1 parent (net == 6 < 8!)
//        - Multi-target run_batch_qr_stream finds all 3 targets simultaneously!
//   4. Upgrade 2B (run_two_phase_epoch_cold): Synthetic 16-target 60b puzzle with peak <= 48.
//   5. End-to-End RegBeam-v5 Cold + GPU Warm on synthetic 60b puzzle with QR-MITM ON!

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

using namespace regbeam_v5_1;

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
    scfg.enable_qr_d1 = false;
    scfg.enable_qr_d2 = false;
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

static void test_qr_product_mitm_60b(GpuRegBeamEngine& eng) {
    // Build |K| = 64 in Full-D2 mode (not D3) with diverse prime scales across 1..28 bits
    std::vector<uint64_t> K = {
        1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
        53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127,
        257, 521, 1031, 2053, 4099, 8209, 16411, 32771,
        65537, 131101, 262147, 524309, 1048583, 2097169, 4194319, 8388617,
        16777259, 33554467, 67108879, 134217757, 268435459, 400000009, 536870923, 700000001,
        900000011, 1073741827, 1500000001, 2000000011, 2500000001ULL, 3000000019ULL, 4000000007ULL, 5000000029ULL
    };
    eng.reset_stats();
    eng.build_index(K, kLimit60, false);
    CHECK(!eng.is_d3_active(), "Expected Full-D2 mode for QR-Product-MITM test");

    // Case 1 (k_stream_qr_d1): 60-bit T1 = u_d1 * q_d2 + r_d1 (u in D1, q in D2, r in D1, net <= 6!)
    uint64_t u1_d1 = 524309ULL * 1031ULL;                         // ~29b in D1
    uint64_t q1_d2 = (1048583ULL * 521ULL) + 65537ULL;            // ~29b in D2
    uint64_t r1_d1 = 67108879ULL + 32771ULL;                      // ~26b in D1 (< u1_d1)
    uint64_t T1 = u1_d1 * q1_d2 + r1_d1;
    CHECK(T1 > (1ULL << 57) && T1 <= kLimit60 && r1_d1 < u1_d1, "Invalid T1 construction");

    {
        QRConfig qcfg;
        qcfg.max_chains_out = 8;
        qcfg.strict_cap_ops = 6;
        qcfg.enable_qr_d1 = true;
        qcfg.enable_qr_d2 = false;
        qcfg.enable_d1_shifts = false;
        std::vector<CandidateChain> c1;
        eng.run_qr_stream_single(T1, 6, qcfg, c1);
        CHECK(!c1.empty(), "k_stream_qr_d1 missed 60-bit T1 = u_d1 * q_d2 + r_d1!");
        int best_net = 99;
        for (const auto& ch : c1) {
            int net = 0;
            CHECK(verify_chain_against_K(ch, eng.host_K(), kLimit60, net), "Invalid T1 QR chain");
            CHECK(net == ch.net_ops && net <= 6 && ch.is_qr, "Bad T1 QR net_ops");
            best_net = std::min(best_net, net);
        }
        CHECK(best_net <= 6 && eng.stats().qr_d1_hits > 0, "Expected QR-D1 hit <= 6 ops");
    }

    // Case 2 (k_stream_qr_d2): 60-bit T2 = u_d2 * q_d2 - r_d1 (u in D2, q in D2, r in D1, sign=1, net <= 7!)
    uint64_t u2_d2 = (1048583ULL * 257ULL) + 16411ULL;            // ~28b in D2
    uint64_t q2_d2 = (2097169ULL * 521ULL) - 8209ULL;             // ~30b in D2
    uint64_t r2_d1 = 33554467ULL + 4099ULL;                       // ~25b in D1 (< u2_d2)
    uint64_t T2 = u2_d2 * q2_d2 - r2_d1;
    CHECK(T2 > (1ULL << 57) && T2 <= kLimit60 && r2_d1 < u2_d2, "Invalid T2 construction");

    {
        QRConfig qcfg;
        qcfg.max_chains_out = 8;
        qcfg.strict_cap_ops = 7;
        qcfg.enable_qr_d1 = false;
        qcfg.enable_qr_d2 = true;
        std::vector<CandidateChain> c2;
        eng.run_qr_stream_single(T2, 7, qcfg, c2);
        CHECK(!c2.empty(), "k_stream_qr_d2 missed 60-bit T2 = u_d2 * q_d2 - r_d1!");
        int best_net = 99;
        for (const auto& ch : c2) {
            int net = 0;
            CHECK(verify_chain_against_K(ch, eng.host_K(), kLimit60, net), "Invalid T2 QR chain");
            CHECK(net == ch.net_ops && net <= 7 && ch.is_qr, "Bad T2 QR net_ops");
            best_net = std::min(best_net, net);
        }
        CHECK(best_net <= 7 && eng.stats().qr_d2_hits > 0, "Expected QR-D2 hit <= 7 ops");
    }

    // Case 3 (Shared-Parent Deduplication): T3 = u_d2 * q_d2 + r_d2 ALL sharing ONE D1 parent!
    // Unshared cost = 2 + 2 + 2 + 2 = 8 ops; exact parent dedup MUST compress to 6 net ops!
    uint64_t p_shared = 4194319ULL * 127ULL;                      // ~29b in D1 (1 op)
    uint64_t u3_d2 = p_shared + 65537ULL;                         // 1 extra op
    uint64_t q3_d2 = p_shared - 32771ULL;                         // 1 extra op
    uint64_t r3_d2 = p_shared / 127ULL;                           // wait: in K; make genuine D2 < u3_d2!
    r3_d2 = p_shared - 131101ULL;                                 // < u3_d2, shares p_shared (1 extra op)!
    uint64_t T3 = u3_d2 * q3_d2 + r3_d2;                          // ~58b, exact net_ops == 6!
    CHECK(T3 > (1ULL << 57) && T3 <= kLimit60 && r3_d2 < u3_d2, "Invalid T3 construction");

    {
        QRConfig qcfg;
        qcfg.max_chains_out = 8;
        qcfg.strict_cap_ops = 6;
        qcfg.enable_qr_d1 = false;
        qcfg.enable_qr_d2 = true;
        std::vector<CandidateChain> c3;
        eng.run_qr_stream_single(T3, 6, qcfg, c3);
        CHECK(!c3.empty(), "k_stream_qr_d2 + shared-parent dedup missed 6-op 60-bit T3!");
        int best_net = 99;
        for (const auto& ch : c3) {
            int net = 0;
            CHECK(verify_chain_against_K(ch, eng.host_K(), kLimit60, net), "Invalid T3 QR chain");
            CHECK(net == ch.net_ops && net <= 6, "Expected shared-parent dedup to hit <= 6 ops!");
            best_net = std::min(best_net, net);
        }
        CHECK(best_net == 6, "Expected exact 6 net ops for shared-parent D2*D2+D2!");
    }

    // Case 4 (Multi-Target Batch Mode): run_batch_qr_stream solves {T1, T2, T3} simultaneously!
    {
        QRConfig bcfg;
        bcfg.max_chains_out = 4;
        bcfg.strict_cap_ops = 7;
        bcfg.enable_qr_d1 = true;
        bcfg.enable_qr_d2 = true;
        std::vector<std::vector<CandidateChain>> bout;
        eng.run_batch_qr_stream({T1, T2, T3}, 7, bcfg, bout);
        CHECK(bout.size() == 3 && !bout[0].empty() && !bout[1].empty() && !bout[2].empty(),
              "run_batch_qr_stream missed one of {T1, T2, T3}!");
        for (int i = 0; i < 3; ++i) {
            int net = 0;
            CHECK(verify_chain_against_K(bout[i][0], eng.host_K(), kLimit60, net), "Batch QR verify failed");
        }
        CHECK(bout[0][0].net_ops <= 6 && bout[1][0].net_ops <= 7 && bout[2][0].net_ops <= 6,
              "Batch QR returned suboptimal net_ops");
    }

    std::cout << "[PASS] test_qr_product_mitm_60b (qr_d1_hits=" << eng.stats().qr_d1_hits
              << " qr_d2_hits=" << eng.stats().qr_d2_hits
              << " verified=" << eng.stats().qr_verified_chains
              << " d1_ms=" << eng.stats().qr_d1_ms
              << " d2_ms=" << eng.stats().qr_d2_ms << ")" << std::endl;
}

static void test_remat_compact_dag_to_48() {
    santa2026::Puzzle p;
    p.id = "syn_remat_crossing";
    p.starting_values = {3, 7, 11};
    p.value_limit = static_cast<int64_t>(kLimit60);
    p.registers = 10;

    SsaDag dag;
    dag.n_starts = 3;
    dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 3ULL, true});
    dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 7ULL, true});
    dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 11ULL, true});
    dag.nodes.push_back(SsaNode{OP_DIV, 0, 0, 1ULL, false});

    std::vector<int> hubs;
    auto add_node = [&](Op op, int a, int b) -> int {
        uint64_t out = 0ULL;
        bool ok = eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out);
        CHECK(ok, "eval_op failed in synthetic remat test");
        int nid = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(SsaNode{op, a, b, out, false});
        return nid;
    };
    hubs.push_back(3);
    hubs.push_back(add_node(OP_ADD, 0, 1));
    hubs.push_back(add_node(OP_ADD, 0, 2));
    hubs.push_back(add_node(OP_ADD, 1, 2));
    hubs.push_back(add_node(OP_MUL, 0, 1));
    hubs.push_back(add_node(OP_MUL, 0, 2));
    hubs.push_back(add_node(OP_MUL, 1, 2));
    hubs.push_back(add_node(OP_MUL, 0, 0));
    hubs.push_back(add_node(OP_MUL, 1, 1));
    hubs.push_back(add_node(OP_MUL, 2, 2));
    hubs.push_back(add_node(OP_SUB, 2, 1));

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
    CHECK(ok && vr.valid && vr.peak_live_regs <= 10, "remat_compact_dag_to_48 failed");
    std::cout << "[PASS] test_remat_compact_dag_to_48 (pk_before=" << rr.peak_before
              << " pk_after=" << vr.peak_live_regs << " ops=" << vr.length
              << " remat_added=+" << rr.remat_ops_added << ")" << std::endl;
}

static void test_two_phase_epoch_and_end_to_end_60b(GpuRegBeamEngine& eng) {
    santa2026::Puzzle p;
    p.id = "syn_v5_60b_16t";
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
    cfg.enable_qr_mitm = true;
    cfg.seed = 310099ULL;

    std::vector<santa2026::Instruction> ep_prog;
    santa2026::VerifyResult ep_vr;
    int ep_pre = 0, ep_trunk = 0, ep_qr = 0;
    bool ep_ok = run_two_phase_epoch_cold(p, eng, cfg, true, 16.0, 310111ULL, ep_prog, ep_vr, ep_pre, ep_trunk, &ep_qr);
    CHECK(ep_ok && ep_vr.valid && ep_vr.peak_live_regs <= 48, "Upgrade 2B run_two_phase_epoch_cold failed!");
    std::cout << "[PASS] test_two_phase_epoch_60b (ops=" << ep_vr.length
              << " pk=" << ep_vr.peak_live_regs << " trunk=" << ep_trunk << " qr_steps=" << ep_qr << ")" << std::endl;

    auto rep = solve_cold_regbeam(p, eng, cfg, true);
    CHECK(rep.valid && rep.arm1_peak <= 48 && rep.arm2a_peak <= 48, "End-to-end v5 failed");
    CHECK(!rep.lrm_fallback_used, "Expected Full-K/Remat or 2-Phase without LiveRegMachine fallback!");
    CHECK(rep.arm2a_ops <= rep.arm1_ops, "Arm 2a must be monotone <= Arm 1");
    auto vr1 = santa2026::verify_program(p, rep.arm1_program, true);
    auto vr2 = santa2026::verify_program(p, rep.arm2a_program, true);
    CHECK(vr1.valid && vr2.valid, "Final verifier check failed");

    std::cout << "[PASS] test_end_to_end_v5_60b (Arm1=" << rep.arm1_ops << " pk=" << rep.arm1_peak
              << " mode=" << rep.winning_pass_kind
              << " -> Arm2a=" << rep.arm2a_ops << " pk=" << rep.arm2a_peak
              << " qr_ver=" << rep.engine_stats.qr_verified_chains
              << " qr_win=" << (rep.cold_qr_selected_wins + rep.warm_qr_selected_wins) << ")" << std::endl;
}

static void test_v5_1_tail_live_and_feasibility_quota_stress(GpuRegBeamEngine& eng) {
    // Part A: Verify progressive_liveness_weight schedule
    CHECK(progressive_liveness_weight(40) == 0.005, "Expected w_live=0.005 for peak<=42");
    CHECK(progressive_liveness_weight(43) == 0.05, "Expected w_live=0.05 for peak=43..44");
    CHECK(progressive_liveness_weight(45) == 0.18, "Expected w_live=0.18 for peak=45..46");
    CHECK(progressive_liveness_weight(47) == 0.40, "Expected w_live=0.40 for peak>=47");

    // Part B: Verify Upgrade A Beam Feasibility Quota (peak > 48 NEVER evicts peak <= 48 in Pass 0;
    // >= ceil(W/2) reserved for peak <= 48 and <= 52 preferred over > 52 in Pass 1!)
    {
        auto make_layer = []() {
            std::vector<DagBeamState> layer;
            // 5 cheaper-ops overflow states (3 with peak=58, 2 with peak=50)
            for (int i = 0; i < 5; ++i) {
                DagBeamState st;
                st.K = {1ULL, static_cast<uint64_t>(100 + i)};
                st.T_rem = {static_cast<uint64_t>(9000 + i)};
                st.ops = 100 + i;
                st.est_rem = 10.0;
                st.peak_live = (i < 3) ? 58 : 50;
                layer.push_back(std::move(st));
            }
            // 4 slightly higher-ops strictly feasible states (peak = 46..48)
            for (int i = 0; i < 4; ++i) {
                DagBeamState st;
                st.K = {1ULL, static_cast<uint64_t>(200 + i)};
                st.T_rem = {static_cast<uint64_t>(8000 + i)};
                st.ops = 108 + i;
                st.est_rem = 10.0;
                st.peak_live = 46 + (i % 3);
                layer.push_back(std::move(st));
            }
            return layer;
        };

        // Pass 0 mode (normal_peak_gate = 48): ALL 4 feasible states MUST survive + remaining 2 slots MUST be peak=50 (not 58)!
        auto layer0 = make_layer();
        int preserved0 = 0;
        auto p0 = prune_beam_layer_with_quota(layer0, 6, 48, 44.0, 48, &preserved0);
        CHECK(p0.size() == 6, "Pass 0 quota pruning must return W_eff=6 states");
        int cnt_le48 = 0, cnt_le52 = 0, cnt_gt52 = 0;
        for (const auto& st : p0) {
            if (st.peak_live <= 48) ++cnt_le48;
            else if (st.peak_live <= 52) ++cnt_le52;
            else ++cnt_gt52;
        }
        CHECK(cnt_le48 == 4 && cnt_le52 == 2 && cnt_gt52 == 0,
              "Pass 0 quota failed: peak > 48 evicted peak <= 48 or peak > 52 beat peak <= 52!");
        CHECK(preserved0 > 0, "Expected quota_feasible_preserved > 0");

        // Pass 1 mode (normal_peak_gate = 56): >= ceil(6/2) = 3 strictly <= 48, and 0 from peak=58!
        auto layer1 = make_layer();
        auto p1 = prune_beam_layer_with_quota(layer1, 6, 48, 44.0, 56, nullptr);
        CHECK(p1.size() == 6, "Pass 1 quota pruning must return W_eff=6 states");
        int c1_le48 = 0, c1_gt52 = 0;
        for (const auto& st : p1) {
            if (st.peak_live <= 48) ++c1_le48;
            if (st.peak_live > 52) ++c1_gt52;
        }
        CHECK(c1_le48 >= 3 && c1_gt52 == 0,
              "Pass 1 quota failed: must reserve >= ceil(W/2)=3 for <=48 and prefer <=52 over >52!");
    }

    // Part C: Verify Upgrade C extract_tail_live_K on a tight synthetic multi-target DAG
    // Build a DAG with R=14 where early dead nodes die BEFORE a 14-register cut, and tail nodes live AFTER it.
    {
        santa2026::Puzzle p;
        p.id = "syn_tail_live_tight";
        p.starting_values = {3, 7, 11};
        p.value_limit = static_cast<int64_t>(kLimit60);
        p.registers = 14;

        SsaDag dag;
        dag.n_starts = 3;
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 3ULL, true});
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 7ULL, true});
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 11ULL, true});
        auto add_nd = [&](Op op, int a, int b) -> int {
            uint64_t out = 0ULL;
            bool ok = eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out);
            CHECK(ok, "eval_op failed in tail-live test");
            int id = static_cast<int>(dag.nodes.size());
            dag.nodes.push_back(SsaNode{op, a, b, out, false});
            return id;
        };

        // Early deep chain (depth >= 3) that dies BEFORE the tight cut
        int e1 = add_nd(OP_MUL, 0, 1);         // 21 (depth 1)
        int e2 = add_nd(OP_MUL, e1, 2);        // 231 (depth 2)
        int e3 = add_nd(OP_ADD, e2, 0);        // 234 (depth 3, dead early)
        int e4 = add_nd(OP_MUL, e3, 1);        // 1638 (depth 4, dead early)
        int e5 = add_nd(OP_ADD, e4, 2);        // 1649 (depth 5, dead early)
        std::vector<uint64_t> early_dead_vals = {dag.nodes[e3].val, dag.nodes[e4].val, dag.nodes[e5].val};
        p.targets.push_back(static_cast<int64_t>(dag.nodes[e5].val));

        // Create a tight 14-register cut (11 live values + 3 starts = 14!)
        std::vector<int> cut_nodes;
        int cur = e2;
        for (int i = 0; i < 11; ++i) {
            cur = add_nd(OP_ADD, cur, i % 3);
            cut_nodes.push_back(cur);
        }
        // Consume all cut nodes so they die at the cut, producing tail values
        std::vector<int> tail_nodes;
        for (size_t i = 0; i + 1 < cut_nodes.size(); ++i) {
            int tn = add_nd(OP_ADD, cut_nodes[i], cut_nodes[i + 1]);
            tail_nodes.push_back(tn);
            p.targets.push_back(static_cast<int64_t>(dag.nodes[tn].val));
        }

        // Identity topo order (all ops in order)
        std::vector<int> topo;
        for (int u = dag.n_starts; u < static_cast<int>(dag.nodes.size()); ++u) topo.push_back(u);

        auto K_safe = extract_tail_live_K(p, dag, topo, 12);
        CHECK(!K_safe.empty() && static_cast<int>(K_safe.size()) <= 12, "extract_tail_live_K size out of bounds");
        for (int64_t sv : p.starting_values) {
            CHECK(std::binary_search(K_safe.begin(), K_safe.end(), static_cast<uint64_t>(sv)),
                  "extract_tail_live_K must preserve all starting registers");
        }
        for (uint64_t dv : early_dead_vals) {
            CHECK(!std::binary_search(K_safe.begin(), K_safe.end(), dv),
                  "extract_tail_live_K must exclude early dead deep nodes that cross peak cut!");
        }
        // Verify tail node is present
        CHECK(std::binary_search(K_safe.begin(), K_safe.end(), dag.nodes[tail_nodes.back()].val),
              "extract_tail_live_K must include latest tail-live node");

        // Append a new target using ONLY two tail-live values from K_safe and verify peak stays <= 14!
        int ta = tail_nodes[tail_nodes.size() - 2];
        int tb = tail_nodes[tail_nodes.size() - 1];
        int new_t = add_nd(OP_ADD, ta, tb);
        p.targets.push_back(static_cast<int64_t>(dag.nodes[new_t].val));
        std::vector<santa2026::Instruction> sprog;
        santa2026::VerifyResult svr;
        CHECK(schedule_and_verify_dag(p, dag, 510777ULL, true, 0, sprog, svr),
              "Appending tail-live chain exceeded register cap R=14!");
        CHECK(svr.valid && svr.peak_live_regs <= 14, "Expected valid tail-live extension with peak <= 14");
    }

    // Part D: Monolithic-48 Stress Test (24 independent 60-bit targets with 2-phase DISABLED!)
    {
        santa2026::Puzzle p;
        p.id = "syn_v5_1_mono48_24t";
        p.starting_values = {1569};
        p.value_limit = static_cast<int64_t>(kLimit60);
        p.registers = 48;

        std::mt19937_64 rng(5102026ULL);
        for (int i = 0; i < 24; ++i) {
            uint64_t v = (1ULL << 56) + (rng() % (1ULL << 58));
            p.targets.push_back(static_cast<int64_t>(v));
        }

        ColdBeamConfig cfg;
        cfg.cold_time_sec = 32.0;
        cfg.warm_time_sec = 0.0;
        cfg.warm_max_rounds = 0;
        cfg.beam_states = 4;
        cfg.branch_per_state = 2;
        cfg.probe_targets = 4;
        cfg.beam_width = 16384;
        cfg.expand_width = 8192;
        cfg.soft_peak_cap = 56;
        cfg.max_remat_ops = 20;
        cfg.enable_two_phase_epochs = false;  // Force monolithic Full-K landing!
        cfg.enable_large_div_d10 = true;
        cfg.enable_qr_mitm = true;
        cfg.seed = 510099ULL;

        auto rep = solve_cold_regbeam(p, eng, cfg, false);
        CHECK(rep.valid && rep.arm1_peak <= 48, "Monolithic-48 stress test failed to land <= 48!");
        CHECK(!rep.lrm_fallback_used, "Monolithic-48 stress test fell back to LiveRegMachine!");
        CHECK(rep.winning_pass_kind.rfind("fullk_", 0) == 0,
              "Expected winning_pass_kind starting with fullk_!");
        auto vr = santa2026::verify_program(p, rep.arm1_program, true);
        CHECK(vr.valid && vr.peak_live_regs <= 48, "Final verifier check failed on monolithic-48 stress test");

        std::cout << "[PASS] test_v5_1_tail_live_and_feasibility_quota_stress (24t 60b mono ops="
                  << rep.arm1_ops << " pk=" << rep.arm1_peak
                  << " mode=" << rep.winning_pass_kind
                  << " tl_inv=" << rep.tail_live_invocations
                  << " p48=" << rep.tail_live_pushes_le48
                  << " qsv=" << rep.quota_feasible_preserved
                  << " rm=" << rep.remat_ops_used_best << ")" << std::endl;
    }
}

int main() {
    test_remat_compact_dag_to_48();
    GpuRegBeamEngine eng(0, 2048);
    test_large_div_d10_stream_and_beam(eng);
    test_qr_product_mitm_60b(eng);
    test_two_phase_epoch_and_end_to_end_60b(eng);
    test_v5_1_tail_live_and_feasibility_quota_stress(eng);
    std::cout << "ALL REGBEAM_V5_1_GPU TESTS PASSED (6/6)!" << std::endl;
    return 0;
}
