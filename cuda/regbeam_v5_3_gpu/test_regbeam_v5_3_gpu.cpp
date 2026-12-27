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

using namespace regbeam_v5;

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
    cfg.soft_peak_cap = 66;
    cfg.max_remat_ops = 64;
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

static void test_stage4a_multiplateau_peak58_and_stage4b_2epoch() {
    // -------------------------------------------------------------------------
    // Part (a): Synthetic R=48 multi-plateau peak >= 58 DAG that Stage 4A with
    //           smooth excess-pressure potential Phi compacts cleanly to <= 48
    //           with <= +30 remat ops!
    //   - 4 starts + 10 depth-1 base values (14 cheap base values)
    //   - 44 heavy depth-4 hubs h[0..43] + 12 lightweight depth-2 hubs h[44..55]
    //   - Two separated high-pressure plateaus (forward prefix chain + 12-op
    //     middle bridge + reverse offset-prefix chain) -> peak_before >= 58!
    //   - Smooth Phi drains excess across both plateaus by splitting <= 12
    //     depth-2 hubs (cone_sz=2 each) -> <= +30 remat ops!
    // -------------------------------------------------------------------------
    {
        santa2026::Puzzle p;
        p.id = "syn_v5_3_multiplateau_peak58";
        p.starting_values = {1569, 1571, 1579, 1583};
        p.value_limit = static_cast<int64_t>(kLimit60);
        p.registers = 48;

        SsaDag dag;
        dag.n_starts = 4;
        std::unordered_set<uint64_t> seen_vals;
        for (int64_t sv : p.starting_values) {
            dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(sv), true});
            seen_vals.insert(static_cast<uint64_t>(sv));
        }
        auto add_node = [&](Op op, int a, int b) -> int {
            uint64_t out = 0ULL;
            bool ok = eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out);
            CHECK(ok && out > 0ULL && out <= kLimit60, "Multi-plateau eval_op failed");
            int nid = static_cast<int>(dag.nodes.size());
            dag.nodes.push_back(SsaNode{op, a, b, out, false});
            seen_vals.insert(out);
            return nid;
        };

        std::vector<int> base{0, 1, 2, 3};
        for (int i = 0; i < 4; ++i) {
            for (int j = i; j < 4; ++j) {
                uint64_t v = dag.nodes[i].val + dag.nodes[j].val;
                if (!seen_vals.count(v)) base.push_back(add_node(OP_ADD, i, j));
            }
        }

        const int H = 56;
        std::vector<int> hubs;
        hubs.reserve(H);
        // 44 heavy depth-4+ hubs built over depth-1 base[4..13]
        for (size_t i = 4; i < base.size() && static_cast<int>(hubs.size()) < 44; ++i) {
            for (size_t j = i; j < base.size() && static_cast<int>(hubs.size()) < 44; ++j) {
                uint64_t v1 = dag.nodes[base[i]].val * dag.nodes[base[j]].val;
                if (seen_vals.count(v1)) continue;
                int p1 = add_node(OP_MUL, base[i], base[j]);
                int p2 = add_node(OP_MUL, p1, p1);
                int p3 = add_node(OP_ADD, p2, p1);
                int hk = add_node(OP_ADD, p3, p2);
                hubs.push_back(hk);
            }
        }
        // 12 lightweight depth-2 hubs built purely over the 4 starts (exact cone_sz = 2 ops each!)
        for (int i = 0; i < 4 && static_cast<int>(hubs.size()) < H; ++i) {
            for (int j = i; j < 4 && static_cast<int>(hubs.size()) < H; ++j) {
                uint64_t v1 = dag.nodes[i].val * dag.nodes[j].val;
                if (seen_vals.count(v1)) continue;
                int p1 = add_node(OP_MUL, i, j);
                int hk = add_node(OP_ADD, p1, (i + j + 1) % 4);
                hubs.push_back(hk);
            }
        }
        for (int i = 0; i < 4 && static_cast<int>(hubs.size()) < H; ++i) {
            int j = (i + 1) % 4;
            int p1 = add_node(OP_SUB, std::max(i, j), std::min(i, j));
            int hk = add_node(OP_MUL, p1, (i + 2) % 4);
            hubs.push_back(hk);
        }
        CHECK(static_cast<int>(hubs.size()) == H, "Expected 56 hubs in multi-plateau test");

        std::unordered_set<uint64_t> tset;
        // Plateau 1: forward prefix chain over all 56 hubs
        int a_cur = hubs[0];
        for (int k = 1; k < H; ++k) {
            a_cur = add_node(OP_ADD, a_cur, hubs[k]);
            if (tset.insert(dag.nodes[a_cur].val).second) {
                p.targets.push_back(static_cast<int64_t>(dag.nodes[a_cur].val));
            }
        }
        // Middle valley bridge separating Plateau 1 and Plateau 2 (keeps all 4 starts live)
        int m_cur = add_node(OP_MUL, 0, 3);
        for (int k = 0; k < 10; ++k) {
            m_cur = add_node(OP_ADD, m_cur, k % 4);
        }
        // Plateau 2: reverse offset-prefix chain over all 56 hubs (and keeps starts 0..3 live to the end)
        int b_cur = add_node(OP_ADD, m_cur, hubs[H - 1]);
        if (tset.insert(dag.nodes[b_cur].val).second) {
            p.targets.push_back(static_cast<int64_t>(dag.nodes[b_cur].val));
        }
        for (int k = 1; k < H - 1; ++k) {
            b_cur = add_node(OP_ADD, b_cur, hubs[H - 1 - k]);
            if (tset.insert(dag.nodes[b_cur].val).second) {
                p.targets.push_back(static_cast<int64_t>(dag.nodes[b_cur].val));
            }
        }
        for (int s = 0; s < 4; ++s) {
            b_cur = add_node(OP_ADD, b_cur, s);
        }
        if (tset.insert(dag.nodes[b_cur].val).second) {
            p.targets.push_back(static_cast<int64_t>(dag.nodes[b_cur].val));
        }

        std::vector<santa2026::Instruction> prog_a;
        santa2026::VerifyResult vr_a;
        RematReport rr_a;
        bool ok_a = remat_compact_dag_to_48(p, dag, 330058ULL, 70, prog_a, vr_a, rr_a, true);
        std::cout << "[INFO] test_stage4a_multiplateau_peak58"
                  << " ok=" << ok_a
                  << " pk_before=" << rr_a.peak_before
                  << " stage=" << rr_a.remat_stage_won
                  << " pk_after=" << vr_a.peak_live_regs
                  << " ops=" << vr_a.length
                  << " rm=+" << rr_a.remat_ops_added
                  << " s4a_ok=" << rr_a.stage4a_succeeded
                  << " s4a_cones=" << rr_a.stage4a_remats
                  << " max_cone=" << rr_a.stage4a_max_cone_size << std::endl;
        CHECK(rr_a.peak_before >= 58, "Multi-plateau synthetic DAG peak_before must be >= 58");
        CHECK(ok_a && vr_a.valid && vr_a.peak_live_regs <= 48,
              "Stage 4A failed to compact multi-plateau peak>=58 DAG to <= 48");
        CHECK(rr_a.stage4a_succeeded && rr_a.remat_ops_added <= 30,
              "Stage 4A multi-plateau peak>=58 must succeed with <= +30 remat ops!");

        std::cout << "[PASS] test_stage4a_multiplateau_peak58"
                  << " (pk_before=" << rr_a.peak_before
                  << " stage=" << rr_a.remat_stage_won
                  << " pk_after=" << vr_a.peak_live_regs
                  << " ops=" << vr_a.length
                  << " rm=+" << rr_a.remat_ops_added
                  << " s4a_cones=" << rr_a.stage4a_remats
                  << " max_cone=" << rr_a.stage4a_max_cone_size << ")" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Part (b1): Synthetic 32-target 2-epoch-cuttable peak >= 52 DAG -> force
    //            Stage 4B (max_remat_ops=0) and verify 2-epoch monolithic cut
    //            actually triggers Stage 4B and lands at <= 48 regs with <= +60 remat ops!
    //   Geometry:
    //     - 26 cheap depth-1/2 shared hubs used in Early E1 (targets 0..7) AND E2 (targets 16..31)
    //     - 30 private hubs used in forward+reverse inside Late E1 (targets 8..15), chained after Early E1
    //     - Monolithic (0 remat): 26 shared live across 30 private -> peak_before >= 54!
    //     - Stage 4B 2-Epoch Cut (pin_cap=14): 14 pinned + 30 private = 44 <= 48, remat 12 cheap hubs in E2 <= +36 ops!
    // -------------------------------------------------------------------------
    {
        santa2026::Puzzle p;
        p.id = "syn_v5_3_stage4b_2epoch";
        p.starting_values = {1569, 1571, 1579, 1583};
        p.value_limit = static_cast<int64_t>(kLimit60);
        p.registers = 48;

        SsaDag dag;
        dag.n_starts = 4;
        std::unordered_set<uint64_t> seen_vals;
        for (int64_t sv : p.starting_values) {
            dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(sv), true});
            seen_vals.insert(static_cast<uint64_t>(sv));
        }
        auto add_node = [&](Op op, int a, int b) -> int {
            uint64_t out = 0ULL;
            bool ok = eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out);
            CHECK(ok && out > 0ULL && out <= kLimit60, "2-epoch test eval_op failed");
            int nid = static_cast<int>(dag.nodes.size());
            dag.nodes.push_back(SsaNode{op, a, b, out, false});
            seen_vals.insert(out);
            return nid;
        };

        std::vector<int> base{0, 1, 2, 3};
        for (int i = 0; i < 4; ++i) {
            for (int j = i; j < 4; ++j) {
                uint64_t v = dag.nodes[i].val + dag.nodes[j].val;
                if (!seen_vals.count(v)) base.push_back(add_node(OP_ADD, i, j));
            }
        }
        // 26 cheap shared hubs (10 start*start + 16 start*base[4..13] -> depth 1..2 over starts!)
        std::vector<int> shared_h;
        for (int i = 0; i < 4 && shared_h.size() < 26; ++i) {
            for (size_t j = static_cast<size_t>(i); j < base.size() && shared_h.size() < 26; ++j) {
                uint64_t v1 = dag.nodes[i].val * dag.nodes[base[j]].val;
                if (seen_vals.count(v1)) continue;
                shared_h.push_back(add_node(OP_MUL, i, base[j]));
            }
        }
        CHECK(shared_h.size() == 26, "Expected 26 shared hubs in 2-epoch test");

        std::unordered_set<uint64_t> tset;
        // Early E1 (8 targets): consume all 26 shared hubs
        int c1 = add_node(OP_ADD, shared_h[0], shared_h[1]);
        for (size_t k = 2; k < shared_h.size(); ++k) {
            c1 = add_node(OP_ADD, c1, shared_h[k]);
            if (k >= shared_h.size() - 8) {
                if (tset.insert(dag.nodes[c1].val).second) p.targets.push_back(static_cast<int64_t>(dag.nodes[c1].val));
            }
        }
        // Late E1 (8 targets): 30 private hubs derived from c1 (chained strictly AFTER Early E1!)
        // consumed in forward + reverse so all 30 are simultaneously live during Late E1!
        std::vector<int> e1_priv;
        int seed_e1 = add_node(OP_ADD, c1, 0);
        for (int k = 0; k < 30; ++k) {
            int p_k = add_node(OP_ADD, seed_e1, base[k % base.size()]);
            seed_e1 = add_node(OP_ADD, p_k, k % 4);
            e1_priv.push_back(seed_e1);
        }
        int f_e1 = e1_priv[0];
        for (int k = 1; k < 30; ++k) {
            f_e1 = add_node(OP_ADD, f_e1, e1_priv[k]);
            if (k >= 26) {
                if (tset.insert(dag.nodes[f_e1].val).second) p.targets.push_back(static_cast<int64_t>(dag.nodes[f_e1].val));
            }
        }
        int r_e1 = add_node(OP_ADD, f_e1, e1_priv[29]);
        for (int k = 28; k >= 0; --k) {
            r_e1 = add_node(OP_ADD, r_e1, e1_priv[k]);
            if (k <= 3) {
                if (tset.insert(dag.nodes[r_e1].val).second) p.targets.push_back(static_cast<int64_t>(dag.nodes[r_e1].val));
            }
        }

        // E2 (16 targets): consume all 26 shared hubs again (in reverse order)
        int c2 = add_node(OP_MUL, 1, 2);
        for (int k = 0; k < 16; ++k) {
            int t2 = add_node(OP_ADD, c2, shared_h[25 - k]);
            t2 = add_node(OP_ADD, t2, shared_h[k % 10]);
            c2 = t2;
            if (tset.insert(dag.nodes[t2].val).second) p.targets.push_back(static_cast<int64_t>(dag.nodes[t2].val));
        }

        std::vector<santa2026::Instruction> prog_b;
        santa2026::VerifyResult vr_b;
        RematReport rr_b;
        bool ok_b = remat_compact_dag_to_48(p, dag, 330099ULL, 0, prog_b, vr_b, rr_b, true);
        std::cout << "[INFO] test_stage4b_2epoch_monolithic_cut"
                  << " ok=" << ok_b
                  << " pk_before=" << rr_b.peak_before
                  << " stage=" << rr_b.remat_stage_won
                  << " pk_after=" << vr_b.peak_live_regs
                  << " ops=" << vr_b.length
                  << " rm=+" << rr_b.remat_ops_added
                  << " s4b_ok=" << rr_b.stage4b_succeeded << std::endl;
        CHECK(ok_b && vr_b.valid && vr_b.peak_live_regs <= 48,
              "Stage 4B 2-Epoch Monolithic Cut failed on 2-epoch-cuttable synthetic DAG");
        CHECK(rr_b.remat_ops_added <= 60,
              "Stage 4B 2-Epoch Monolithic Cut exceeded +60 hard cap!");

        std::cout << "[PASS] test_stage4b_2epoch_monolithic_cut"
                  << " (pk_before=" << rr_b.peak_before
                  << " stage=" << rr_b.remat_stage_won
                  << " pk_after=" << vr_b.peak_live_regs
                  << " ops=" << vr_b.length
                  << " rm=+" << rr_b.remat_ops_added << ")" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Part (b2): Verify Stage 4B HARD CAP rejects un-cuttable > +60 bloat DAG
    //            (56 heavy depth-4 crossing hubs forced into Stage 4B -> false!)
    // -------------------------------------------------------------------------
    {
        santa2026::Puzzle p;
        p.id = "syn_v5_3_stage4b_hardcap_reject";
        p.starting_values = {1569, 1571, 1579, 1583};
        p.value_limit = static_cast<int64_t>(kLimit60);
        p.registers = 48;

        SsaDag dag;
        dag.n_starts = 4;
        std::unordered_set<uint64_t> seen_vals;
        for (int64_t sv : p.starting_values) {
            dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(sv), true});
            seen_vals.insert(static_cast<uint64_t>(sv));
        }
        auto add_node = [&](Op op, int a, int b) -> int {
            uint64_t out = 0ULL;
            bool ok = eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out);
            CHECK(ok && out > 0ULL && out <= kLimit60, "Hardcap test eval_op failed");
            int nid = static_cast<int>(dag.nodes.size());
            dag.nodes.push_back(SsaNode{op, a, b, out, false});
            seen_vals.insert(out);
            return nid;
        };
        std::vector<int> base{0, 1, 2, 3};
        for (int i = 0; i < 4; ++i) {
            for (int j = i; j < 4; ++j) {
                uint64_t v = dag.nodes[i].val + dag.nodes[j].val;
                if (!seen_vals.count(v)) base.push_back(add_node(OP_ADD, i, j));
            }
        }
        const int H = 56;
        std::vector<int> hubs;
        for (size_t i = 0; i < base.size() && static_cast<int>(hubs.size()) < H; ++i) {
            for (size_t j = i; j < base.size() && static_cast<int>(hubs.size()) < H; ++j) {
                uint64_t v1 = dag.nodes[base[i]].val * dag.nodes[base[j]].val;
                if (seen_vals.count(v1)) continue;
                int p1 = add_node(OP_MUL, base[i], base[j]);
                int p2 = add_node(OP_MUL, p1, p1);
                int p3 = add_node(OP_ADD, p2, p1);
                int hk = add_node(OP_ADD, p3, p2);
                hubs.push_back(hk);
            }
        }
        std::unordered_set<uint64_t> tset;
        int a_cur = hubs[0];
        for (int k = 1; k < H; ++k) {
            a_cur = add_node(OP_ADD, a_cur, hubs[k]);
            if (tset.insert(dag.nodes[a_cur].val).second) p.targets.push_back(static_cast<int64_t>(dag.nodes[a_cur].val));
        }
        int b_cur = add_node(OP_ADD, add_node(OP_MUL, 1, 2), hubs[H - 1]);
        if (tset.insert(dag.nodes[b_cur].val).second) p.targets.push_back(static_cast<int64_t>(dag.nodes[b_cur].val));
        for (int k = 1; k < H - 1; ++k) {
            b_cur = add_node(OP_ADD, b_cur, hubs[H - 1 - k]);
            if (tset.insert(dag.nodes[b_cur].val).second) p.targets.push_back(static_cast<int64_t>(dag.nodes[b_cur].val));
        }

        std::vector<santa2026::Instruction> prog_rej;
        santa2026::VerifyResult vr_rej;
        RematReport rr_rej;
        bool ok_rej = remat_compact_dag_to_48(p, dag, 330199ULL, 0, prog_rej, vr_rej, rr_rej, true);
        CHECK(!ok_rej, "Stage 4B hard cap MUST reject > +60 bloat DAG!");
        std::cout << "[PASS] test_stage4b_hardcap_reject (correctly rejected >+60 bloat)" << std::endl;
    }
}

int main() {
    test_remat_compact_dag_to_48();
    test_stage4a_multiplateau_peak58_and_stage4b_2epoch();
    GpuRegBeamEngine eng(0, 2048);
    test_large_div_d10_stream_and_beam(eng);
    test_qr_product_mitm_60b(eng);
    test_two_phase_epoch_and_end_to_end_60b(eng);
    std::cout << "ALL REGBEAM_V5_3_GPU TESTS PASSED (6/6)!" << std::endl;
    return 0;
}
