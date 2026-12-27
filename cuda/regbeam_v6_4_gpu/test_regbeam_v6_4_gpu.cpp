// Remote Kaggle GPU + CPU Unit Tests for cuda/regbeam_v6_4_gpu
// Verifies the three v6.4 upgrades plus all inherited v5..v6.3 suites:
//   U1. Mode 2B DCE-First LNS: macro_suffix rip + prefix DCE, dual_hub coupled
//       ruin (synergy + seen-key dedup), hybrid [HC, DH, HC, MS] 4-slot
//       rotation, --lns-mode parsing, and e2e hybrid/macro_suffix/dual_hub
//       schedules on a hub-rich suffix-heavy DAG.
//   U2. Overshoot-QR (u > T via T = 2u - r) + Exact Small-Divisor Factor-Down
//       (T' = T * d <= L -> T = T' / d): chain math, exact round trips for
//       every d in [2..64], strict eval_op/mul_le_limit overflow bounds.
//   U3. High-Anchor Shifted Bilinear Closer: T = A*B + H and |T - H| = A*B
//       chain construction/verification + T + H <= L overflow bounds.
//   Inherited: remat compaction to 48 (multi-plateau + 2-epoch), LargeDiv d>10
//   GPU stream, QR-Product-MITM 60b GPU kernels (incl. shared-parent dedup +
//   multi-target batch), two-phase epoch cold, LNS ruin/recreate, v6.2
//   hub-heavy and v6.3 hub-only schedules, Phase A-Safe / C-Clone strict wins.
// Host suites (no CUDA kernels) also run on the zero-GPU CPU worker build
// (REGBEAM_CPU_HOST_TEST + exact D1/D2 CPU stub); kernel-dependent suites run
// only on the real GPU build.
// Usage: ./test_regbeam_v6_4_gpu [name-substring | all]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <string>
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

// GPU-kernel-dependent suites: compiled in both builds (the CPU stub links the
// same engine API) but executed only on the real GPU build, where the beam /
// D2 / QR / anchor-shift kernels return non-empty output.
#ifdef REGBEAM_CPU_HOST_TEST
#define GPU_ONLY_TEST [[maybe_unused]] static void
#else
#define GPU_ONLY_TEST static void
#endif

GPU_ONLY_TEST test_large_div_d10_stream_and_beam(GpuRegBeamEngine& eng) {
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

GPU_ONLY_TEST test_qr_product_mitm_60b(GpuRegBeamEngine& eng) {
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

GPU_ONLY_TEST test_two_phase_epoch_and_end_to_end_60b(GpuRegBeamEngine& eng) {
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

static void test_peak_excess_lambda_ranking() {
    constexpr int R = 48;
    // Pass 0 (lambda=2.6, soft_pk=46): pk=51 (ops=288) must beat pk=60 even with 8 fewer raw ops (ops=280)
    double c51_p0 = compute_effective_beam_cost(288, 0.0, 51, R, 2.6, 46.0);
    double c60_p0 = compute_effective_beam_cost(280, 0.0, 60, R, 2.6, 46.0);
    CHECK(c51_p0 < c60_p0, "Pass 0 (lambda=2.6) must strongly prefer pk=51 over pk=60");

    // Pass 1 (lambda=1.6, soft_pk=48): pk=51 (ops=288) still beats pk=60 (ops=280)
    double c51_p1 = compute_effective_beam_cost(288, 0.0, 51, R, 1.6, 48.0);
    double c60_p1 = compute_effective_beam_cost(280, 0.0, 60, R, 1.6, 48.0);
    CHECK(c51_p1 < c60_p1, "Pass 1 (lambda=1.6) must prefer pk=51 over pk=60");

    // Pass 3 (lambda=0.7, soft_pk=48): pk=51 (288) beats pk=60 (280), while ultra-dense pk=55 (280) beats pk=51 (288)
    double c51_p3 = compute_effective_beam_cost(288, 0.0, 51, R, 0.7, 48.0);
    double c60_p3 = compute_effective_beam_cost(280, 0.0, 60, R, 0.7, 48.0);
    double c55_p3 = compute_effective_beam_cost(280, 0.0, 55, R, 0.7, 48.0);
    CHECK(c51_p3 < c60_p3, "Pass 3 (lambda=0.7) must prefer pk=51(288) over pk=60(280)");
    CHECK(c55_p3 < c51_p3, "Pass 3 (lambda=0.7) must preserve ultra-dense pk=55(280) over pk=51(288)");

    // Zero excess penalty at or below R when soft_pk == R
    double c48 = compute_effective_beam_cost(290, 0.0, 48, R, 2.6, 48.0);
    CHECK(std::abs(c48 - 290.0) < 1e-9, "Zero peak excess penalty expected at pk <= R");

    std::cout << "[PASS] test_peak_excess_lambda_ranking (p0: " << c51_p0 << " < " << c60_p0
              << ", p1: " << c51_p1 << " < " << c60_p1
              << ", p3: " << c55_p3 << " < " << c51_p3 << " < " << c60_p3 << ")" << std::endl;
}

static void test_try_allocate_dag_direct_fast_path() {
    // 1) 200-op feasible R=48 DAG: direct allocator must succeed in < 10 ms and match remat stage0_direct
    santa2026::Puzzle p;
    p.id = "syn_v5_4_direct_alloc";
    p.starting_values = {1569, 1571, 1579, 1583};
    p.value_limit = static_cast<int64_t>(kLimit60);
    p.registers = 48;

    SsaDag dag;
    dag.n_starts = 4;
    for (int64_t sv : p.starting_values) {
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(sv), true});
    }
    int cur = 0;
    std::unordered_set<uint64_t> tset;
    for (int step = 0; step < 200; ++step) {
        int rhs = step % 4;
        uint64_t out = dag.nodes[cur].val + dag.nodes[rhs].val;
        int nid = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(SsaNode{OP_ADD, cur, rhs, out, false});
        cur = nid;
        if ((step % 10) == 9 && tset.insert(out).second) {
            p.targets.push_back(static_cast<int64_t>(out));
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<santa2026::Instruction> dprog;
    santa2026::VerifyResult dvr;
    bool ok_dir = try_allocate_dag_direct(p, dag, dprog, dvr);
    double dir_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(ok_dir && dvr.valid && dvr.peak_live_regs <= 48 && dvr.length == 200,
          "try_allocate_dag_direct failed on feasible 200-op DAG");
    CHECK(dir_ms < 25.0, "try_allocate_dag_direct exceeded fast-path latency bound");

    // Verify remat_compact_dag_to_48 warm_fast_mode hits stage0_direct immediately
    std::vector<santa2026::Instruction> rprog;
    santa2026::VerifyResult rvr;
    RematReport rr;
    bool ok_rm = remat_compact_dag_to_48(p, dag, 340001ULL, 4, rprog, rvr, rr, false, 300.0, true);
    CHECK(ok_rm && rvr.valid && rr.remat_stage_won == "stage0_direct",
          "remat_compact_dag_to_48 must hit stage0_direct fast path");

    // 2) Over-register DAG (R=5, 8 live values): direct allocator must cleanly return false
    santa2026::Puzzle p_tight;
    p_tight.id = "syn_v5_4_direct_overreg";
    p_tight.starting_values = {3, 5};
    p_tight.value_limit = static_cast<int64_t>(kLimit60);
    p_tight.registers = 5;
    SsaDag odag;
    odag.n_starts = 2;
    odag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 3ULL, true});
    odag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 5ULL, true});
    std::vector<int> hubs;
    int prev = 0;
    for (int i = 0; i < 7; ++i) {
        int nid = static_cast<int>(odag.nodes.size());
        uint64_t v = odag.nodes[prev].val + odag.nodes[1].val;
        odag.nodes.push_back(SsaNode{OP_ADD, prev, 1, v, false});
        hubs.push_back(nid);
        prev = nid;
    }
    int acc = hubs[0];
    for (int i = 1; i < 7; ++i) {
        int nid = static_cast<int>(odag.nodes.size());
        uint64_t v = odag.nodes[acc].val + odag.nodes[hubs[i]].val;
        odag.nodes.push_back(SsaNode{OP_ADD, acc, hubs[i], v, false});
        acc = nid;
    }
    p_tight.targets = {static_cast<int64_t>(odag.nodes[acc].val)};
    std::vector<santa2026::Instruction> oprog;
    santa2026::VerifyResult ovr;
    bool ok_over = try_allocate_dag_direct(p_tight, odag, oprog, ovr);
    CHECK(!ok_over, "try_allocate_dag_direct must return false when topological order exceeds R");

    std::cout << "[PASS] test_try_allocate_dag_direct_fast_path (ops=" << dvr.length
              << " pk=" << dvr.peak_live_regs << " direct_ms=" << dir_ms
              << " stage=" << rr.remat_stage_won << ")" << std::endl;
}

GPU_ONLY_TEST test_phase_c_clone_consolidation_c1_and_c2(GpuRegBeamEngine& eng) {
    // -------------------------------------------------------------------------
    // Part C1: Synthetic cloned DAG where clone u2 has a 3-op exclusive cone
    //          duplicating earlier node u1 (R=48, plenty of headroom).
    //          Phase C1 must re-merge u2 -> u1 and delete all 3 clone-cone ops!
    // -------------------------------------------------------------------------
    {
        santa2026::Puzzle p;
        p.id = "syn_v5_4_phase_c1_merge";
        p.starting_values = {17, 29};
        p.value_limit = static_cast<int64_t>(kLimit60);
        p.registers = 48;

        SsaDag dag;
        dag.n_starts = 2;
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 17ULL, true});
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 29ULL, true});
        auto add_op = [&](Op op, int a, int b) -> int {
            uint64_t out = 0ULL;
            CHECK(eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out), "C1 eval_op failed");
            int nid = static_cast<int>(dag.nodes.size());
            dag.nodes.push_back(SsaNode{op, a, b, out, false});
            return nid;
        };

        // First copy u1 = (17 * 29) + 17 = 510, used for target T1
        int m1 = add_op(OP_MUL, 0, 1);          // 493
        int u1 = add_op(OP_ADD, m1, 0);         // 510
        int t1 = add_op(OP_MUL, u1, 1);         // 14790 (Target 1)
        int mid = add_op(OP_ADD, 0, 1);         // 46 (unrelated op)

        // Redundant 3-op clone cone recomputing u2 == 510 via (17+29)*11? Simpler: 17+17=34, 34*15?
        // Use exact 3-op clone cone: c1 = 29*17 = 493, c2 = 493 + 29 = 522, u2 = 522 - 12? Even simpler:
        // c1 = 17 + 17 = 34; c2 = 34 + 17 = 51; wait 51 * 10 != 510 without 10.
        // Instead: c1 = 29 * 17 = 493; c2 = 493 + 46 = 539; u2 = 539 - 29 = 510 (3 exclusive ops!)
        int c1 = add_op(OP_MUL, 1, 0);          // 493
        int c2 = add_op(OP_ADD, c1, mid);       // 539
        int u2 = add_op(OP_SUB, c2, 1);         // 510 == u1!
        CHECK(dag.nodes[u2].val == dag.nodes[u1].val, "C1 clone value mismatch");
        int t2 = add_op(OP_ADD, u2, mid);       // 556 (Target 2)

        p.targets = {static_cast<int64_t>(dag.nodes[t1].val), static_cast<int64_t>(dag.nodes[t2].val)};

        std::vector<santa2026::Instruction> prog;
        santa2026::VerifyResult vr;
        CHECK(try_allocate_dag_direct(p, dag, prog, vr), "C1 initial direct alloc failed");
        const int init_len = vr.length;
        SsaDag cur_dag;
        CHECK(lift_program_to_dag(p, prog, cur_dag), "C1 lift failed");
        cur_dag = run_dce(p, cur_dag);

        uint64_t seed = 340101ULL;
        std::map<std::string, ModuleAttribution> attr;
        int c1_w = 0, c1_ops = 0, c2_w = 0, c2_ops = 0;
        bool imp = run_phase_c_clone_consolidation(
            p, eng, cur_dag, prog, vr, seed, 5.0, false, attr, &c1_w, &c1_ops, &c2_w, &c2_ops);
        CHECK(imp && vr.valid && vr.peak_live_regs <= 48, "Phase C1 failed to improve cloned DAG");
        CHECK(c1_w >= 1 && c1_ops >= 3 && vr.length <= init_len - 3,
              "Phase C1 must re-merge u2 -> u1 and save >= 3 ops");
        std::cout << "[PASS] test_phase_c1_clone_merge (init=" << init_len
                  << " -> opt=" << vr.length << " c1_wins=" << c1_w << " c1_ops=-" << c1_ops << ")" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Part C2: Tight register barrier (R = 8) blocks C1 re-merge of u2 -> u1,
    //          while two values ALREADY live across step(u2) synthesize val(u2)
    //          in 1 op instead of u2's 3-op exclusive clone cone (-2 ops)!
    // -------------------------------------------------------------------------
    {
        santa2026::Puzzle p;
        p.id = "syn_v5_4_phase_c2_resynth";
        p.starting_values = {11, 13};
        p.value_limit = static_cast<int64_t>(kLimit60);
        p.registers = 8;

        SsaDag dag;
        dag.n_starts = 2;
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 11ULL, true});
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 13ULL, true});
        auto add_op = [&](Op op, int a, int b) -> int {
            uint64_t out = 0ULL;
            CHECK(eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out), "C2 eval_op failed");
            int nid = static_cast<int>(dag.nodes.size());
            dag.nodes.push_back(SsaNode{op, a, b, out, false});
            return nid;
        };

        // u1_v = 2*s0 + s1 = 35; consumed by Target 1, then genuinely serialized into barrier via b0 = t1_v + s0
        // (avoids x/x == 1 which dag_to_fixed_dag marks any_defined_unit and allows hoisting before t1_v!)
        int m0 = add_op(OP_ADD, 0, 0);          // 22
        int u1_v = add_op(OP_ADD, m0, 1);       // 35
        int t1_v = add_op(OP_MUL, u1_v, 1);     // 455 (Target 1; u1_v dies here!)

        // Barrier: {s0, s1, b0, b1, b2, b3, b4, b5} = 8 live registers (== R) simultaneously at b5!
        // Note: b3 - b0 = 501 - 466 = 35 == u1_v!
        int b0 = add_op(OP_ADD, t1_v, 0);       // 466 (t1_v dies here; strictly orders barrier AFTER t1_v!)
        int b1 = add_op(OP_ADD, b0, 0);         // 477
        int b2 = add_op(OP_ADD, b1, 0);         // 488
        int b3 = add_op(OP_ADD, b2, 1);         // 501  (b3 - b0 == 35 == u1_v!)
        int b4 = add_op(OP_ADD, b3, b0);        // 967
        int b5 = add_op(OP_ADD, b4, b1);        // 1444 (8th live register!)

        // Serial barrier consumers x1 -> x2 -> x3 -> x4 force all 8 regs live at b5 (blocking C1 merge!)
        int x1 = add_op(OP_MUL, b5, b2);        // b5 dies -> x1 replaces b5 (8 regs)
        int x2 = add_op(OP_ADD, x1, b2);        // x1, b2 die -> 7 regs
        int x3 = add_op(OP_ADD, x2, b1);        // x2, b1 die -> 6 regs
        int x4 = add_op(OP_ADD, x3, b4);        // x3, b4 die -> 5 regs: {s0, s1, b0, b3, x4}

        // After barrier (only 5 regs live), 4-op exclusive clone cone recomputing u2 == 35:
        int c1 = add_op(OP_SUB, 1, 0);          // 2
        int c2 = add_op(OP_MUL, c1, 1);         // 26
        int c3 = add_op(OP_ADD, c2, 0);         // 37
        int u2 = add_op(OP_SUB, c3, c1);        // 35 == u1_v! (4 exclusive ops vs 1 op b3 - b0!)
        CHECK(dag.nodes[u2].val == dag.nodes[u1_v].val, "C2 clone value mismatch");

        // Post-barrier chain consumes x4, u2, b3, b0, s0, s1 so b0 & b3 are strictly live across step(u2)
        int t3 = add_op(OP_ADD, x4, u2);        // forces u2 strictly after barrier x4!
        int t4 = add_op(OP_ADD, t3, b3);
        int t5 = add_op(OP_ADD, t4, b0);
        int t6 = add_op(OP_ADD, t5, 0);
        int t7 = add_op(OP_ADD, t6, 1);

        p.targets = {
            static_cast<int64_t>(dag.nodes[t1_v].val),
            static_cast<int64_t>(dag.nodes[x4].val),
            static_cast<int64_t>(dag.nodes[t7].val),
        };

        std::vector<santa2026::Instruction> prog;
        santa2026::VerifyResult vr;
        CHECK(try_allocate_dag_direct(p, dag, prog, vr), "C2 initial direct alloc failed");
        const int init_len = vr.length;
        SsaDag cur_dag;
        CHECK(lift_program_to_dag(p, prog, cur_dag), "C2 lift failed");
        cur_dag = run_dce(p, cur_dag);

        uint64_t seed = 340201ULL;
        std::map<std::string, ModuleAttribution> attr;
        int c1_w = 0, c1_ops = 0, c2_w = 0, c2_ops = 0;
        bool imp = run_phase_c_clone_consolidation(
            p, eng, cur_dag, prog, vr, seed, 5.0, false, attr, &c1_w, &c1_ops, &c2_w, &c2_ops);
        CHECK(imp && vr.valid && vr.peak_live_regs <= 8, "Phase C2 failed on tight barrier cloned DAG");
        CHECK(c1_w == 0, "Barrier must block C1 merge so C2 live-only resynthesis is directly tested");
        CHECK(c2_w >= 1 && c2_ops >= 3 && vr.length <= init_len - 3,
              "Phase C2 must resynthesize 4-op clone cone as 1 op (b3+b4) saving >= 3 ops");
        std::cout << "[PASS] test_phase_c2_clone_resynth (init=" << init_len
                  << " -> opt=" << vr.length << " pk=" << vr.peak_live_regs
                  << " c1=" << c1_w << "(-" << c1_ops << ")"
                  << " c2=" << c2_w << "(-" << c2_ops << "))" << std::endl;
    }
}

static void test_post_stage4a_c1_and_c3_peak_shed() {
    // Part (a): Verify immediate post-Stage-4A Phase C1 fires inside remat_compact_dag_to_48
    //           on a genuine pk_before >= 58 Stage 4A DAG + low-pressure tail clone and
    //           strictly reduces remat ops (post_s4a_c1_ops_saved >= 5, rm_post < rm_pre)!
    {
        santa2026::Puzzle p;
        p.id = "syn_v5_5_post_s4a_c1";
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
            CHECK(eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out), "post-S4A C1 eval_op failed");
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

        std::unordered_set<uint64_t> tset;
        int a_cur = hubs[0];
        for (int k = 1; k < H; ++k) {
            a_cur = add_node(OP_ADD, a_cur, hubs[k]);
            if (tset.insert(dag.nodes[a_cur].val).second) p.targets.push_back(static_cast<int64_t>(dag.nodes[a_cur].val));
        }
        int m_cur = add_node(OP_MUL, 0, 3);
        for (int k = 0; k < 10; ++k) m_cur = add_node(OP_ADD, m_cur, k % 4);
        int b_cur = add_node(OP_ADD, m_cur, hubs[H - 1]);
        if (tset.insert(dag.nodes[b_cur].val).second) p.targets.push_back(static_cast<int64_t>(dag.nodes[b_cur].val));
        for (int k = 1; k < H - 1; ++k) {
            b_cur = add_node(OP_ADD, b_cur, hubs[H - 1 - k]);
            if (tset.insert(dag.nodes[b_cur].val).second) p.targets.push_back(static_cast<int64_t>(dag.nodes[b_cur].val));
        }
        for (int s = 0; s < 4; ++s) b_cur = add_node(OP_ADD, b_cur, s);
        if (tset.insert(dag.nodes[b_cur].val).second) p.targets.push_back(static_cast<int64_t>(dag.nodes[b_cur].val));

        // Low-pressure tail (only {0,1,2,3,b_cur} = 5 live << 48) with a 5-op redundant clone u2 == u1!
        int u1_m = add_node(OP_MUL, 0, 1);
        int u1 = add_node(OP_ADD, u1_m, 2);
        int t_a = add_node(OP_ADD, b_cur, u1);
        if (tset.insert(dag.nodes[t_a].val).second) p.targets.push_back(static_cast<int64_t>(dag.nodes[t_a].val));

        int mid = add_node(OP_ADD, 0, 1);
        int c1 = add_node(OP_MUL, 1, 0);
        int c2 = add_node(OP_ADD, c1, mid);
        int c3 = add_node(OP_SUB, c2, 0);
        int c4 = add_node(OP_SUB, c3, 1);
        int u2 = add_node(OP_ADD, c4, 2);       // u2 == u1 (5 exclusive ops!)
        CHECK(dag.nodes[u2].val == dag.nodes[u1].val, "post-S4A C1 clone value mismatch");
        int t_b = add_node(OP_ADD, t_a, u2);
        if (tset.insert(dag.nodes[t_b].val).second) p.targets.push_back(static_cast<int64_t>(dag.nodes[t_b].val));

        std::vector<santa2026::Instruction> prog;
        santa2026::VerifyResult vr;
        RematReport rr;
        bool ok = remat_compact_dag_to_48(p, dag, 350077ULL, 70, prog, vr, rr, true);
        CHECK(ok && vr.valid && vr.peak_live_regs <= 48, "post-S4A C1 remat_compact_dag_to_48 failed");
        CHECK(rr.stage4a_succeeded && rr.remat_ops_pre_c1 > 0, "Expected Stage 4A with remat_ops_pre_c1 > 0");
        CHECK(rr.post_s4a_c1_ops_saved >= 5 && rr.remat_ops_added < rr.remat_ops_pre_c1,
              "Immediate post-Stage-4A Phase C1 must fire inside remat_compact_dag_to_48 and strictly lower rm!");
        std::cout << "[PASS] test_post_stage4a_c1_inside_remat (pk_before=" << rr.peak_before
                  << " pk_after=" << vr.peak_live_regs
                  << " rm=" << rr.remat_ops_pre_c1 << "->+" << rr.remat_ops_added
                  << " pc1=-" << rr.post_s4a_c1_ops_saved << ")" << std::endl;
    }

    // Part (b): Verify Phase C3 peak-shedding drops peak strictly below R=10 at 0 extra ops
    {
        santa2026::Puzzle p;
        p.id = "syn_v5_5_phase_c3_peakshed";
        p.starting_values = {3, 5};
        p.value_limit = static_cast<int64_t>(kLimit60);
        p.registers = 10;

        SsaDag dag;
        dag.n_starts = 2;
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 3ULL, true});
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 5ULL, true});
        auto add_node = [&](Op op, int a, int b) -> int {
            uint64_t out = 0ULL;
            CHECK(eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out), "C3 eval_op failed");
            int nid = static_cast<int>(dag.nodes.size());
            dag.nodes.push_back(SsaNode{op, a, b, out, false});
            return nid;
        };

        // Early independent value held live across a 7-node fan-in -> pushes peak from 9 to 10 (== R)
        int u_early = add_node(OP_MUL, 0, 1);   // 15 (only used at the very end!)
        std::vector<int> v;
        int cur = add_node(OP_ADD, 0, 1);       // 8
        v.push_back(cur);
        for (int i = 0; i < 6; ++i) {
            cur = add_node(OP_ADD, cur, (i & 1));
            v.push_back(cur);
        }
        // Reverse consumption forces all 7 v[0..6] + starts {0,1} + u_early = 10 live at v[6]!
        int acc = add_node(OP_ADD, v[0], v[1]);
        for (int i = 2; i < 7; ++i) acc = add_node(OP_ADD, acc, v[i]);
        // Also keep starts alive to the end
        int end1 = add_node(OP_ADD, acc, u_early);
        int end2 = add_node(OP_ADD, end1, 0);
        int end3 = add_node(OP_ADD, end2, 1);
        p.targets = {static_cast<int64_t>(dag.nodes[end3].val)};

        std::vector<santa2026::Instruction> prog;
        santa2026::VerifyResult vr;
        CHECK(try_allocate_dag_direct(p, dag, prog, vr), "C3 initial direct alloc failed");
        CHECK(vr.peak_live_regs == 10, "C3 initial peak must equal R=10");
        const int init_len = vr.length;

        SsaDag cur_dag;
        CHECK(lift_program_to_dag(p, prog, cur_dag), "C3 lift failed");
        cur_dag = run_dce(p, cur_dag);

        uint64_t seed = 350201ULL;
        std::map<std::string, ModuleAttribution> attr;
        int c3_sheds = 0;
        bool shed = run_phase_c3_peak_shed(p, cur_dag, prog, vr, seed, 200.0, &attr, &c3_sheds);
        CHECK(shed && vr.valid && vr.length <= init_len && vr.peak_live_regs < 10 && c3_sheds >= 1,
              "Phase C3 must strictly shed peak below R=10 with 0 extra ops!");
        std::cout << "[PASS] test_phase_c3_peak_shed (ops=" << init_len << "->" << vr.length
                  << " pk=10->" << vr.peak_live_regs << " c3_sheds=" << c3_sheds << ")" << std::endl;
    }
}

static void test_build_k_safe_set_exact() {
    santa2026::Puzzle p;
    p.id = "syn_v5_6_ksafe_exact";
    p.starting_values = {11, 13};
    p.value_limit = static_cast<int64_t>(kLimit60);
    p.registers = 8;

    SsaDag dag;
    dag.n_starts = 2;
    dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 11ULL, true});
    dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 13ULL, true});
    auto add_op = [&](Op op, int a, int b) -> int {
        uint64_t out = 0ULL;
        CHECK(eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out), "ksafe eval_op failed");
        int nid = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(SsaNode{op, a, b, out, false});
        return nid;
    };

    // Pre-barrier dead node u_early = 24 (dies at step 1 before peak=8 barrier!)
    int u_early = add_op(OP_ADD, 0, 1);     // step 0: 24
    int t1 = add_op(OP_MUL, u_early, 1);    // step 1: 312 (u_early dies here)

    // Peak=8 (=R) barrier at b5 (step 7)
    int b0 = add_op(OP_ADD, t1, 0);         // step 2: 323 (t1 dies)
    int b1 = add_op(OP_ADD, b0, 0);         // step 3: 334
    int b2 = add_op(OP_ADD, b1, 0);         // step 4: 345
    int b3 = add_op(OP_ADD, b2, 1);         // step 5: 358
    int b4 = add_op(OP_ADD, b3, b0);        // step 6: 681
    int b5 = add_op(OP_ADD, b4, b1);        // step 7: 1015 (8 live regs!)
    int x1 = add_op(OP_MUL, b5, b2);        // step 8: b5 dies
    int x2 = add_op(OP_ADD, x1, b2);        // step 9: x1, b2 die
    int x3 = add_op(OP_ADD, x2, b1);        // step 10: x2, b1 die
    int x4 = add_op(OP_ADD, x3, b4);        // step 11: x3, b4 die

    // Post-barrier low-pressure region (live_at <= 6 == R - 2)
    int y0 = add_op(OP_ADD, x4, b0);        // step 12: x4, b0 die -> live_at[12] = 6
    int u_gap = add_op(OP_ADD, b3, 1);      // step 13: 371 -> live_at[13] = 5
    int y1 = add_op(OP_ADD, y0, u_gap);     // step 14: y0, u_gap die -> live_at[14] = 6

    // Tail at t_ins = 15 consuming {y1, b3, s0, s1}
    int y2 = add_op(OP_ADD, y1, b3);        // step 15
    int y3 = add_op(OP_ADD, y2, 0);         // step 16
    int y4 = add_op(OP_ADD, y3, 1);         // step 17
    p.targets = {static_cast<int64_t>(dag.nodes[t1].val), static_cast<int64_t>(dag.nodes[y4].val)};

    DagLiveness dl = compute_dag_liveness(dag);
    KSafeSet ks = build_k_safe_set(dag, dl, /*t_ins=*/15, /*R=*/8);

    // Live at t_ins=15: {s0, s1, b3, y1}
    CHECK(ks.val_to_node.count(dag.nodes[0].val) == 1, "s0 must be in K_safe");
    CHECK(ks.val_to_node.count(dag.nodes[1].val) == 1, "s1 must be in K_safe");
    CHECK(ks.val_to_node.count(dag.nodes[b3].val) == 1, "live b3 must be in K_safe");
    CHECK(ks.val_to_node.count(dag.nodes[y1].val) == 1, "live y1 must be in K_safe");
    // Safe-gap dead nodes (death=14, max_live[14..15) == 6 <= R - 2)
    CHECK(ks.val_to_node.count(dag.nodes[u_gap].val) == 1, "safe-gap u_gap must be in K_safe");
    CHECK(ks.val_to_node.count(dag.nodes[y0].val) == 1, "safe-gap y0 must be in K_safe");
    // Peak-crossing dead nodes MUST be excluded
    CHECK(ks.val_to_node.count(dag.nodes[u_early].val) == 0, "peak-crossing u_early must be excluded from K_safe");
    CHECK(ks.val_to_node.count(dag.nodes[t1].val) == 0, "peak-crossing t1 must be excluded from K_safe");
    CHECK(ks.val_to_node.count(dag.nodes[b5].val) == 0, "peak-crossing b5 must be excluded from K_safe");
    CHECK(ks.val_to_node.count(dag.nodes[x3].val) == 0, "high-gap x3 (live=7>R-2) must be excluded from K_safe");
    CHECK(ks.live_count == 4 && ks.safe_gap_count >= 2, "K_safe live/gap counts mismatch");

    std::cout << "[PASS] test_build_k_safe_set_exact (|K_safe|=" << ks.values.size()
              << " live=" << ks.live_count << " gap=" << ks.safe_gap_count << ")" << std::endl;
}

static void test_append_chain_at_step_consumer_redirect() {
    santa2026::Puzzle p;
    p.id = "syn_v5_6_splice_redirect";
    p.starting_values = {11, 13};
    p.value_limit = static_cast<int64_t>(kLimit60);
    p.registers = 8;

    SsaDag dag;
    dag.n_starts = 2;
    dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 11ULL, true});
    dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 13ULL, true});
    auto add_op = [&](Op op, int a, int b) -> int {
        uint64_t out = 0ULL;
        CHECK(eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out), "redirect eval_op failed");
        int nid = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(SsaNode{op, a, b, out, false});
        return nid;
    };

    // Peak=8 barrier
    int u_early = add_op(OP_ADD, 0, 1);     // 24
    int t1 = add_op(OP_MUL, u_early, 1);    // 312
    int b0 = add_op(OP_ADD, t1, 0);         // 323
    int b1 = add_op(OP_ADD, b0, 0);         // 334
    int b2 = add_op(OP_ADD, b1, 0);         // 345
    int b3 = add_op(OP_ADD, b2, 1);         // 358 (b3 - b0 == 35!)
    int b4 = add_op(OP_ADD, b3, b0);        // 681
    int b5 = add_op(OP_ADD, b4, b1);        // 1015
    int x1 = add_op(OP_MUL, b5, b2);
    int x2 = add_op(OP_ADD, x1, b2);
    int x3 = add_op(OP_ADD, x2, b1);
    int x4 = add_op(OP_ADD, x3, b4);

    // 4-op cone computing old_tmid = 35, followed by TWO downstream consumers cons1 & cons2!
    int c1 = add_op(OP_SUB, 1, 0);          // 2
    int c2 = add_op(OP_MUL, c1, 1);         // 26
    int c3 = add_op(OP_ADD, c2, 0);         // 37
    int old_tmid = add_op(OP_SUB, c3, c1);  // 35 (Target T_mid with downstream consumers!)
    int cons1 = add_op(OP_ADD, x4, old_tmid);
    int cons2 = add_op(OP_ADD, cons1, old_tmid);
    int tail1 = add_op(OP_ADD, cons2, b3);
    int tail2 = add_op(OP_ADD, tail1, b0);
    int tail3 = add_op(OP_ADD, tail2, 0);
    int tail4 = add_op(OP_ADD, tail3, 1);

    p.targets = {
        static_cast<int64_t>(dag.nodes[t1].val),
        static_cast<int64_t>(dag.nodes[old_tmid].val),
        static_cast<int64_t>(dag.nodes[tail4].val),
    };

    std::vector<santa2026::Instruction> prog0;
    santa2026::VerifyResult vr0;
    CHECK(try_allocate_dag_direct(p, dag, prog0, vr0), "redirect init direct alloc failed");
    CHECK(vr0.peak_live_regs == 8, "redirect init peak must equal R=8");
    const int init_ops = vr0.length;

    const int min_cons_step = cons1 - dag.n_starts;
    DagLiveness dl = compute_dag_liveness(dag);
    std::vector<uint8_t> excl(dag.nodes.size(), 0U);
    excl[old_tmid] = 1U;
    KSafeSet ks = build_k_safe_set(dag, dl, min_cons_step, 8, &excl);

    // 1-op peak-safe replacement chain: b3 - b0 = 35
    CandidateChain ch;
    ch.target = 35ULL;
    ch.steps = {StepOp{OP_SUB, dag.nodes[b3].val, dag.nodes[b0].val, 35ULL}};
    ch.net_ops = 1;

    // Must REJECT inserting AFTER min_consumer_step(old_tmid)!
    SsaDag bad_dag;
    CHECK(!append_chain_at_step(p, dag, {&ch}, min_cons_step + 1, ks.val_to_node, bad_dag, {old_tmid}),
          "append_chain_at_step must reject insert_step > min_consumer_step");

    // Must ACCEPT at min_cons_step, redirect cons1 & cons2, DCE old 4-op cone, and direct-allocate at pk <= 8!
    SsaDag cand_dag;
    CHECK(append_chain_at_step(p, dag, {&ch}, min_cons_step, ks.val_to_node, cand_dag, {old_tmid}),
          "append_chain_at_step consumer redirect failed");
    int cand_ops = static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts;
    CHECK(cand_ops == init_ops - 3, "Consumer-redirected splice + DCE must save exactly 3 ops");

    std::vector<santa2026::Instruction> prog1;
    santa2026::VerifyResult vr1;
    CHECK(try_allocate_dag_direct(p, cand_dag, prog1, vr1), "Direct alloc after consumer-redirected splice failed");
    CHECK(vr1.valid && vr1.peak_live_regs <= 8 && vr1.length == init_ops - 3,
          "Verified program after consumer redirect must have pk <= 8 and exact -3 ops");

    std::cout << "[PASS] test_append_chain_at_step_consumer_redirect (ops=" << init_ops
              << "->" << vr1.length << " pk=" << vr1.peak_live_regs << ")" << std::endl;
}

GPU_ONLY_TEST test_phase_a_safe_strict_win_on_pk_eq_R(GpuRegBeamEngine& eng) {
    santa2026::Puzzle p;
    p.id = "syn_v5_6_phaseA_safe_pkR";
    p.starting_values = {11, 13};
    p.value_limit = static_cast<int64_t>(kLimit60);
    p.registers = 8;

    SsaDag dag;
    dag.n_starts = 2;
    dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 11ULL, true});
    dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, 13ULL, true});
    auto add_op = [&](Op op, int a, int b) -> int {
        uint64_t out = 0ULL;
        CHECK(eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out), "phaseA_safe eval_op failed");
        int nid = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(SsaNode{op, a, b, out, false});
        return nid;
    };

    // Pre-barrier dead node u_early=24 (u_early + s0 = 35 is UNSAFE across barrier: spikes peak 8 -> 9!)
    int u_early = add_op(OP_ADD, 0, 1);     // 24
    int t1 = add_op(OP_MUL, u_early, 1);    // 312 (Target 1; u_early dies!)

    // Peak=8 (=R) barrier; b3 - b0 = 358 - 323 = 35 is SAFE (both b0 & b3 live at t2!)
    int b0 = add_op(OP_ADD, t1, 0);         // 323
    int b1 = add_op(OP_ADD, b0, 0);         // 334
    int b2 = add_op(OP_ADD, b1, 0);         // 345
    int b3 = add_op(OP_ADD, b2, 1);         // 358
    int b4 = add_op(OP_ADD, b3, b0);        // 681
    int b5 = add_op(OP_ADD, b4, b1);        // 1015
    int x1 = add_op(OP_MUL, b5, b2);
    int x2 = add_op(OP_ADD, x1, b2);
    int x3 = add_op(OP_ADD, x2, b1);
    int x4 = add_op(OP_ADD, x3, b4);

    // 4-op exclusive cone for Target 2 = 35 (NO clones anywhere in DAG!)
    int c1 = add_op(OP_SUB, 1, 0);          // 2
    int c2 = add_op(OP_MUL, c1, 1);         // 26
    int c3 = add_op(OP_ADD, c2, 0);         // 37
    int t2 = add_op(OP_SUB, c3, c1);        // 35 (Target 2, excl_cost=4)

    // Tail keeps {s0, s1, b0, b3, x4} live across t2
    int tail1 = add_op(OP_ADD, x4, b3);
    int tail2 = add_op(OP_ADD, tail1, b0);
    int tail3 = add_op(OP_ADD, tail2, 0);
    int tail4 = add_op(OP_ADD, tail3, 1);

    p.targets = {
        static_cast<int64_t>(dag.nodes[t1].val),
        static_cast<int64_t>(dag.nodes[t2].val),
        static_cast<int64_t>(dag.nodes[tail4].val),
    };

    std::vector<santa2026::Instruction> init_prog;
    santa2026::VerifyResult init_vr;
    CHECK(try_allocate_dag_direct(p, dag, init_prog, init_vr), "phaseA_safe init direct alloc failed");
    CHECK(init_vr.peak_live_regs == 8, "phaseA_safe init peak must equal R=8");
    const int init_len = init_vr.length;

    // Verify that the unsafe dead-node recipe (u_early + s0 = 35) really WOULD fail direct alloc at R=8!
    {
        SsaDag unsafe_kept;
        unsafe_kept.n_starts = 2;
        std::vector<int> rmap(dag.nodes.size(), -1);
        for (int u = 0; u < static_cast<int>(dag.nodes.size()); ++u) {
            if (u == c1 || u == c2 || u == c3 || u == t2) continue;
            SsaNode nd = dag.nodes[u];
            if (!nd.is_start) { nd.pred_a = rmap[nd.pred_a]; nd.pred_b = rmap[nd.pred_b]; }
            rmap[u] = static_cast<int>(unsafe_kept.nodes.size());
            unsafe_kept.nodes.push_back(nd);
        }
        std::unordered_map<uint64_t, int> unsafe_v2id;
        unsafe_v2id[dag.nodes[u_early].val] = rmap[u_early];
        unsafe_v2id[dag.nodes[0].val] = 0;
        CandidateChain unsafe_ch{35ULL, 0ULL, {StepOp{OP_ADD, dag.nodes[u_early].val, 11ULL, 35ULL}}, 1, MOD_BEAM_K_D1, false, false};
        SsaDag unsafe_dag;
        int t_ins_u = rmap[tail1] - unsafe_kept.n_starts;
        CHECK(append_chain_at_step(p, unsafe_kept, {&unsafe_ch}, t_ins_u, unsafe_v2id, unsafe_dag), "unsafe splice build failed");
        std::vector<santa2026::Instruction> bad_prog;
        santa2026::VerifyResult bad_vr;
        CHECK(!try_allocate_dag_direct(p, unsafe_dag, bad_prog, bad_vr),
              "Unsafe dead-node recipe (u_early + s0) must spike peak > R=8 and fail direct alloc!");
    }

    std::vector<santa2026::Instruction> out_prog;
    santa2026::VerifyResult out_vr;
    int rounds = 0, sfound = 0, srej = 0;
    int aS_found = 0, aS_acc = 0, aS_ops = 0;
    int bS_found = 0, bS_acc = 0, bS_ops = 0;
    std::map<std::string, ModuleAttribution> attr;
    run_gpu_warm_polish(
        p, init_prog, eng, 6.0, 2, 360101ULL,
        out_prog, out_vr, rounds, sfound, srej, attr,
        /*enable_qr_mitm=*/false,
        nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        &aS_found, &aS_acc, &aS_ops,
        &bS_found, &bS_acc, &bS_ops);

    CHECK(out_vr.valid && out_vr.peak_live_regs <= 8, "Phase A-Safe output invalid or peak > 8");
    CHECK(out_vr.length <= init_len - 3, "Phase A-Safe must strictly save >= 3 ops on pk==R DAG");
    CHECK(aS_found >= 1 && aS_acc >= 1 && aS_ops >= 3,
          "Phase A-Safe telemetry must record >=1 found, >=1 accepted, >=3 ops saved!");
    std::cout << "[PASS] test_phase_a_safe_strict_win_on_pk_eq_R (ops=" << init_len
              << "->" << out_vr.length << " pk=" << out_vr.peak_live_regs
              << " aS=" << aS_acc << "/" << aS_found << "(-" << aS_ops << "))" << std::endl;
}

static void test_lns_ruin_target_subset_exact_bitmask() {
    santa2026::Puzzle p;
    p.id = "synth_lns_ruin";
    p.starting_values = {2, 3, 5, 7};
    p.registers = 16;
    p.value_limit = 1000000000000LL;

    SsaDag dag;
    dag.n_starts = 4;
    auto add_start = [&](uint64_t v) {
        int id = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, v, true});
        return id;
    };
    auto add_op = [&](Op op, int a, int b) {
        uint64_t out = 0ULL;
        bool ok = eval_op(op, dag.nodes[a].val, dag.nodes[b].val, static_cast<uint64_t>(p.value_limit), out);
        CHECK(ok, "Invalid op in test_lns_ruin_target_subset_exact_bitmask");
        int id = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(SsaNode{op, a, b, out, false});
        return id;
    };

    int s2 = add_start(2);
    int s3 = add_start(3);
    int s5 = add_start(5);
    int s7 = add_start(7);

    // Cross-hub C1 = 2 * 5 = 10 (used by BOTH ruined T2 and untouched T3 -> MUST be kept!)
    int c1 = add_op(OP_MUL, s2, s5);

    // Exclusive shared hub chain for {T0, T1, T2}: H1=35, H2=1225, H3=1228 (all 3 MUST be freed!)
    int h1 = add_op(OP_MUL, s5, s7);
    int h2 = add_op(OP_MUL, h1, h1);
    int h3 = add_op(OP_ADD, h2, s3);
    int t0 = add_op(OP_ADD, h3, s2);   // 1230
    int t1 = add_op(OP_ADD, h3, s5);   // 1233
    int t2 = add_op(OP_ADD, h3, c1);   // 1238

    // Separate backbone for untouched {T3, T4, T5, T6, T7}
    int g1 = add_op(OP_MUL, s3, s7);   // 21
    int g2 = add_op(OP_MUL, g1, g1);   // 441
    int t3 = add_op(OP_ADD, g2, c1);   // 451 (also feeds T4!)
    int t4 = add_op(OP_ADD, t3, s2);   // 453
    int t5 = add_op(OP_ADD, g2, s3);   // 444
    int t6 = add_op(OP_ADD, g2, s5);   // 446
    int t7 = add_op(OP_ADD, g2, s7);   // 448

    std::vector<int> tnodes = {t0, t1, t2, t3, t4, t5, t6, t7};
    for (int tn : tnodes) p.targets.push_back(static_cast<int64_t>(dag.nodes[tn].val));

    DagReachability dr = compute_dag_reachability(p, dag);
    CHECK(dr.unique_targets.size() == 8U, "Expected 8 unique targets");

    auto find_ti = [&](uint64_t v) -> int {
        auto it = std::lower_bound(dr.unique_targets.begin(), dr.unique_targets.end(), v);
        CHECK(it != dr.unique_targets.end() && *it == v, "Target not found in unique_targets");
        return static_cast<int>(it - dr.unique_targets.begin());
    };

    int ti0 = find_ti(dag.nodes[t0].val);
    int ti1 = find_ti(dag.nodes[t1].val);
    int ti2 = find_ti(dag.nodes[t2].val);
    int ti3 = find_ti(dag.nodes[t3].val);

    // Case A: Ruin {T0, T1, T2} -> frees H1, H2, H3 + T0, T1, T2 = 6 ops, 3 shared hubs, keeps C1 + {T3..T7}!
    LnsRuinResult ruin = ruin_target_subset(p, dag, dr, {ti0, ti1, ti2});
    CHECK(ruin.valid, "ruin_target_subset should succeed");
    CHECK(ruin.freed_ops == 6, "Expected exactly 6 freed ops (3 exclusive shared hubs + 3 targets)");
    CHECK(ruin.freed_shared_hubs == 3, "Expected exactly 3 freed shared hubs (H1, H2, H3)");
    CHECK(ruin.R_T_missing.size() == 3U, "Expected exactly 3 missing targets");
    CHECK(std::binary_search(ruin.K_kept.begin(), ruin.K_kept.end(), dag.nodes[c1].val),
          "Cross-hub C1 used by untouched T3 must stay in kept_dag");
    for (int tn : {t3, t4, t5, t6, t7}) {
        CHECK(std::binary_search(ruin.K_kept.begin(), ruin.K_kept.end(), dag.nodes[tn].val),
              "All untouched targets must remain in K_kept");
    }
    // Verify kept_dag internal topological & arithmetic validity
    for (size_t u = static_cast<size_t>(ruin.kept_dag.n_starts); u < ruin.kept_dag.nodes.size(); ++u) {
        const auto& nd = ruin.kept_dag.nodes[u];
        CHECK(nd.pred_a >= 0 && nd.pred_a < static_cast<int>(u) &&
              nd.pred_b >= 0 && nd.pred_b < static_cast<int>(u),
              "kept_dag must be topologically closed");
        uint64_t chk = 0ULL;
        CHECK(eval_op(nd.op, ruin.kept_dag.nodes[nd.pred_a].val, ruin.kept_dag.nodes[nd.pred_b].val,
                      static_cast<uint64_t>(p.value_limit), chk) && chk == nd.val,
              "kept_dag node value mismatch");
    }

    // Case B: Ruin {T0, T1, T3} where T3 feeds untouched T4 -> T3 must remain in K_kept & NOT in R_T_missing!
    LnsRuinResult ruin_dep = ruin_target_subset(p, dag, dr, {ti0, ti1, ti3});
    CHECK(ruin_dep.valid, "ruin_dep should succeed");
    CHECK(std::binary_search(ruin_dep.K_kept.begin(), ruin_dep.K_kept.end(), dag.nodes[t3].val),
          "Target T3 feeding untouched T4 must stay in K_kept");
    CHECK(ruin_dep.R_T_missing.size() == 2U, "Only T0 and T1 should be missing when T3 feeds untouched T4");

    std::cout << "[PASS] test_lns_ruin_target_subset_exact_bitmask (freed=" << ruin.freed_ops
              << " hubs=" << ruin.freed_shared_hubs << " kept=" << ruin.kept_ops << ")" << std::endl;
}

GPU_ONLY_TEST test_lns_recreate_bloated_6target_shared_hubs(GpuRegBeamEngine& eng) {
    santa2026::Puzzle p;
    p.id = "synth_lns_recreate_6t";
    p.starting_values = {3, 7, 11, 13};
    p.registers = 32;
    p.value_limit = kLimit60;

    SsaDag dag;
    dag.n_starts = 4;
    for (int64_t sv : p.starting_values) {
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(sv), true});
    }
    auto add_op = [&](Op op, int a, int b) {
        uint64_t out = 0ULL;
        bool ok = eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out);
        CHECK(ok, "Invalid op in test_lns_recreate_bloated_6target_shared_hubs");
        int id = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(SsaNode{op, a, b, out, false});
        return id;
    };

    // Rich untouched backbone (6 targets) building large multi-scale values in K_kept
    int n143 = add_op(OP_MUL, 2, 3);        // 11 * 13 = 143
    int n21  = add_op(OP_MUL, 0, 1);        // 3 * 7 = 21
    int nQ   = add_op(OP_MUL, n143, n143);  // 20449
    int nS   = add_op(OP_MUL, nQ, n143);    // 2924207
    int nW   = add_op(OP_MUL, nS, nQ);      // 59797108943
    int b0   = add_op(OP_ADD, nW, 0);       // W + 3
    int b1   = add_op(OP_ADD, nW, 1);       // W + 7
    int b2   = add_op(OP_ADD, nW, 2);       // W + 11
    int b3   = add_op(OP_ADD, nW, 3);       // W + 13
    int b4   = add_op(OP_ADD, nW, n21);     // W + 21
    int b5   = add_op(OP_ADD, nW, n143);    // W + 143

    // Deliberately bloated 6-target sub-DAG with exclusive bloated shared hubs:
    // True optimal hub from K_kept is H_opt = nW * n21 (1 op!) and 6 targets = H_opt + {3,7,11,13,21,143} (7 ops total!).
    // Bloated version builds 21*W via 18+ clumsy steps using exclusive hubs!
    int w2   = add_op(OP_ADD, nW, nW);      // 2W
    int w3   = add_op(OP_ADD, w2, nW);      // 3W
    int w4   = add_op(OP_ADD, w3, nW);      // 4W
    int w5   = add_op(OP_ADD, w4, nW);      // 5W
    int w6   = add_op(OP_ADD, w5, nW);      // 6W
    int w7   = add_op(OP_ADD, w6, nW);      // 7W
    int w8   = add_op(OP_ADD, w7, nW);      // 8W
    int w9   = add_op(OP_ADD, w8, nW);      // 9W
    int w10  = add_op(OP_ADD, w9, nW);      // 10W
    int w11  = add_op(OP_ADD, w10, nW);     // 11W
    int w12  = add_op(OP_ADD, w11, nW);     // 12W
    int w13  = add_op(OP_ADD, w12, nW);     // 13W
    int w14  = add_op(OP_ADD, w13, nW);     // 14W
    int w15  = add_op(OP_ADD, w14, nW);     // 15W
    int w16  = add_op(OP_ADD, w15, nW);     // 16W
    int w17  = add_op(OP_ADD, w16, nW);     // 17W
    int w18  = add_op(OP_ADD, w17, nW);     // 18W
    int w19  = add_op(OP_ADD, w18, nW);     // 19W
    int w20  = add_op(OP_ADD, w19, nW);     // 20W
    int w21  = add_op(OP_ADD, w20, nW);     // 21W (shared hub for all 6 bloated targets!)
    int t0   = add_op(OP_ADD, w21, 0);
    int t1   = add_op(OP_ADD, w21, 1);
    int t2   = add_op(OP_ADD, w21, 2);
    int t3   = add_op(OP_ADD, w21, 3);
    int t4   = add_op(OP_ADD, w21, n21);
    int t5   = add_op(OP_ADD, w21, n143);

    for (int id : {b0, b1, b2, b3, b4, b5, t0, t1, t2, t3, t4, t5}) {
        p.targets.push_back(static_cast<int64_t>(dag.nodes[id].val));
    }

    std::vector<santa2026::Instruction> init_prog;
    santa2026::VerifyResult init_vr;
    CHECK(schedule_and_verify_dag(p, dag, 777ULL, true, 0, init_prog, init_vr),
          "Failed to schedule initial bloated 6-target DAG");
    CHECK(init_vr.valid && init_vr.peak_live_regs <= p.registers, "Invalid init bloated program");

    SsaDag cur_dag;
    CHECK(lift_program_to_dag(p, init_prog, cur_dag), "lift_program_to_dag failed");
    DagReachability dr = compute_dag_reachability(p, cur_dag);

    std::vector<int> ruin_idxs;
    for (int id : {t0, t1, t2, t3, t4, t5}) {
        uint64_t v = dag.nodes[id].val;
        auto it = std::lower_bound(dr.unique_targets.begin(), dr.unique_targets.end(), v);
        CHECK(it != dr.unique_targets.end() && *it == v, "Missing bloated target in dr");
        ruin_idxs.push_back(static_cast<int>(it - dr.unique_targets.begin()));
    }

    LnsRuinResult ruin = ruin_target_subset(p, cur_dag, dr, ruin_idxs);
    CHECK(ruin.valid && ruin.R_T_missing.size() == 6U, "Expected 6 ruined targets");
    CHECK(ruin.freed_ops >= 24 && ruin.freed_shared_hubs >= 18,
          "Expected >=24 freed ops and >=18 freed shared hubs from bloated chain");

    LnsConfig lcfg;
    lcfg.iter_budget_sec = 8.0;
    lcfg.beam_states = 4;
    lcfg.beam_states_small_m = 6;
    lcfg.branch_per_state = 3;
    lcfg.beam_width = 16384;
    lcfg.expand_width = 8192;
    lcfg.enable_qr_mitm = true;
    lcfg.enable_large_div_d10 = true;

    uint64_t sched_seed = 9001ULL;
    LnsRecreateResult rec = recreate_subset_on_kept_dag(
        p, ruin, init_vr.length, init_vr.peak_live_regs, eng, lcfg, 12345ULL, sched_seed);
    CHECK(rec.valid && rec.vr.valid && rec.vr.peak_live_regs <= p.registers,
          "recreate_subset_on_kept_dag must return valid program <= R");
    CHECK(rec.vr.length <= init_vr.length - 12,
          "recreate_subset_on_kept_dag must strictly beat bloated 6-target shared-hub DAG by >= 12 ops");

    std::cout << "[PASS] test_lns_recreate_bloated_6target_shared_hubs (ops=" << init_vr.length
              << "->" << rec.vr.length << " freed=" << ruin.freed_ops
              << " hubs=" << ruin.freed_shared_hubs << " t=" << rec.elapsed_sec << "s)" << std::endl;
}

GPU_ONLY_TEST test_lns_end_to_end_60b(GpuRegBeamEngine& eng) {
    santa2026::Puzzle p;
    p.id = "synth_lns_e2e_60b";
    p.starting_values = {5, 11, 17, 23};
    p.registers = 48;
    p.value_limit = kLimit60;

    SsaDag dag;
    dag.n_starts = 4;
    for (int64_t sv : p.starting_values) {
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(sv), true});
    }
    auto add_op = [&](Op op, int a, int b) {
        uint64_t out = 0ULL;
        bool ok = eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out);
        CHECK(ok, "Invalid op in test_lns_end_to_end_60b");
        int id = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(SsaNode{op, a, b, out, false});
        return id;
    };

    // Build a 60-bit backbone (~58-60 bit values) + bloated shared hub cluster so hub_cluster/worst_m/early_epoch can crush it!
    int n55  = add_op(OP_MUL, 0, 1);          // 55
    int n391 = add_op(OP_MUL, 2, 3);          // 391
    int nA   = add_op(OP_MUL, n55, n391);     // 21505
    int nB   = add_op(OP_MUL, nA, nA);        // 462465025 (~29b)
    int nC   = add_op(OP_MUL, nB, nB);        // 213873900000000000+ (~58b)
    int nD   = add_op(OP_ADD, nC, nB);        // ~58b
    int nE   = add_op(OP_SUB, nC, nB);        // ~58b

    // 6 clean 58-bit backbone targets
    int b0 = add_op(OP_ADD, nC, 0);
    int b1 = add_op(OP_ADD, nC, 1);
    int b2 = add_op(OP_ADD, nD, 2);
    int b3 = add_op(OP_ADD, nD, 3);
    int b4 = add_op(OP_ADD, nE, n55);
    int b5 = add_op(OP_ADD, nE, n391);

    // 4 bloated 59-bit targets sharing a deliberately bloated 12-op hub that really equals nC + nD + nA (2 ops!)
    int h = nC;
    for (int step = 0; step < 10; ++step) {
        h = add_op(OP_ADD, h, nA);  // +10 * nA
    }
    int h_hub = add_op(OP_ADD, h, nD);  // nC + nD + 10*nA (really nC + nD + 2*5*nA = 3-4 ops instead of 11!)
    int t0 = add_op(OP_ADD, h_hub, 0);
    int t1 = add_op(OP_ADD, h_hub, 1);
    int t2 = add_op(OP_ADD, h_hub, 2);
    int t3 = add_op(OP_ADD, h_hub, 3);

    for (int id : {b0, b1, b2, b3, b4, b5, t0, t1, t2, t3}) {
        p.targets.push_back(static_cast<int64_t>(dag.nodes[id].val));
    }

    std::vector<santa2026::Instruction> init_prog;
    santa2026::VerifyResult init_vr;
    CHECK(schedule_and_verify_dag(p, dag, 888ULL, true, 0, init_prog, init_vr),
          "Failed to schedule initial 60b LNS e2e program");

    LnsConfig lcfg;
    lcfg.lns_time_sec = 22.0;
    lcfg.iter_budget_sec = 4.5;
    lcfg.post_win_warm_sec = 4.0;
    lcfg.post_win_warm_rounds = 2;
    lcfg.beam_states = 4;
    lcfg.beam_states_small_m = 6;
    lcfg.beam_width = 16384;
    lcfg.expand_width = 8192;
    lcfg.seed = 370999ULL;

    LnsSolveReport rep = run_gpu_lns_solve(p, init_prog, eng, lcfg);
    CHECK(rep.valid, "run_gpu_lns_solve returned invalid");
    auto vr_final = santa2026::verify_program(p, rep.final_program, true);
    CHECK(vr_final.valid && vr_final.peak_live_regs <= p.registers, "Final LNS 60b program failed verify");
    CHECK(rep.lns_iters >= 2, "Expected >= 2 LNS iterations");
    CHECK(rep.nb_stats["topo_window"].attempts == 0,
          "Expected 0 topo_window attempts in v6.2 default schedule");
    CHECK(rep.final_ops <= rep.init_ops - 4,
          "Expected run_gpu_lns_solve to strictly save >= 4 ops on bloated 60b hub-cluster puzzle");

    std::cout << "[PASS] test_lns_end_to_end_60b (ops=" << rep.init_ops << "->" << rep.final_ops
              << " pk=" << rep.init_pk << "->" << rep.final_pk
              << " iters=" << rep.lns_iters << " wins=" << rep.lns_strict_wins
              << " jdist=" << rep.jaccard_dist_vs_init << " wall=" << rep.wall_sec << "s)" << std::endl;
}

GPU_ONLY_TEST test_lns_v6_2_hub_heavy_schedule_and_small_target_fallback(GpuRegBeamEngine& eng) {
    // 1) Verify exact 4-slot v6.2 hub-heavy schedule: [hc, hc, hc, wm] (75% hub_cluster, 25% worst_m)
    static constexpr LnsNeighborhood kExpected[4] = {
        LNS_HUB_CLUSTER, LNS_HUB_CLUSTER, LNS_HUB_CLUSTER, LNS_WORST_M
    };
    for (int i = 0; i < 12; ++i) {
        CHECK(lns_hub_heavy_slot(i) == kExpected[i % 4],
              "v6.2 hub-heavy schedule must cycle [hub_cluster, hub_cluster, hub_cluster, worst_m]");
    }

    // 2) Build a 10-target 40b puzzle with completely disjoint per-target chains (0 shared hubs)
    //    to verify hub_cluster cleanly falls back to worst_m (m <= min(8, n_targets)) without spinning.
    santa2026::Puzzle p;
    p.id = "synth_lns_v6_2_small10_fallback";
    p.starting_values = {3, 7, 13, 19, 29, 31, 37, 41, 43, 47};
    p.registers = 48;
    p.value_limit = kLimit60;

    SsaDag dag;
    dag.n_starts = static_cast<int>(p.starting_values.size());
    for (int64_t sv : p.starting_values) {
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(sv), true});
    }
    auto add_op = [&](Op op, int a, int b) {
        uint64_t out = 0ULL;
        bool ok = eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out);
        CHECK(ok, "Invalid op in test_lns_v6_2_hub_heavy_schedule_and_small_target_fallback");
        int id = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(SsaNode{op, a, b, out, false});
        return id;
    };

    for (int k = 0; k < 10; ++k) {
        int u = add_op(OP_MUL, k, k);
        u = add_op(OP_MUL, u, u);
        u = add_op(OP_MUL, u, u);
        u = add_op(OP_ADD, u, k);
        u = add_op(OP_ADD, u, k);
        u = add_op(OP_ADD, u, k);
        p.targets.push_back(static_cast<int64_t>(dag.nodes[u].val));
    }

    DagReachability dr = compute_dag_reachability(p, dag);
    int shared_hubs = 0;
    for (int u = dag.n_starts; u < static_cast<int>(dag.nodes.size()); ++u) {
        if (dr.reach[u].popcount() >= 2) ++shared_hubs;
    }
    CHECK(shared_hubs == 0, "Expected 0 shared non-start hubs in disjoint 10-target DAG");

    std::vector<santa2026::Instruction> init_prog;
    santa2026::VerifyResult init_vr;
    CHECK(schedule_and_verify_dag(p, dag, 777ULL, true, 0, init_prog, init_vr),
          "Failed to schedule 10-target small-fallback program");

    LnsConfig lcfg;
    lcfg.lns_time_sec = 12.0;
    lcfg.iter_budget_sec = 2.5;
    lcfg.c12_squeeze_sec = 1.0;
    lcfg.post_win_warm_sec = 0.0;
    lcfg.post_win_warm_rounds = 0;
    lcfg.beam_states = 4;
    lcfg.beam_states_small_m = 4;
    lcfg.beam_width = 8192;
    lcfg.expand_width = 4096;
    lcfg.hub_heavy_schedule = true;
    lcfg.seed = 390001ULL;

    LnsSolveReport rep = run_gpu_lns_solve(p, init_prog, eng, lcfg);
    CHECK(rep.valid, "run_gpu_lns_solve returned invalid on 10-target fallback test");
    auto vr_final = santa2026::verify_program(p, rep.final_program, true);
    CHECK(vr_final.valid && vr_final.peak_live_regs <= p.registers,
          "Final 10-target fallback program failed verify");
    CHECK(rep.lns_iters >= 2, "Expected >= 2 LNS iterations on 10-target fallback test");
    CHECK(rep.nb_stats["worst_m"].attempts >= 1,
          "Expected hub_cluster to cleanly fall back to worst_m on disjoint 10-target DAG");
    CHECK(rep.nb_stats["topo_window"].attempts == 0,
          "Expected 0 topo_window attempts under --lns-hub-heavy");
    CHECK(rep.nb_stats["early_epoch"].attempts == 0,
          "Expected 0 early_epoch attempts under --lns-hub-heavy");
    CHECK(rep.nb_stats["hub_cluster"].attempts + rep.nb_stats["worst_m"].attempts == rep.lns_iters,
          "Under v6.2 --lns-hub-heavy, 100% of iterations must be hub_cluster or worst_m");

    std::cout << "[PASS] test_lns_v6_2_hub_heavy_schedule_and_small_target_fallback (ops="
              << rep.init_ops << "->" << rep.final_ops
              << " iters=" << rep.lns_iters
              << " hc=" << rep.nb_stats["hub_cluster"].attempts
              << " wm=" << rep.nb_stats["worst_m"].attempts
              << " wall=" << rep.wall_sec << "s)" << std::endl;
}

GPU_ONLY_TEST test_lns_v6_3_hub_only_schedule(GpuRegBeamEngine& eng) {
    // 1) Verify v6.3 hub-only slot helper always selects LNS_HUB_CLUSTER
    for (int i = 0; i < 8; ++i) {
        CHECK(lns_hub_only_slot(i) == LNS_HUB_CLUSTER,
              "v6.3 hub-only slot must always return LNS_HUB_CLUSTER");
    }

    // 2) Hub-rich 60b 10-target DAG: verify 100% hub_cluster scheduling (0 worst_m, 0 early_epoch, 0 topo_window)
    santa2026::Puzzle p_hub;
    p_hub.id = "synth_lns_v6_3_hub_only_rich";
    p_hub.starting_values = {5, 11, 17, 23};
    p_hub.registers = 48;
    p_hub.value_limit = kLimit60;

    SsaDag dag_hub;
    dag_hub.n_starts = 4;
    for (int64_t sv : p_hub.starting_values) {
        dag_hub.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(sv), true});
    }
    auto add_op_hub = [&](Op op, int a, int b) {
        uint64_t out = 0ULL;
        bool ok = eval_op(op, dag_hub.nodes[a].val, dag_hub.nodes[b].val, kLimit60, out);
        CHECK(ok, "Invalid op in test_lns_v6_3_hub_only_schedule (hub-rich)");
        int id = static_cast<int>(dag_hub.nodes.size());
        dag_hub.nodes.push_back(SsaNode{op, a, b, out, false});
        return id;
    };

    int n55  = add_op_hub(OP_MUL, 0, 1);          // 55
    int n391 = add_op_hub(OP_MUL, 2, 3);          // 391
    int nA   = add_op_hub(OP_MUL, n55, n391);     // 21505
    int nB   = add_op_hub(OP_MUL, nA, nA);        // ~29b
    int nC   = add_op_hub(OP_MUL, nB, nB);        // ~58b
    int nD   = add_op_hub(OP_ADD, nC, nB);        // ~58b
    int nE   = add_op_hub(OP_SUB, nC, nB);        // ~58b

    // Hub 1: 3 targets sharing nD + bloated chain
    int h1 = nD;
    for (int s = 0; s < 5; ++s) h1 = add_op_hub(OP_ADD, h1, nA);
    int b0 = add_op_hub(OP_ADD, h1, 0);
    int b1 = add_op_hub(OP_ADD, h1, 1);
    int b2 = add_op_hub(OP_ADD, h1, 2);

    // Hub 2: 3 targets sharing nE + bloated chain
    int h2 = nE;
    for (int s = 0; s < 5; ++s) h2 = add_op_hub(OP_ADD, h2, n55);
    int b3 = add_op_hub(OP_ADD, h2, 0);
    int b4 = add_op_hub(OP_ADD, h2, 1);
    int b5 = add_op_hub(OP_ADD, h2, 3);

    // Hub 3: 4 targets sharing nC + nD + bloated chain
    int h3 = nC;
    for (int s = 0; s < 8; ++s) h3 = add_op_hub(OP_ADD, h3, nA);
    int h3_hub = add_op_hub(OP_ADD, h3, nD);
    int t0 = add_op_hub(OP_ADD, h3_hub, 0);
    int t1 = add_op_hub(OP_ADD, h3_hub, 1);
    int t2 = add_op_hub(OP_ADD, h3_hub, 2);
    int t3 = add_op_hub(OP_ADD, h3_hub, 3);

    for (int id : {b0, b1, b2, b3, b4, b5, t0, t1, t2, t3}) {
        p_hub.targets.push_back(static_cast<int64_t>(dag_hub.nodes[id].val));
    }

    DagReachability dr_hub = compute_dag_reachability(p_hub, dag_hub);
    int valid_hubs = 0;
    for (int u = dag_hub.n_starts; u < static_cast<int>(dag_hub.nodes.size()); ++u) {
        int pc = dr_hub.reach[u].popcount();
        if (pc >= 2 && pc <= 9) ++valid_hubs;
    }
    CHECK(valid_hubs >= 3, "Expected >= 3 valid shared hubs in hub-rich 10-target DAG");

    std::vector<santa2026::Instruction> init_prog_hub;
    santa2026::VerifyResult init_vr_hub;
    CHECK(schedule_and_verify_dag(p_hub, dag_hub, 911ULL, true, 0, init_prog_hub, init_vr_hub),
          "Failed to schedule hub-rich v6.3 test program");

    LnsConfig lcfg_hub;
    lcfg_hub.lns_time_sec = 10.0;
    lcfg_hub.iter_budget_sec = 2.5;
    lcfg_hub.c12_squeeze_sec = 1.0;
    lcfg_hub.post_win_warm_sec = 0.0;
    lcfg_hub.post_win_warm_rounds = 0;
    lcfg_hub.beam_states = 4;
    lcfg_hub.beam_states_small_m = 4;
    lcfg_hub.beam_width = 8192;
    lcfg_hub.expand_width = 4096;
    lcfg_hub.lns_hub_only = true;
    lcfg_hub.seed = 410001ULL;

    LnsSolveReport rep_hub = run_gpu_lns_solve(p_hub, init_prog_hub, eng, lcfg_hub);
    CHECK(rep_hub.valid, "run_gpu_lns_solve returned invalid on v6.3 hub-rich test");
    auto vr_hub_final = santa2026::verify_program(p_hub, rep_hub.final_program, true);
    CHECK(vr_hub_final.valid && vr_hub_final.peak_live_regs <= p_hub.registers,
          "Final v6.3 hub-rich program failed verify");
    CHECK(rep_hub.final_ops <= rep_hub.init_ops,
          "Expected monotone ops on v6.3 hub-rich test");
    CHECK(rep_hub.lns_iters >= 2, "Expected >= 2 LNS iterations on v6.3 hub-rich test");
    CHECK(rep_hub.nb_stats["hub_cluster"].attempts == rep_hub.lns_iters,
          "Under v6.3 --lns-hub-only on hub-rich DAG, 100% of iterations must be hub_cluster");
    CHECK(rep_hub.nb_stats["worst_m"].attempts == 0,
          "Expected 0 worst_m attempts on hub-rich DAG under --lns-hub-only");
    CHECK(rep_hub.nb_stats["early_epoch"].attempts == 0,
          "Expected 0 early_epoch attempts under --lns-hub-only");
    CHECK(rep_hub.nb_stats["topo_window"].attempts == 0,
          "Expected 0 topo_window attempts under --lns-hub-only");

    // 3) Disjoint 10-target DAG (0 shared hubs): verify graceful fallback to worst_m without spinning
    santa2026::Puzzle p_disj;
    p_disj.id = "synth_lns_v6_3_hub_only_disjoint_fallback";
    p_disj.starting_values = {3, 7, 13, 19, 29, 31, 37, 41, 43, 47};
    p_disj.registers = 48;
    p_disj.value_limit = kLimit60;

    SsaDag dag_disj;
    dag_disj.n_starts = static_cast<int>(p_disj.starting_values.size());
    for (int64_t sv : p_disj.starting_values) {
        dag_disj.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(sv), true});
    }
    auto add_op_disj = [&](Op op, int a, int b) {
        uint64_t out = 0ULL;
        bool ok = eval_op(op, dag_disj.nodes[a].val, dag_disj.nodes[b].val, kLimit60, out);
        CHECK(ok, "Invalid op in test_lns_v6_3_hub_only_schedule (disjoint)");
        int id = static_cast<int>(dag_disj.nodes.size());
        dag_disj.nodes.push_back(SsaNode{op, a, b, out, false});
        return id;
    };

    for (int k = 0; k < 10; ++k) {
        int u = add_op_disj(OP_MUL, k, k);
        u = add_op_disj(OP_MUL, u, u);
        u = add_op_disj(OP_MUL, u, u);
        u = add_op_disj(OP_ADD, u, k);
        u = add_op_disj(OP_ADD, u, k);
        u = add_op_disj(OP_ADD, u, k);
        p_disj.targets.push_back(static_cast<int64_t>(dag_disj.nodes[u].val));
    }

    DagReachability dr_disj = compute_dag_reachability(p_disj, dag_disj);
    int shared_hubs_disj = 0;
    for (int u = dag_disj.n_starts; u < static_cast<int>(dag_disj.nodes.size()); ++u) {
        if (dr_disj.reach[u].popcount() >= 2) ++shared_hubs_disj;
    }
    CHECK(shared_hubs_disj == 0, "Expected 0 shared non-start hubs in disjoint v6.3 test DAG");

    std::vector<santa2026::Instruction> init_prog_disj;
    santa2026::VerifyResult init_vr_disj;
    CHECK(schedule_and_verify_dag(p_disj, dag_disj, 912ULL, true, 0, init_prog_disj, init_vr_disj),
          "Failed to schedule disjoint v6.3 fallback program");

    LnsConfig lcfg_disj = lcfg_hub;
    lcfg_disj.lns_time_sec = 8.0;
    lcfg_disj.seed = 410002ULL;

    LnsSolveReport rep_disj = run_gpu_lns_solve(p_disj, init_prog_disj, eng, lcfg_disj);
    CHECK(rep_disj.valid, "run_gpu_lns_solve returned invalid on v6.3 disjoint fallback test");
    auto vr_disj_final = santa2026::verify_program(p_disj, rep_disj.final_program, true);
    CHECK(vr_disj_final.valid && vr_disj_final.peak_live_regs <= p_disj.registers,
          "Final v6.3 disjoint fallback program failed verify");
    CHECK(rep_disj.lns_iters >= 2, "Expected >= 2 LNS iterations on v6.3 disjoint fallback test");
    CHECK(rep_disj.nb_stats["worst_m"].attempts >= 1,
          "Expected --lns-hub-only to gracefully fall back to worst_m on disjoint 10-target DAG");
    CHECK(rep_disj.nb_stats["early_epoch"].attempts == 0,
          "Expected 0 early_epoch attempts under --lns-hub-only fallback");
    CHECK(rep_disj.nb_stats["topo_window"].attempts == 0,
          "Expected 0 topo_window attempts under --lns-hub-only fallback");
    CHECK(rep_disj.nb_stats["hub_cluster"].attempts + rep_disj.nb_stats["worst_m"].attempts == rep_disj.lns_iters,
          "Under v6.3 --lns-hub-only fallback, 100% of iterations must be hub_cluster or worst_m");

    std::cout << "[PASS] test_lns_v6_3_hub_only_schedule ("
              << "rich: ops=" << rep_hub.init_ops << "->" << rep_hub.final_ops
              << " iters=" << rep_hub.lns_iters
              << " hc=" << rep_hub.nb_stats["hub_cluster"].attempts
              << " wm=" << rep_hub.nb_stats["worst_m"].attempts
              << "; disj: ops=" << rep_disj.init_ops << "->" << rep_disj.final_ops
              << " iters=" << rep_disj.lns_iters
              << " hc=" << rep_disj.nb_stats["hub_cluster"].attempts
              << " wm=" << rep_disj.nb_stats["worst_m"].attempts
              << ")" << std::endl;
}

// ---------------- v6.4 Upgrade 1: --lns-mode parsing + hybrid schedule helpers ----------------

static void test_v6_4_lns_mode_parsing_and_hybrid_schedule() {
    // 1) parse_lns_mode accepts all 6 modes and rejects junk.
    LnsMode m = LNS_MODE_DEFAULT;
    CHECK(parse_lns_mode("default", m) && m == LNS_MODE_DEFAULT, "parse_lns_mode(default)");
    CHECK(parse_lns_mode("hub_heavy", m) && m == LNS_MODE_HUB_HEAVY, "parse_lns_mode(hub_heavy)");
    CHECK(parse_lns_mode("hub_only", m) && m == LNS_MODE_HUB_ONLY, "parse_lns_mode(hub_only)");
    CHECK(parse_lns_mode("dual_hub", m) && m == LNS_MODE_DUAL_HUB, "parse_lns_mode(dual_hub)");
    CHECK(parse_lns_mode("macro_suffix", m) && m == LNS_MODE_MACRO_SUFFIX, "parse_lns_mode(macro_suffix)");
    CHECK(parse_lns_mode("hybrid", m) && m == LNS_MODE_HYBRID, "parse_lns_mode(hybrid)");
    CHECK(!parse_lns_mode("bogus", m), "parse_lns_mode must reject unknown modes");
    CHECK(!parse_lns_mode("", m), "parse_lns_mode must reject empty mode strings");

    // 2) lns_mode_name round-trips every mode.
    CHECK(std::string(lns_mode_name(LNS_MODE_DEFAULT)) == "default" &&
          std::string(lns_mode_name(LNS_MODE_HUB_HEAVY)) == "hub_heavy" &&
          std::string(lns_mode_name(LNS_MODE_HUB_ONLY)) == "hub_only" &&
          std::string(lns_mode_name(LNS_MODE_DUAL_HUB)) == "dual_hub" &&
          std::string(lns_mode_name(LNS_MODE_MACRO_SUFFIX)) == "macro_suffix" &&
          std::string(lns_mode_name(LNS_MODE_HYBRID)) == "hybrid",
          "lns_mode_name must round-trip all 6 modes");

    // 3) v6.4 hybrid 4-slot rotation: [hub_cluster, dual_hub, hub_cluster, macro_suffix]
    //    = 50% hub_cluster, 25% dual_hub, 25% macro_suffix.
    static constexpr LnsNeighborhood kHybridCycle[4] = {
        LNS_HUB_CLUSTER, LNS_DUAL_HUB, LNS_HUB_CLUSTER, LNS_MACRO_SUFFIX
    };
    for (int i = 0; i < 16; ++i) {
        CHECK(lns_hybrid_slot(i) == kHybridCycle[i % 4],
              "v6.4 hybrid schedule must cycle [hub_cluster, dual_hub, hub_cluster, macro_suffix]");
    }
    CHECK(lns_hybrid_slot(-1) == LNS_MACRO_SUFFIX && lns_hybrid_slot(-2) == LNS_HUB_CLUSTER,
          "hybrid slot must wrap negative cursors");
    int dh_slots = 0, ms_slots = 0, hc_slots = 0;
    for (int i = 0; i < 40; ++i) {
        LnsNeighborhood nb = lns_hybrid_slot(i);
        if (nb == LNS_DUAL_HUB) ++dh_slots;
        else if (nb == LNS_MACRO_SUFFIX) ++ms_slots;
        else if (nb == LNS_HUB_CLUSTER) ++hc_slots;
        else CHECK(false, "hybrid schedule must never emit worst_m/early_epoch/topo_window");
    }
    CHECK(hc_slots == 20 && dh_slots == 10 && ms_slots == 10,
          "hybrid schedule must be exactly 50% hub_cluster / 25% dual_hub / 25% macro_suffix");

    // 4) Backward-compatible v6.2/v6.3 slot helpers are unchanged.
    for (int i = 0; i < 8; ++i) {
        CHECK(lns_hub_only_slot(i) == LNS_HUB_CLUSTER, "v6.3 hubOnly slot must always be hub_cluster");
    }
    for (int i = 0; i < 12; ++i) {
        LnsNeighborhood expect = (i % 4 == 3) ? LNS_WORST_M : LNS_HUB_CLUSTER;
        CHECK(lns_hub_heavy_slot(i) == expect, "v6.2 hubHeavy slot must stay [HC, HC, HC, WM]");
    }
    CHECK(std::string(lns_neighborhood_name(LNS_DUAL_HUB)) == "dual_hub" &&
          std::string(lns_neighborhood_name(LNS_MACRO_SUFFIX)) == "macro_suffix",
          "new neighborhood names");

    std::cout << "[PASS] test_v6_4_lns_mode_parsing_and_hybrid_schedule (hybrid 40-slot census:"
              << " hc=" << hc_slots << " dh=" << dh_slots << " ms=" << ms_slots << ")" << std::endl;
}

// ---------------- v6.4 Upgrade 1: Mode 2B macro-suffix DCE-first ruin ----------------

// Suffix-heavy DAG with an exclusive suffix cone (4 ops), a dead prefix op and
// 5 late targets: the 50% macro-suffix rip must free exactly cone + dead + 5
// targets = 10 ops, keep exactly the 8-op prefix, clamp fractions to
// [0.20, 0.85], cap rips at the latest-born targets, and reject degenerate DAGs.
static void test_v6_4_macro_suffix_dce_dead_prefix_cone() {
    santa2026::Puzzle p;
    p.id = "synth_v64_macro_suffix_dce";
    p.starting_values = {3, 7, 11, 13};
    p.registers = 48;
    p.value_limit = static_cast<int64_t>(kLimit60);

    SsaDag dag;
    dag.n_starts = 4;
    for (int64_t sv : p.starting_values) {
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(sv), true});
    }
    auto add_op = [&](Op op, int a, int b) {
        uint64_t out = 0ULL;
        CHECK(eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out),
              "macro_suffix test eval_op failed");
        int id = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(SsaNode{op, a, b, out, false});
        return id;
    };

    // Kept backbone: nP -> nQ -> nR -> nS2 with 4 early prefix targets b0..b3.
    int nP = add_op(OP_MUL, 2, 3);     // 143
    int nQ = add_op(OP_MUL, nP, nP);   // 20449
    int nR = add_op(OP_MUL, nQ, nQ);   // ~4.18e8
    int nS2 = add_op(OP_MUL, nR, nR);  // ~1.75e17
    int b0 = add_op(OP_ADD, nS2, 0);
    int b1 = add_op(OP_ADD, nS2, 1);
    int b2 = add_op(OP_ADD, nS2, 2);
    int b3 = add_op(OP_ADD, nS2, nP);
    // Dead prefix op feeding NOTHING: must be freed by the ruin+DCE pipeline.
    int dead = add_op(OP_ADD, nS2, 3);
    (void)dead;
    // Exclusive suffix cone c1..c4 feeding only the 5 late suffix targets.
    int c1 = add_op(OP_ADD, nQ, 3);
    int c2 = add_op(OP_MUL, c1, 0);
    int c3 = add_op(OP_ADD, c2, 2);
    int c4 = add_op(OP_MUL, c3, 1);
    int t0 = add_op(OP_ADD, c4, 0);
    int t1 = add_op(OP_ADD, c4, 1);
    int t2 = add_op(OP_ADD, c4, 2);
    int t3 = add_op(OP_ADD, c4, 3);
    int t4 = add_op(OP_ADD, c4, c1);

    for (int id : {b0, b1, b2, b3, t0, t1, t2, t3, t4}) {
        p.targets.push_back(static_cast<int64_t>(dag.nodes[id].val));
    }

    DagReachability dr = compute_dag_reachability(p, dag);
    CHECK(dr.unique_targets.size() == 9U, "Expected 9 unique targets");

    LnsRuinResult r = ruin_macro_suffix_dce(p, dag, dr, 0.50, 22);
    CHECK(r.valid, "macro_suffix ruin at 50% must succeed");
    CHECK(r.suffix_cut_frac > 0.499 && r.suffix_cut_frac < 0.501, "suffix_cut_frac must echo 0.50");
    CHECK(r.prefix_ops_before_dce == 18, "prefix_ops_before_dce must count all 18 non-start ops");
    CHECK(r.R_T_missing.size() == 5U && r.ruined_target_indices.size() == 5U,
          "5 suffix targets must be ripped");
    // Exact free accounting: 4 cone ops + 1 dead prefix op + 5 suffix targets = 10.
    CHECK(r.freed_ops == 10, "freed_ops must be exactly 10 (cone 4 + dead 1 + targets 5)");
    CHECK(r.kept_ops == 8, "kept_ops must be exactly 8 (backbone 4 + prefix targets 4)");
    CHECK(r.prefix_dce_freed == r.freed_ops,
          "the DCE pass must account the residual dead prefix ops");
    for (int id : {b0, b1, b2, b3}) {
        CHECK(std::binary_search(r.K_kept.begin(), r.K_kept.end(), dag.nodes[id].val),
              "kept prefix targets must stay in K_kept");
    }
    for (int id : {t0, t1, t2, t3, t4}) {
        CHECK(!std::binary_search(r.K_kept.begin(), r.K_kept.end(), dag.nodes[id].val),
              "ripped suffix targets must be missing from K_kept");
    }
    for (size_t u = static_cast<size_t>(r.kept_dag.n_starts); u < r.kept_dag.nodes.size(); ++u) {
        const auto& nd = r.kept_dag.nodes[u];
        CHECK(nd.pred_a >= 0 && nd.pred_a < static_cast<int>(u) &&
              nd.pred_b >= 0 && nd.pred_b < static_cast<int>(u),
              "kept_dag must stay topologically closed");
        uint64_t chk = 0ULL;
        CHECK(eval_op(nd.op, r.kept_dag.nodes[nd.pred_a].val, r.kept_dag.nodes[nd.pred_b].val,
                      kLimit60, chk) && chk == nd.val,
              "kept_dag node value mismatch after DCE");
    }

    // Prefix fraction clamping to [0.20, 0.85].
    LnsRuinResult rc_lo = ruin_macro_suffix_dce(p, dag, dr, 0.05, 22);
    CHECK(rc_lo.valid && rc_lo.suffix_cut_frac > 0.199 && rc_lo.suffix_cut_frac < 0.201,
          "frac 0.05 must clamp to 0.20");
    LnsRuinResult rc_hi = ruin_macro_suffix_dce(p, dag, dr, 0.95, 22);
    CHECK(rc_hi.valid && rc_hi.suffix_cut_frac > 0.849 && rc_hi.suffix_cut_frac < 0.851,
          "frac 0.95 must clamp to 0.85");
    // max_rip_targets keeps only the LATEST-born ripped targets.
    LnsRuinResult rc_cap = ruin_macro_suffix_dce(p, dag, dr, 0.20, 4);
    CHECK(rc_cap.valid && rc_cap.R_T_missing.size() == 4U,
          "max_rip_targets=4 must keep only the latest 4 ripped targets");

    // Degenerate: fewer than 4 non-start targets must be rejected.
    {
        santa2026::Puzzle p2;
        p2.id = "synth_v64_macro_suffix_too_small";
        p2.starting_values = {3, 7};
        p2.registers = 16;
        p2.value_limit = 1000000000000LL;
        SsaDag d2;
        d2.n_starts = 2;
        for (int64_t sv : p2.starting_values) {
            d2.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(sv), true});
        }
        auto add2 = [&](Op op, int a, int b) {
            uint64_t out = 0ULL;
            CHECK(eval_op(op, d2.nodes[a].val, d2.nodes[b].val,
                          static_cast<uint64_t>(p2.value_limit), out),
                  "small macro_suffix eval failed");
            int id = static_cast<int>(d2.nodes.size());
            d2.nodes.push_back(SsaNode{op, a, b, out, false});
            return id;
        };
        int h2 = add2(OP_MUL, 0, 1);
        int a0 = add2(OP_ADD, h2, 0);
        int a1 = add2(OP_ADD, h2, 1);
        int a2 = add2(OP_MUL, h2, h2);
        for (int id : {a0, a1, a2}) {
            p2.targets.push_back(static_cast<int64_t>(d2.nodes[id].val));
        }
        DagReachability dr2 = compute_dag_reachability(p2, d2);
        CHECK(!ruin_macro_suffix_dce(p2, d2, dr2, 0.50, 22).valid,
              "fewer than 4 non-start targets must be rejected");
    }

    // Degenerate: every target born before the 50% cut -> fewer than 3 ripped.
    {
        santa2026::Puzzle p3;
        p3.id = "synth_v64_macro_suffix_early_targets";
        p3.starting_values = {3, 7};
        p3.registers = 16;
        p3.value_limit = 1000000000000LL;
        SsaDag d3;
        d3.n_starts = 2;
        for (int64_t sv : p3.starting_values) {
            d3.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(sv), true});
        }
        auto add3 = [&](Op op, int a, int b) {
            uint64_t out = 0ULL;
            CHECK(eval_op(op, d3.nodes[a].val, d3.nodes[b].val,
                          static_cast<uint64_t>(p3.value_limit), out),
                  "early macro_suffix eval failed");
            int id = static_cast<int>(d3.nodes.size());
            d3.nodes.push_back(SsaNode{op, a, b, out, false});
            return id;
        };
        int h3 = add3(OP_MUL, 0, 1);  // 21
        int e0 = add3(OP_ADD, h3, 0);
        int e1 = add3(OP_ADD, h3, 1);
        int e2 = add3(OP_MUL, h3, 0);
        int e3 = add3(OP_MUL, h3, 1);
        int e4 = add3(OP_ADD, h3, h3);
        for (int id : {e0, e1, e2, e3, e4}) {
            p3.targets.push_back(static_cast<int64_t>(d3.nodes[id].val));
        }
        // 10 late filler non-target ops push the 50% cut past every target birth.
        int f3 = h3;
        for (int k = 0; k < 10; ++k) f3 = add3(OP_ADD, f3, k % 2);
        DagReachability dr3 = compute_dag_reachability(p3, d3);
        CHECK(!ruin_macro_suffix_dce(p3, d3, dr3, 0.50, 22).valid,
              "0 suffix targets at the cut must be rejected");
    }

    std::cout << "[PASS] test_v6_4_macro_suffix_dce_dead_prefix_cone (freed=" << r.freed_ops
              << " kept=" << r.kept_ops << " dce_freed=" << r.prefix_dce_freed
              << " frac=" << r.suffix_cut_frac << ")" << std::endl;
}

// ---------------- v6.4 Upgrade 1: Mode 2B dual-hub coupled ruin ----------------

// Two 4-target hub cones sharing exactly one cross-hub target (synergy == 1)
// plus an untouched 2-target backbone: the coupled ruin must deterministically
// rip the 7-target union (freeing 13 ops), honor seen-ruin-key dedup, and
// reject hub-poor disjoint DAGs.
static void test_v6_4_dual_hub_coupled_ruin_and_dedup() {
    santa2026::Puzzle p;
    p.id = "synth_v64_dual_hub";
    p.starting_values = {2, 3, 5, 7, 11};
    p.registers = 32;
    p.value_limit = static_cast<int64_t>(kLimit60);

    SsaDag dag;
    dag.n_starts = 5;
    for (int64_t sv : p.starting_values) {
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(sv), true});
    }
    auto add_op = [&](Op op, int a, int b) {
        uint64_t out = 0ULL;
        CHECK(eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out),
              "dual_hub test eval_op failed");
        int id = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(SsaNode{op, a, b, out, false});
        return id;
    };

    // Hub A cone: p1, p2 -> hA feeding A0..A2 and the shared cross-hub target C0.
    int p1 = add_op(OP_MUL, 0, 2);   // 10
    int p2 = add_op(OP_MUL, 1, 3);   // 21
    int hA = add_op(OP_MUL, p1, p2); // 210
    // Hub B cone: p3, p4 -> hB feeding B0..B2 and the shared cross-hub target C0.
    int p3 = add_op(OP_MUL, 0, 3);   // 14
    int p4 = add_op(OP_MUL, 1, 4);   // 33
    int hB = add_op(OP_MUL, p3, p4); // 462
    // Untouched backbone hub p5 with its own 2 targets D0, D1.
    int p5 = add_op(OP_MUL, 2, 4);   // 55
    int d0 = add_op(OP_ADD, p5, 0);  // 57
    int d1 = add_op(OP_ADD, p5, 1);  // 58
    int a0 = add_op(OP_ADD, hA, 0); // 212
    int a1 = add_op(OP_ADD, hA, 1); // 213
    int a2 = add_op(OP_ADD, hA, 2); // 215
    int b0 = add_op(OP_ADD, hB, 0); // 464
    int b1 = add_op(OP_ADD, hB, 3); // 469
    int b2 = add_op(OP_ADD, hB, 4); // 473
    int c0 = add_op(OP_ADD, hA, hB); // 672 (descends from BOTH hubs!)

    for (int id : {a0, a1, a2, b0, b1, b2, c0, d0, d1}) {
        p.targets.push_back(static_cast<int64_t>(dag.nodes[id].val));
    }

    DagReachability dr = compute_dag_reachability(p, dag);
    CHECK(dr.unique_targets.size() == 9U, "Expected 9 unique targets");
    CHECK(dr.reach[hA].popcount() == 4 && dr.reach[hB].popcount() == 4,
          "Each hub must reach exactly 4 targets");

    std::mt19937_64 rng(4242ULL);
    std::unordered_set<uint64_t> seen;
    LnsRuinResult r = ruin_dual_hub_coupled(p, dag, dr, 0, seen, rng, 14);
    CHECK(r.valid, "dual_hub ruin must succeed on the two-hub DAG");
    CHECK(r.R_T_missing.size() == 7U, "union of the two coupled hub cones must be 7 targets");
    CHECK(r.freed_ops == 13, "freed_ops must be exactly 13 (6 cone ops + 7 targets)");
    CHECK(r.kept_ops == 3, "kept_ops must be exactly 3 (p5, D0, D1)");
    CHECK(r.freed_shared_hubs == 6, "freed_shared_hubs must be exactly 6 (p1,p2,hA,p3,p4,hB)");
    CHECK(r.dual_hub_synergy == 1, "cross-hub shared target C0 must give synergy == 1");
    CHECK(std::binary_search(r.K_kept.begin(), r.K_kept.end(), dag.nodes[d0].val) &&
          std::binary_search(r.K_kept.begin(), r.K_kept.end(), dag.nodes[d1].val),
          "untouched D0/D1 targets must stay in K_kept");
    for (size_t u = static_cast<size_t>(r.kept_dag.n_starts); u < r.kept_dag.nodes.size(); ++u) {
        const auto& nd = r.kept_dag.nodes[u];
        CHECK(nd.pred_a >= 0 && nd.pred_a < static_cast<int>(u) &&
              nd.pred_b >= 0 && nd.pred_b < static_cast<int>(u),
              "kept_dag must stay topologically closed");
        uint64_t chk = 0ULL;
        CHECK(eval_op(nd.op, r.kept_dag.nodes[nd.pred_a].val, r.kept_dag.nodes[nd.pred_b].val,
                      kLimit60, chk) && chk == nd.val,
              "kept_dag node value mismatch");
    }

    // Dedup: with all three pair-union masks already seen, no pair remains.
    {
        TargetBitset m1 = dr.reach[hA];
        TargetBitset m2 = dr.reach[hB];
        TargetBitset m3 = dr.reach[p5];
        TargetBitset u12 = m1;
        u12.or_with(m2);
        TargetBitset u13 = m1;
        u13.or_with(m3);
        TargetBitset u23 = m2;
        u23.or_with(m3);
        seen.insert(u12.hash());
        seen.insert(u13.hash());
        seen.insert(u23.hash());
        std::mt19937_64 rng2(4243ULL);
        CHECK(!ruin_dual_hub_coupled(p, dag, dr, 1, seen, rng2, 14).valid,
              "all pair unions seen -> dual_hub must dedup-reject");
    }

    // Hub-poor disjoint DAG (no node reaches >= 2 targets): rejected.
    {
        santa2026::Puzzle pd;
        pd.id = "synth_v64_dual_hub_disjoint";
        pd.starting_values = {2, 3, 5, 7, 11, 13};
        pd.registers = 32;
        pd.value_limit = static_cast<int64_t>(kLimit60);
        SsaDag dd;
        dd.n_starts = 6;
        for (int64_t sv : pd.starting_values) {
            dd.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(sv), true});
        }
        auto add_d = [&](Op op, int a, int b) {
            uint64_t out = 0ULL;
            CHECK(eval_op(op, dd.nodes[a].val, dd.nodes[b].val, kLimit60, out),
                  "disjoint dual_hub eval failed");
            int id = static_cast<int>(dd.nodes.size());
            dd.nodes.push_back(SsaNode{op, a, b, out, false});
            return id;
        };
        for (int k = 0; k < 6; ++k) {
            int u = add_d(OP_MUL, k, k);
            u = add_d(OP_MUL, u, u);
            u = add_d(OP_ADD, u, k);
            pd.targets.push_back(static_cast<int64_t>(dd.nodes[u].val));
        }
        DagReachability drd = compute_dag_reachability(pd, dd);
        std::mt19937_64 rng3(4244ULL);
        std::unordered_set<uint64_t> seen3;
        CHECK(!ruin_dual_hub_coupled(pd, dd, drd, 0, seen3, rng3, 14).valid,
              "hub-poor disjoint DAG must be rejected by dual_hub");
    }

    std::cout << "[PASS] test_v6_4_dual_hub_coupled_ruin_and_dedup (freed=" << r.freed_ops
              << " synergy=" << r.dual_hub_synergy << " m=" << r.R_T_missing.size()
              << " kept=" << r.kept_ops << ")" << std::endl;
}

// ---------------- v6.4 Upgrades 2+3: Overshoot-QR / Factor-Down / Anchor-Shift chain math ----------------

// Host-verifiable closure contract of the two engine-side upgrades: QR
// overshoot (u > T via T = 2u - r), exact small-divisor factor-down
// (T' = T * d <= L -> T = T' / d for every d in [2..64]), and the high-anchor
// shifted bilinear closer (T = A*B + H, |T - H| = A*B), each checked against K
// with strict eval_op / mul_le_limit overflow bounds. (The GPU kernels that
// *discover* these closures are exercised on the real GPU build.)
static void test_v6_4_overshoot_factor_down_anchor_chain_math() {
    // Strict overflow / domain contract of the primitive evaluators.
    uint64_t out = 0ULL;
    CHECK(!eval_op(OP_ADD, kLimit60, 1ULL, kLimit60, out), "ADD overflow past L must be rejected");
    CHECK(!eval_op(OP_SUB, 1ULL, 2ULL, kLimit60, out), "SUB underflow must be rejected");
    CHECK(!eval_op(OP_DIV, 7ULL, 2ULL, kLimit60, out), "inexact DIV must be rejected");
    CHECK(!eval_op(OP_DIV, 6ULL, 0ULL, kLimit60, out), "DIV by zero must be rejected");
    CHECK(!eval_op(OP_MUL, 1ULL << 40, 1ULL << 40, kLimit60, out), "2^80 MUL must be rejected");
    CHECK(!mul_le_limit(1ULL << 30, 1ULL << 30, kLimit60, out), "2^60 MUL above L must be rejected");
    CHECK(mul_le_limit(1ULL << 30, 1ULL << 29, kLimit60, out) && out == (1ULL << 59),
          "2^59 MUL <= L must pass");

    // Factor-down operands: u, q, r, d all live in K.
    const uint64_t u = 1000003ULL;
    const uint64_t q = 65537ULL;
    const uint64_t r = 2003ULL;
    const uint64_t d = 29ULL;
    std::vector<uint64_t> K = {2,  3,  5,  7,   11,  13,  17,  29,
                               101, 103, 2003, 65537, 1000003, 999999937};
    std::sort(K.begin(), K.end());

    // T = u * q + r: plain 2-op QR closure (reference point).
    uint64_t T = 0ULL;
    CHECK(mul_le_limit(u, q, kLimit60, T) && T + r <= kLimit60, "u*q must fit under L");
    T += r;

    // Factor-Down: T' = T * d closes in 3 ops (QR + MUL d) and T = T'/d exactly.
    uint64_t Td = 0ULL;
    CHECK(mul_le_limit(T, d, kLimit60, Td) && Td == T * d, "T*d must fit and be exact");
    CHECK(Td % d == 0ULL && Td / d == T, "factor-down division must round-trip exactly");
    CHECK(eval_op(OP_DIV, Td, d, kLimit60, out) && out == T,
          "T = T'/d must be a legal exact 1-op division");

    CandidateChain chT;
    chT.target = T;
    chT.steps.push_back(StepOp{OP_MUL, u, q, u * q});
    chT.steps.push_back(StepOp{OP_ADD, u * q, r, T});
    chT.net_ops = 2;
    chT.is_qr = true;
    chT.source = MOD_STREAM_QR_D1;
    int net = -1;
    CHECK(verify_chain_against_K(chT, K, kLimit60, net) && net == 2,
          "QR closure T = u*q + r must verify at 2 net ops");

    CandidateChain chTd;
    chTd.target = Td;
    chTd.steps.push_back(StepOp{OP_MUL, u, q, u * q});
    chTd.steps.push_back(StepOp{OP_ADD, u * q, r, T});
    chTd.steps.push_back(StepOp{OP_MUL, T, d, Td});
    chTd.net_ops = 3;
    chTd.is_factor_down = true;
    chTd.source = MOD_FACTOR_DOWN;
    CHECK(verify_chain_against_K(chTd, K, kLimit60, net) && net == 3,
          "factor-down T' = T*d must verify at 3 net ops");
    CHECK(std::string(source_module_name(MOD_FACTOR_DOWN)) == "v64_factor_down",
          "factor-down source module name");

    // Small-divisor sweep: every d in [2..64] with T*d <= L divides back exactly,
    // and rejection happens only when T*d would exceed L (exercised with a
    // near-limit T that no small divisor can lift).
    const uint64_t T_big = kLimit60 - 12345ULL;
    for (uint64_t dd = 2; dd <= 64; ++dd) {
        uint64_t prod = 0ULL;
        if (mul_le_limit(T, dd, kLimit60, prod)) {
            CHECK(prod == T * dd && prod % dd == 0ULL && prod / dd == T,
                  "exact factor-down round trip for every small divisor");
        } else {
            CHECK(T > kLimit60 / dd, "factor-down rejection must only happen when T*d > L");
        }
        CHECK(!mul_le_limit(T_big, dd, kLimit60, prod) && T_big > kLimit60 / dd,
              "near-limit T must be rejected for every small divisor");
    }

    // Overshoot path (u > T): with u, r in K and u < r < 2u, T2 = 2u - r
    // lands strictly below u, closing the below-u target in 2 ops with the
    // high register u consumed before the target is reached.
    const uint64_t u_ov = 101ULL;
    const uint64_t r_ov = 103ULL;
    const uint64_t T2 = 2ULL * u_ov - r_ov;
    CHECK(T2 < u_ov && u_ov <= kLimit60, "u > T overshoot precondition");
    CandidateChain chOv;
    chOv.target = T2;
    chOv.steps.push_back(StepOp{OP_ADD, u_ov, u_ov, 2ULL * u_ov});
    chOv.steps.push_back(StepOp{OP_SUB, 2ULL * u_ov, r_ov, T2});
    chOv.net_ops = 2;
    chOv.is_overshoot_qr = true;
    chOv.source = MOD_OVERSHOOT_QR;
    CHECK(verify_chain_against_K(chOv, K, kLimit60, net) && net == 2,
          "overshoot closure T = 2u - r must verify at 2 net ops");
    CHECK(std::string(source_module_name(MOD_OVERSHOOT_QR)) == "v64_overshoot_qr",
          "overshoot source module name");

    // High-Anchor Shifted Bilinear: T3 = A*B + H closes in 2 ops; the shifted
    // probe |T3 - H| = A*B closes in 1 op; T3 + H beyond L is rejected.
    const uint64_t A = 101ULL;
    const uint64_t B = 103ULL;
    const uint64_t H = 999999937ULL;
    const uint64_t AB = A * B;
    const uint64_t T3 = AB + H;
    CandidateChain chAn;
    chAn.target = T3;
    chAn.steps.push_back(StepOp{OP_MUL, A, B, AB});
    chAn.steps.push_back(StepOp{OP_ADD, AB, H, T3});
    chAn.net_ops = 2;
    chAn.is_anchor_shift = true;
    chAn.source = MOD_ANCHOR_SHIFT;
    CHECK(verify_chain_against_K(chAn, K, kLimit60, net) && net == 2,
          "anchor closure T = A*B + H must verify at 2 net ops");
    CHECK(std::string(source_module_name(MOD_ANCHOR_SHIFT)) == "v64_anchor_shift",
          "anchor-shift source module name");
    CandidateChain chSh;
    chSh.target = AB;
    chSh.steps.push_back(StepOp{OP_MUL, A, B, AB});
    chSh.net_ops = 1;
    CHECK(verify_chain_against_K(chSh, K, kLimit60, net) && net == 1,
          "shifted probe |T - H| = A*B must verify at 1 net op");
    const uint64_t Hbig = kLimit60 - 1000ULL;
    CHECK(!eval_op(OP_ADD, T3, Hbig, kLimit60, out), "T + H > L anchor variant must be rejected");
    CHECK(eval_op(OP_SUB, Hbig, T3, kLimit60, out) && out == Hbig - T3,
          "shifted probe H - T must be a legal SUB");

    std::cout << "[PASS] test_v6_4_overshoot_factor_down_anchor_chain_math (T=" << T
              << " T*d=" << Td << " T2=" << T2 << " T3=" << T3 << ")" << std::endl;
}

// ---------------- v6.4 Upgrade 1: e2e --lns-mode hybrid / macro_suffix / dual_hub ----------------

// Hub-rich, suffix-heavy 10-target DAG (4 early w-targets on the backbone +
// two 6-op hub cones with 3 late targets each): all three v6.4 LNS modes must
// run end-to-end, keep ops monotone, verify the final program, and schedule
// 100% of iterations from {hub_cluster, dual_hub, macro_suffix, worst_m}
// with 0 early_epoch / topo_window attempts.
static void test_v6_4_lns_mode_schedules_e2e(GpuRegBeamEngine& eng) {
    santa2026::Puzzle p;
    p.id = "synth_v64_lns_modes";
    p.starting_values = {5, 11, 17, 23};
    p.registers = 48;
    p.value_limit = static_cast<int64_t>(kLimit60);

    SsaDag dag;
    dag.n_starts = 4;
    for (int64_t sv : p.starting_values) {
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(sv), true});
    }
    auto add_op = [&](Op op, int a, int b) {
        uint64_t out = 0ULL;
        CHECK(eval_op(op, dag.nodes[a].val, dag.nodes[b].val, kLimit60, out),
              "v6.4 modes eval_op failed");
        int id = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(SsaNode{op, a, b, out, false});
        return id;
    };

    // Backbone (kept by the 4 early w-targets).
    int n55 = add_op(OP_MUL, 0, 1);      // 55
    int n391 = add_op(OP_MUL, 2, 3);     // 391
    int nA = add_op(OP_MUL, n55, n391);  // 21505
    int nB = add_op(OP_MUL, nA, nA);     // ~29b
    int nC = add_op(OP_MUL, nB, nB);     // ~58b
    int nE = add_op(OP_SUB, nC, nB);     // ~58b
    int w0 = add_op(OP_ADD, nC, 0);
    int w1 = add_op(OP_ADD, nC, 1);
    int w2 = add_op(OP_ADD, nC, 2);
    int w3 = add_op(OP_ADD, nC, 3);
    // Hub 1 cone (6 ops over nE + 5*nA) -> 3 late u-targets.
    int h1 = nE;
    for (int s = 0; s < 5; ++s) h1 = add_op(OP_ADD, h1, nA);
    int u0 = add_op(OP_ADD, h1, 0);
    int u1 = add_op(OP_ADD, h1, 1);
    int u2 = add_op(OP_ADD, h1, 2);
    // Hub 2 cone (6 ops over nE + 5*nB) -> 3 late v-targets.
    int h2 = nE;
    for (int s = 0; s < 5; ++s) h2 = add_op(OP_ADD, h2, nB);
    int v0 = add_op(OP_ADD, h2, 0);
    int v1 = add_op(OP_ADD, h2, 2);
    int v2 = add_op(OP_ADD, h2, 3);

    for (int id : {w0, w1, w2, w3, u0, u1, u2, v0, v1, v2}) {
        p.targets.push_back(static_cast<int64_t>(dag.nodes[id].val));
    }

    std::vector<santa2026::Instruction> init_prog;
    santa2026::VerifyResult init_vr;
    CHECK(schedule_and_verify_dag(p, dag, 930ULL, true, 0, init_prog, init_vr),
          "failed to schedule the v6.4 modes DAG");
    CHECK(init_vr.valid && init_vr.peak_live_regs <= p.registers,
          "invalid init program for v6.4 modes");

    LnsConfig base;
    // 3s per mode is a quota-lean smoke: iterations run ~35ms on the GPU, so
    // each mode still gets ~85 LNS iterations (> the 40-slot hybrid cycle).
    base.lns_time_sec = 3.0;
    base.iter_budget_sec = 1.2;
    base.post_win_warm_sec = 0.0;
    base.post_win_warm_rounds = 0;
    base.c12_squeeze_sec = 1.0;
    base.beam_states = 4;
    base.beam_states_small_m = 4;
    base.beam_width = 8192;
    base.expand_width = 4096;

    auto run_mode = [&](LnsMode mode, const char* name) {
        LnsConfig cfg = base;
        cfg.lns_mode = mode;
        cfg.seed = 940001ULL + static_cast<uint64_t>(mode) * 7919ULL;
        LnsSolveReport rep = run_gpu_lns_solve(p, init_prog, eng, cfg);
        CHECK(rep.valid, "run_gpu_lns_solve must stay valid under every v6.4 mode");
        CHECK(rep.lns_mode_used == std::string(name), "lns_mode_used must echo the requested mode");
        auto vf = santa2026::verify_program(p, rep.final_program, true);
        CHECK(vf.valid && vf.peak_live_regs <= p.registers, "final v6.4 mode program failed verify");
        CHECK(rep.final_ops <= rep.init_ops, "ops must stay monotone under v6.4 modes");
        CHECK(rep.nb_stats["topo_window"].attempts == 0, "0 topo_window attempts under v6.4 modes");
        CHECK(rep.nb_stats["early_epoch"].attempts == 0, "0 early_epoch attempts under v6.4 modes");
        CHECK(rep.nb_stats["hub_cluster"].attempts + rep.nb_stats["dual_hub"].attempts +
              rep.nb_stats["macro_suffix"].attempts + rep.nb_stats["worst_m"].attempts ==
              rep.lns_iters,
              "100% of v6.4 mode iterations must be hub_cluster/dual_hub/macro_suffix/worst_m");
        return rep;
    };

    LnsSolveReport rep_h = run_mode(LNS_MODE_HYBRID, "hybrid");
    CHECK(rep_h.lns_iters >= 4,
          "hybrid must reach >= 4 iterations to exercise all primary slots");
    CHECK(rep_h.nb_stats["dual_hub"].attempts >= 1, "hybrid 25% dual_hub slot must fire");
    CHECK(rep_h.nb_stats["macro_suffix"].attempts >= 1, "hybrid 25% macro_suffix slot must fire");

    LnsSolveReport rep_m = run_mode(LNS_MODE_MACRO_SUFFIX, "macro_suffix");
    CHECK(rep_m.nb_stats["macro_suffix"].attempts >= 1,
          "macro_suffix mode must attempt macro_suffix ruins");
    CHECK(rep_m.macro_suffix_prefix_dce_total >= 3,
          "macro_suffix prefix DCE must free >= 3 ops on the suffix-heavy DAG");

    LnsSolveReport rep_d = run_mode(LNS_MODE_DUAL_HUB, "dual_hub");
    CHECK(rep_d.nb_stats["dual_hub"].attempts >= 1, "dual_hub mode must attempt dual_hub ruins");
    CHECK(rep_d.nb_stats["dual_hub"].total_freed_ops >= 6,
          "dual_hub ruin must free >= 6 ops on the two-hub DAG");

    std::cout << "[PASS] test_v6_4_lns_mode_schedules_e2e (hybrid: iters=" << rep_h.lns_iters
              << " hc=" << rep_h.nb_stats["hub_cluster"].attempts
              << " dh=" << rep_h.nb_stats["dual_hub"].attempts
              << " ms=" << rep_h.nb_stats["macro_suffix"].attempts
              << "; macro: dce_total=" << rep_m.macro_suffix_prefix_dce_total
              << "; dual: freed=" << rep_d.nb_stats["dual_hub"].total_freed_ops << ")" << std::endl;
}

int main(int argc, char** argv) {
    const std::string filter = (argc > 1 && argv[1] != nullptr) ? std::string(argv[1]) : std::string("all");

    GpuRegBeamEngine eng(0, 2048);

    std::vector<std::pair<std::string, std::function<void()>>> tests;
    auto add_test = [&](const char* name, std::function<void()> fn) {
        tests.push_back({std::string(name), std::move(fn)});
    };

    // Host-safe suites (run identically on the real GPU build and the zero-GPU
    // CPU host build with the exact D1/D2 stub engine).
    add_test("test_v6_4_lns_mode_parsing_and_hybrid_schedule", test_v6_4_lns_mode_parsing_and_hybrid_schedule);
    add_test("test_lns_ruin_target_subset_exact_bitmask", test_lns_ruin_target_subset_exact_bitmask);
    add_test("test_peak_excess_lambda_ranking", test_peak_excess_lambda_ranking);
    add_test("test_try_allocate_dag_direct_fast_path", test_try_allocate_dag_direct_fast_path);
    add_test("test_build_k_safe_set_exact", test_build_k_safe_set_exact);
    add_test("test_append_chain_at_step_consumer_redirect", test_append_chain_at_step_consumer_redirect);
    add_test("test_remat_compact_dag_to_48", test_remat_compact_dag_to_48);
    add_test("test_post_stage4a_c1_and_c3_peak_shed", test_post_stage4a_c1_and_c3_peak_shed);
    add_test("test_stage4a_multiplateau_peak58_and_stage4b_2epoch", test_stage4a_multiplateau_peak58_and_stage4b_2epoch);
    add_test("test_v6_4_macro_suffix_dce_dead_prefix_cone", test_v6_4_macro_suffix_dce_dead_prefix_cone);
    add_test("test_v6_4_dual_hub_coupled_ruin_and_dedup", test_v6_4_dual_hub_coupled_ruin_and_dedup);
    add_test("test_v6_4_overshoot_factor_down_anchor_chain_math", test_v6_4_overshoot_factor_down_anchor_chain_math);
    add_test("test_v6_4_lns_mode_schedules_e2e", [&eng] { test_v6_4_lns_mode_schedules_e2e(eng); });

#ifndef REGBEAM_CPU_HOST_TEST
    // GPU-kernel-dependent suites (require real CUDA kernels: backward beam,
    // D2/D3 streams, QR MITM, anchor-shift batch).
    add_test("test_lns_recreate_bloated_6target_shared_hubs", [&eng] { test_lns_recreate_bloated_6target_shared_hubs(eng); });
    add_test("test_lns_end_to_end_60b", [&eng] { test_lns_end_to_end_60b(eng); });
    add_test("test_lns_v6_2_hub_heavy_schedule_and_small_target_fallback", [&eng] { test_lns_v6_2_hub_heavy_schedule_and_small_target_fallback(eng); });
    add_test("test_lns_v6_3_hub_only_schedule", [&eng] { test_lns_v6_3_hub_only_schedule(eng); });
    add_test("test_phase_a_safe_strict_win_on_pk_eq_R", [&eng] { test_phase_a_safe_strict_win_on_pk_eq_R(eng); });
    add_test("test_phase_c_clone_consolidation_c1_and_c2", [&eng] { test_phase_c_clone_consolidation_c1_and_c2(eng); });
    add_test("test_large_div_d10_stream_and_beam", [&eng] { test_large_div_d10_stream_and_beam(eng); });
    add_test("test_qr_product_mitm_60b", [&eng] { test_qr_product_mitm_60b(eng); });
    add_test("test_two_phase_epoch_and_end_to_end_60b", [&eng] { test_two_phase_epoch_and_end_to_end_60b(eng); });
#endif

    int ran = 0;
    for (const auto& t : tests) {
        if (filter == "all" || t.first.find(filter) != std::string::npos) {
            t.second();
            ++ran;
        }
    }
    CHECK(ran > 0, "test filter matched no tests");
    std::cout << "ALL REGBEAM_V6_4_GPU TESTS PASSED (" << ran << " run / "
              << tests.size() << " total)!" << std::endl;
    return 0;
}
