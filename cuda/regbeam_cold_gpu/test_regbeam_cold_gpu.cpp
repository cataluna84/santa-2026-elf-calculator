// Remote Kaggle GPU + CPU Unit Tests for cuda/regbeam_cold_gpu
// Verifies:
//   1. Exact LiveRegMachine invariants (|R| <= R_cap, peak <= 48, smart multi-scale eviction
//      preserves 4-bit bands, dead scratch reclaimed immediately, physical DCE valid & 0 dead ops)
//   2. FlatU64Map + Zero-FN D2/D3 Blocked Bloom + Batched Multi-Target D2+-D3, D2*K+-D3, (D2+-D3)/K
//   3. End-to-End Multi-Target GPU Cold Beam on synthetic 40b & 60b puzzles (incl. coupled targets
//      & shared anchor products), verifying 0 reg_sched failures, pk <= 48, and exact verify_program!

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

using namespace regbeam_cold;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " " << (msg)     \
                      << std::endl;                                                   \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

static constexpr uint64_t kLimit60 = 1000000000000000000ULL;

static void test_live_reg_machine_invariants() {
    santa2026::Puzzle p;
    p.id = "syn_lrm_60b";
    p.starting_values = {17, 1009};
    p.value_limit = static_cast<int64_t>(kLimit60);
    p.registers = 48;

    // Build a synthetic set of targets across scales including a close 60b pair
    uint64_t base50 = (1ULL << 48) + 1234567ULL;
    p.targets = {
        static_cast<int64_t>(base50),
        static_cast<int64_t>(base50 + 17ULL),
        static_cast<int64_t>(1009ULL * 1009ULL + 17ULL)
    };
    std::unordered_set<uint64_t> all_t;
    for (int64_t t : p.targets) all_t.insert(static_cast<uint64_t>(t));

    LiveRegMachine m;
    m.init(p);
    CHECK(m.live_count() == 2, "Initial live count should equal n_starts");

    // Fill 40+ values spanning multiple 4-bit bands and verify eviction preserves bands & |R| <= 16
    m.emit_seed_op(OP_DIV, 17, 17, false);  // 1
    m.emit_seed_op(OP_ADD, 1, 1, false);    // 2
    m.emit_seed_op(OP_ADD, 2, 1, false);    // 3
    uint64_t cur = 2;
    for (int step = 0; step < 30; ++step) {
        uint64_t nxt = 0;
        if (mul_le_limit(cur, 3, kLimit60, nxt) && !m.has_live_val(nxt)) {
            m.emit_seed_op(OP_MUL, cur, 3, false);
            cur = nxt;
        } else {
            break;
        }
    }
    // Add 15 redundant small values in band 1 (17..255)
    for (uint64_t add = 18; add < 34; ++add) {
        if (m.has_live_val(add - 1) && !m.has_live_val(add)) {
            m.emit_seed_op(OP_ADD, add - 1, 1, false);
        }
    }
    CHECK(m.live_count() > 25, "Need > 25 live regs before eviction test");

    EvictionPolicy pol;
    pol.reg_cap = 20;
    std::vector<uint64_t> T_rem = {base50, base50 + 17ULL, 1009ULL * 1009ULL + 17ULL};
    m.evict_to_cap(pol.reg_cap, 0ULL, T_rem, pol);
    CHECK(m.live_count() <= 20, "Live count must obey hard cap");
    CHECK(m.has_live_val(1ULL), "Unit constant 1 must survive eviction");
    CHECK(m.telemetry.evictions_total >= 5, "Evictions should be counted");

    // Verify multi-scale backbone survived (at least 5 distinct 4-bit bands alive!)
    auto K = m.export_live_K();
    std::unordered_set<int> bands;
    for (uint64_t v : K) bands.insert((bit_len(v) - 1) / 4);
    CHECK(bands.size() >= 6, "Smart multi-scale eviction must preserve >= 6 distinct 4-bit bands");

    // Emit a chain for the 3 targets via emit_chain and verify physical DCE + verifier!
    for (size_t i = 0; i < T_rem.size(); ++i) {
        uint64_t T = T_rem[i];
        auto curK = m.export_live_K();
        // Quick chain via base-K fallback
        CandidateChain ch;
        ch.target = T;
        if (T == 1009ULL * 1009ULL + 17ULL && m.has_live_val(1009ULL) && m.has_live_val(17ULL)) {
            uint64_t sq = 1009ULL * 1009ULL;
            ch.steps.push_back(StepOp{OP_MUL, 1009ULL, 1009ULL, sq});
            ch.steps.push_back(StepOp{OP_ADD, sq, 17ULL, T});
        } else {
            // Simple valid binary chain from 1
            std::vector<uint64_t> bits;
            uint64_t x = T;
            while (x > 1ULL) { bits.push_back(x); x = (x & 1ULL) ? (x - 1ULL) : (x >> 1); }
            std::reverse(bits.begin(), bits.end());
            uint64_t prev = 1ULL;
            for (uint64_t b : bits) {
                if (b == prev + 1ULL) ch.steps.push_back(StepOp{OP_ADD, prev, 1ULL, b});
                else ch.steps.push_back(StepOp{OP_ADD, prev, prev, b});
                prev = b;
            }
        }
        std::vector<uint64_t> rem_after(T_rem.begin() + static_cast<ptrdiff_t>(i + 1), T_rem.end());
        int em = m.emit_chain(ch, rem_after, all_t, pol);
        CHECK(em >= 0, "emit_chain must succeed");
        CHECK(m.live_count() <= pol.reg_cap, "live_count must stay <= reg_cap after emit_chain");
    }

    auto vr_raw = santa2026::verify_program(p, m.prog, true);
    CHECK(vr_raw.valid && vr_raw.peak_live_regs <= 48, "Raw LiveRegMachine program must be valid <= 48 regs");

    auto dce = dce_physical_program(p, m.prog);
    auto vr_dce = santa2026::verify_program(p, dce, true);
    CHECK(vr_dce.valid && vr_dce.peak_live_regs <= vr_raw.peak_live_regs, "Physical DCE must stay valid and never raise peak");
    CHECK(vr_dce.length <= vr_raw.length && vr_dce.dead_non_target_ops == 0, "Physical DCE must eliminate dead ops");

    std::cout << "[PASS] test_live_reg_machine_invariants (bands=" << bands.size()
              << " raw=" << vr_raw.length << " dce=" << vr_dce.length
              << " pk=" << vr_dce.peak_live_regs << " scratch_recl=" << m.telemetry.scratch_reclaimed << ")" << std::endl;
}

static void test_d3_bloom_and_batch_stream(GpuRegBeamEngine& eng) {
    std::vector<uint64_t> K = {
        1, 2, 3, 5, 7, 11, 17, 29, 67, 131, 257, 1031, 4099, 16411, 65537, 262147, 1048583, 16777259
    };
    eng.build_index(K, kLimit60, true);
    CHECK(eng.is_d3_active(), "D3 must auto-activate for |K|<=56");
    const auto& hK = eng.host_K();
    const auto& hD2 = eng.host_D2_mat();
    CHECK(hD2.size() > 1000, "D2 materialized table should be non-trivial");

    // 1) Construct synthetic 60b D2 +- D3 target (6 ops)
    uint64_t u_d2 = (16777259ULL * 1048583ULL) + 65537ULL;  // D2: (a*b)+c
    uint64_t v_d3 = ((262147ULL * 16411ULL) * 4099ULL) - 131ULL;  // D3: ((a*b)*c)-d
    uint64_t T_add = u_d2 + v_d3;

    // 2) Construct synthetic 60b D2 * K +- D3 target (7 ops)
    uint64_t u2 = (1048583ULL * 65537ULL) - 1031ULL;  // D2
    uint64_t v2 = ((16411ULL * 4099ULL) * 257ULL) + 67ULL;  // D3
    uint64_t T_mulk = u2 * 16411ULL + v2;

    // 3) Construct synthetic exact-div (D2 + D3) / K target (7 ops)
    uint64_t kdiv = 7ULL;
    uint64_t T_div = 0ULL;
    for (size_t i = hD2.size() / 2; i < hD2.size(); ++i) {
        uint64_t u3 = hD2[i].val;
        if (u3 <= kLimit60 - v2 && ((u3 + v2) % kdiv) == 0ULL) {
            T_div = (u3 + v2) / kdiv;
            break;
        }
    }
    CHECK(T_div > 0ULL, "Could not construct exact-div test target");

    std::vector<uint64_t> batch = {T_add, T_mulk, T_div};
    std::vector<std::vector<CandidateChain>> out;
    eng.run_batch_d2_d3_stream(batch, 7, 128, 4, out);
    CHECK(out.size() == 3, "Output bucket count mismatch");
    for (size_t ti = 0; ti < 3; ++ti) {
        CHECK(!out[ti].empty(), "Batch D2-D3 stream missed synthetic target");
        int net = 0;
        CHECK(verify_chain_against_K(out[ti][0], hK, kLimit60, net) && net <= 7,
              "Batch D2-D3 chain verification failed");
    }
    std::cout << "[PASS] test_d3_bloom_and_batch_stream (|D2|=" << hD2.size()
              << " ops=[" << out[0][0].net_ops << "," << out[1][0].net_ops << "," << out[2][0].net_ops << "])" << std::endl;
}

static void test_end_to_end_cold_beam_60b(GpuRegBeamEngine& eng) {
    // Synthetic 60-bit 10-target puzzle with 1 starting value (like scored_0183!)
    // including coupled close targets and shared anchor products.
    santa2026::Puzzle p;
    p.id = "syn_cold_60b";
    p.starting_values = {1569};
    p.value_limit = static_cast<int64_t>(kLimit60);
    p.registers = 48;

    std::mt19937_64 rng(202629);
    std::vector<int64_t> targs;
    // 6 random 58-60b targets + 2 coupled pairs
    for (int i = 0; i < 6; ++i) {
        uint64_t v = (1ULL << 57) + (rng() % (1ULL << 58));
        targs.push_back(static_cast<int64_t>(v));
    }
    uint64_t anchor = 1569ULL * 1569ULL * 1569ULL * 1569ULL * 1569ULL;  // ~53b
    targs.push_back(static_cast<int64_t>(anchor + 1569ULL * 17ULL));
    targs.push_back(static_cast<int64_t>(anchor + 1569ULL * 17ULL + 1569ULL * 3ULL));
    targs.push_back(static_cast<int64_t>(anchor * 3ULL - 1569ULL));
    targs.push_back(static_cast<int64_t>(anchor * 3ULL + 1569ULL * 5ULL));
    p.targets = targs;

    ColdBeamConfig cfg;
    cfg.cold_time_sec = 20.0;
    cfg.warm_time_sec = 10.0;
    cfg.warm_max_rounds = 2;
    cfg.beam_states = 6;
    cfg.branch_per_state = 3;
    cfg.reg_cap = 44;
    cfg.probe_targets = 5;
    cfg.beam_width = 16384;
    cfg.expand_width = 8192;
    cfg.seed = 290099ULL;

    auto rep = solve_cold_regbeam(p, eng, cfg, true);
    CHECK(rep.valid, "End-to-end 60b cold beam failed");
    CHECK(rep.reg_sched_failures == 0, "reg_sched_failures must be 0");
    CHECK(rep.arm1_peak <= 48 && rep.arm2a_peak <= 48, "Peak live regs exceeded 48");
    CHECK(rep.arm2a_ops <= rep.arm1_ops, "Arm 2a must be monotone <= Arm 1");

    auto vr1 = santa2026::verify_program(p, rep.arm1_program, true);
    auto vr2 = santa2026::verify_program(p, rep.arm2a_program, true);
    CHECK(vr1.valid && vr2.valid, "Final verifier check failed");

    std::cout << "[PASS] test_end_to_end_cold_beam_60b (Arm1=" << rep.arm1_ops << " pk=" << rep.arm1_peak
              << " -> Arm2a=" << rep.arm2a_ops << " pk=" << rep.arm2a_peak
              << " joint=" << rep.joint_pair_steps_used
              << " bd2d3=" << rep.batch_d2d3_steps_used
              << " evict=" << rep.eviction.evictions_total << ")" << std::endl;
}

int main() {
    test_live_reg_machine_invariants();
    GpuRegBeamEngine eng(0, 2048);
    test_d3_bloom_and_batch_stream(eng);
    test_end_to_end_cold_beam_60b(eng);
    std::cout << "ALL REGBEAM_COLD_GPU TESTS PASSED!" << std::endl;
    return 0;
}
