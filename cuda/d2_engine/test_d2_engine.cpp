#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <unordered_set>
#include <vector>

#include "fast_arith.hpp"
#include "gpu_d2_oracle.cuh"
#include "lateral_solver.hpp"
#include "num_theory.hpp"
#include "reg_sched.hpp"
#include "seed_constructor.hpp"
#include "verifier.hpp"

using namespace d2_engine;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

void test_fast_div64() {
    std::mt19937_64 rng(123456789ULL);
    const uint64_t L = 1000000000000000000ULL;
    std::vector<uint64_t> divisors = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 17, 31, 64, 127, 256,
        997, 1024, 65536, 1000000007ULL, 999999999999999989ULL, (1ULL << 40), (1ULL << 40) + 1
    };
    for (int i = 0; i < 100; ++i) {
        divisors.push_back((rng() % L) + 1ULL);
    }

    for (uint64_t d : divisors) {
        auto fd = make_fast_div64(d, L);
        check(fd.mul_lim == L / d, "FastDiv64 mul_lim exact");
        // Test exact multiples
        for (int t = 0; t < 20; ++t) {
            uint64_t mult = (t == 0) ? 1ULL : ((rng() % std::max<uint64_t>(1ULL, L / d)) + 1ULL);
            uint64_t x = mult * d;
            uint64_t q = 0;
            bool ok = fd.try_div(x, q);
            check(ok && q == mult, "FastDiv64 exact multiple");
            if (d > 1ULL && x + 1ULL <= L) {
                uint64_t q2 = 0;
                check(!fd.try_div(x + 1ULL, q2), "FastDiv64 non-multiple +1 rejected");
            }
            if (d > 1ULL && x > 1ULL) {
                uint64_t q3 = 0;
                check(!fd.try_div(x - 1ULL, q3), "FastDiv64 non-multiple -1 rejected");
            }
        }
        // Test random values
        for (int t = 0; t < 50; ++t) {
            uint64_t x = (rng() % L) + 1ULL;
            uint64_t q = 0;
            bool ok = fd.try_div(x, q);
            bool exact = ((x % d) == 0ULL);
            check(ok == exact && (!ok || q == x / d), "FastDiv64 random exact match");
        }
    }
    std::cout << "[PASS] test_fast_div64\n";
}

void test_bloom_and_witness_recovery(GpuD2Oracle& oracle) {
    const uint64_t L = 1000000000000000000ULL;
    std::vector<uint64_t> K = {
        3, 7, 13, 29, 64, 131, 509, 1021, 4093, 16381,
        65521, 262139, 1048573, 10000007ULL, 100000007ULL, 500000003ULL
    };
    std::sort(K.begin(), K.end());
    std::vector<S1Entry> S1;
    build_s1_cpu(K, L, S1);
    check(!S1.empty(), "S1 non-empty");

    auto bst = oracle.build_d2(K, S1, L);
    check(bst.d2_ops_inserted > 1000, "D2 Bloom populated");

    // 1. Verify ZERO false negatives on true D2 values (covering all 8 D2OpDirs!)
    std::vector<uint64_t> true_d2;
    std::unordered_set<uint64_t> true_set;
    for (uint64_t k : K) true_set.insert(k);
    for (const auto& e : S1) true_set.insert(e.val);

    std::mt19937_64 rng(999);
    for (int sample = 0; sample < 2000; ++sample) {
        const auto& s_ent = S1[rng() % S1.size()];
        uint64_t s = s_ent.val;
        uint64_t k = K[rng() % K.size()];
        if (s <= L - k) true_d2.push_back(s + k);
        if (s != k) true_d2.push_back(s > k ? s - k : k - s);
        uint64_t p = 0;
        if (mul_le_limit(s, k, L, p)) true_d2.push_back(p);
        if (s >= k && (s % k) == 0ULL) true_d2.push_back(s / k);
        if (k > s && (k % s) == 0ULL) true_d2.push_back(k / s);
        if (s <= L - s) true_d2.push_back(s + s);
        if (mul_le_limit(s, s, L, p)) true_d2.push_back(p);
    }

    auto bloom_res = oracle.batch_bloom_probe(true_d2);
    int false_neg = 0;
    for (uint8_t b : bloom_res) {
        if (!b) ++false_neg;
    }
    check(false_neg == 0, "Zero Bloom false negatives on true D2 values");

    auto wits = oracle.batch_recover_witnesses(true_d2);
    int bad_wits = 0;
    for (size_t i = 0; i < true_d2.size(); ++i) {
        const auto& w = wits[i];
        if (w.tier > 2 || w.val != true_d2[i]) {
            ++bad_wits;
            continue;
        }
        // Verify witness arithmetic independently!
        uint64_t computed = 0;
        if (w.tier == 0) {
            computed = K[w.idx_a];
        } else if (w.tier == 1) {
            computed = S1[w.idx_a].val;
        } else {
            uint64_t s = S1[w.idx_a].val;
            if (w.op_dir == D2_S_DBL) computed = s + s;
            else if (w.op_dir == D2_S_SQ) computed = s * s;
            else {
                uint64_t k = K[w.idx_b];
                if (w.op_dir == D2_S_ADD_K) computed = s + k;
                else if (w.op_dir == D2_S_SUB_K) computed = s - k;
                else if (w.op_dir == D2_K_SUB_S) computed = k - s;
                else if (w.op_dir == D2_S_MUL_K) computed = s * k;
                else if (w.op_dir == D2_S_DIV_K) computed = s / k;
                else if (w.op_dir == D2_K_DIV_S) computed = k / s;
            }
        }
        if (computed != true_d2[i]) ++bad_wits;
    }
    check(bad_wits == 0, "100% exact GPU witness recovery on all true D2 values");

    // 2. Verify FPR & 0 false accepts on 50,000 random 58-bit probes
    std::vector<uint64_t> rand_vals(50000);
    for (auto& v : rand_vals) {
        v = (rng() % (L / 2ULL)) + (L / 2ULL) - 1000ULL;
    }
    auto rand_bloom = oracle.batch_bloom_probe(rand_vals);
    int bloom_fp = 0;
    std::vector<uint64_t> hit_vals;
    for (size_t i = 0; i < rand_vals.size(); ++i) {
        if (rand_bloom[i]) {
            ++bloom_fp;
            hit_vals.push_back(rand_vals[i]);
        }
    }
    // Any Bloom hit that passes witness recovery MUST be a genuine mathematical D2 value!
    int fake_witnesses = 0;
    if (!hit_vals.empty()) {
        auto rw = oracle.batch_recover_witnesses(hit_vals);
        for (size_t i = 0; i < hit_vals.size(); ++i) {
            if (rw[i].tier <= 2) {
                // Verify it's actually mathematically valid!
                uint64_t v = hit_vals[i];
                const auto& w = rw[i];
                bool ok = false;
                if (w.tier == 0 && K[w.idx_a] == v) ok = true;
                else if (w.tier == 1 && S1[w.idx_a].val == v) ok = true;
                else if (w.tier == 2) {
                    uint64_t s = S1[w.idx_a].val;
                    uint64_t out = 0;
                    if (w.op_dir == D2_S_DBL) ok = eval_op_u64(OP_ADD, s, s, L, out) && out == v;
                    else if (w.op_dir == D2_S_SQ) ok = eval_op_u64(OP_MUL, s, s, L, out) && out == v;
                    else {
                        uint64_t k = K[w.idx_b];
                        if (w.op_dir == D2_S_ADD_K) ok = eval_op_u64(OP_ADD, s, k, L, out) && out == v;
                        else if (w.op_dir == D2_S_SUB_K) ok = eval_op_u64(OP_SUB, s, k, L, out) && out == v;
                        else if (w.op_dir == D2_K_SUB_S) ok = eval_op_u64(OP_SUB, k, s, L, out) && out == v;
                        else if (w.op_dir == D2_S_MUL_K) ok = eval_op_u64(OP_MUL, s, k, L, out) && out == v;
                        else if (w.op_dir == D2_S_DIV_K) ok = eval_op_u64(OP_DIV, s, k, L, out) && out == v;
                        else if (w.op_dir == D2_K_DIV_S) ok = eval_op_u64(OP_DIV, k, s, L, out) && out == v;
                    }
                }
                if (!ok) ++fake_witnesses;
            }
        }
    }
    check(fake_witnesses == 0, "Zero false-accepts after GPU witness verification");
    check(bloom_fp < 50, "Low Bloom FPR on 50k random 58-bit probes");
    std::cout << "[PASS] test_bloom_and_witness_recovery (bloom_fp=" << bloom_fp
              << "/50000, build_ms=" << bst.total_build_ms << ")\n";
}

void test_planted_rebuilds(GpuD2Oracle& oracle) {
    const uint64_t L = 1000000000000000000ULL;
    std::vector<uint64_t> K = {
        3, 7, 13, 29, 53, 101, 257, 1009, 4099, 16411,
        65537, 262147, 1048583, 8388617ULL, 33554467ULL, 134217757ULL
    };
    std::sort(K.begin(), K.end());
    std::vector<S1Entry> S1;
    build_s1_cpu(K, L, S1);
    oracle.build_d2(K, S1, L);

    auto run_planted = [&](const char* name, uint64_t X, int max_ops, int expect_max_cost) {
        auto divs = (max_ops >= 5) ? nt::build_divisor_queries(X, K, L, max_ops) : std::vector<DivisorPairQuery>{};
        std::vector<VerifiedGpuHit> hits;
        auto qst = oracle.query_target(X, max_ops, /*want_deep=*/true, divs, hits);
        int best_cost = 999;
        int rec_fail = 0;
        for (const auto& h : hits) {
            RebuildCandidate rc;
            if (!reconstruct_gpu_hit(h, X, K, S1, L, rc)) {
                ++rec_fail;
                continue;
            }
            if (rc.net_ops < best_cost) best_cost = rc.net_ops;
            // Also verify via reg_sched + verifier.hpp!
            santa2026::Puzzle p;
            p.id = name;
            for (uint64_t k : K) p.starting_values.push_back(static_cast<int64_t>(k));
            p.targets = {static_cast<int64_t>(X)};
            p.value_limit = static_cast<int64_t>(L);
            p.registers = 48;
            std::vector<uint64_t> V = K;
            for (uint64_t v : rc.new_vals) V.push_back(v);
            auto sr = reg_sched::try_schedule_48(to_sched_spec(p), V, 0, 1);
            check(sr.feasible && sr.verified, "Planted rebuild scheduled & verified by reg_sched");
            auto vr = santa2026::verify_program(p, from_sched_program(sr.program), true);
            check(vr.valid && vr.length <= rc.net_ops, "Planted rebuild passes exact verifier.hpp");
            break;  // verify first valid candidate to keep test snappy
        }
        check(rec_fail == 0, "Zero host reconstruction failures on planted target");
        check(best_cost <= expect_max_cost, name);
        std::cout << "  planted " << name << ": X=" << X << " best_ops=" << best_cost
                  << " (expect<=" << expect_max_cost << ", hits=" << hits.size()
                  << ", q_ms=" << qst.total_query_ms << ")\n";
    };

    // Planted 3-op: d + k (d = s1 * k1)
    uint64_t sA = S1[S1.size() / 2].val;
    uint64_t sB = S1[S1.size() / 3].val;
    uint64_t sC = S1[S1.size() * 2 / 3].val;
    uint64_t d1 = sA + K[7];
    uint64_t d2 = sB * K[4];
    run_planted("3op_d_add_k", d1 + K[11], 4, 3);
    run_planted("3op_s1_add_s2", sA + sB, 4, 3);

    // Planted 4-op: d + s, (s1 * s2) + k, exact division (s1 + s2) / k
    run_planted("4op_d_add_s", d2 + sC, 4, 4);
    uint64_t s_small1 = S1[50].val;
    uint64_t s_small2 = S1[80].val;
    run_planted("4op_s1s2_add_k", s_small1 * s_small2 + K[5], 4, 4);

    // Planted 5-op: d1 + d2, d1 - d2, d1 * d2
    uint64_t d3 = S1[S1.size() - 20].val + K[9];
    uint64_t d4 = S1[S1.size() - 50].val + K[6];
    run_planted("5op_d1_add_d2", d3 + d4, 5, 5);
    if (d3 > d4) run_planted("5op_d1_sub_d2", d3 - d4, 5, 5);
    uint64_t d_f1 = S1[40].val + K[3];
    uint64_t d_f2 = S1[70].val + K[5];
    run_planted("5op_d1_mul_d2", d_f1 * d_f2, 5, 5);

    // Planted 6-op: (s1 * s2) + d, (d1 * k) + d2, |X + k| = d1 + d2, exact division (d1 + d2) / k
    uint64_t A = S1[S1.size() / 4].val;
    uint64_t B = S1[S1.size() / 4 + 3].val;
    uint64_t P_ab = 0;
    if (mul_le_limit(A, B, L, P_ab) && P_ab + d1 <= L) {
        run_planted("6op_s1s1_add_d2", P_ab + d1, 6, 6);
    }
    uint64_t P_dk = 0;
    if (mul_le_limit(d1, K[10], L, P_dk) && P_dk + d2 <= L) {
        run_planted("6op_d2k_add_d2", P_dk + d2, 6, 6);
    }
    // Exact division 6-op: find (d1 + d2) divisible by K[0]=3
    uint64_t d_div1 = S1[S1.size() - 10].val + K[2];
    uint64_t d_div2 = S1[S1.size() - 11].val + K[4];
    for (int shift = 0; shift < 16; ++shift) {
        uint64_t cand = (S1[S1.size() - 11 - shift].val + K[4]);
        if ((d_div1 + cand) % K[0] == 0ULL) {
            d_div2 = cand;
            break;
        }
    }
    if ((d_div1 + d_div2) % K[0] == 0ULL) {
        run_planted("6op_exact_div", (d_div1 + d_div2) / K[0], 6, 6);
    }
    // Shifted 6-op: X = (d3 + d4) - K[12]
    if (d3 + d4 > K[12]) {
        run_planted("6op_shifted_d1_d2", d3 + d4 - K[12], 6, 6);
    }

    std::cout << "[PASS] test_planted_rebuilds\n";
}

void test_v5_quot_nudge_and_joint_hubs(GpuD2Oracle& oracle) {
    const uint64_t L = 1000000000000000000ULL;
    std::vector<uint64_t> K = {
        3, 7, 13, 29, 53, 101, 257, 1009, 4099, 16411,
        65537, 262147, 1048583, 8388617ULL, 33554467ULL, 134217757ULL
    };
    std::sort(K.begin(), K.end());
    std::vector<S1Entry> S1;
    build_s1_cpu(K, L, S1);
    oracle.build_d2(K, S1, L);

    // 1. Planted ceiling-safe D2-Quotient-Nudge: X = d1 * d2 + k (near 60-bit ceiling!)
    uint64_t d1 = S1[S1.size() / 2].val + K[5];
    uint64_t d2 = S1[S1.size() / 3].val + K[8];
    uint64_t P = 0;
    if (mul_le_limit(d1, d2, L, P) && P <= L - K[10]) {
        uint64_t X = P + K[10];
        std::vector<VerifiedGpuHit> qhits;
        auto qst = oracle.query_d2_quot_nudge(X, 8, true, qhits);
        int valid_qn = 0;
        for (const auto& h : qhits) {
            RebuildCandidate rc;
            if (reconstruct_gpu_hit(h, X, K, S1, L, rc)) ++valid_qn;
        }
        check(valid_qn > 0, "v5 D2-Quotient-Nudge recovers planted X = d1*d2 + k");
        std::vector<QuotSplitCand> qsc;
        oracle.get_quot_splits(qsc, 8);
        for (const auto& c : qsc) {
            check(c.P <= L && c.q >= 2ULL, "v5 QuotSplitCand strictly ceiling-safe");
        }
        std::cout << "  v5 d2_quot_nudge: X=" << X << " valid_hits=" << valid_qn
                  << " quot_splits=" << qsc.size() << " q_ms=" << qst.total_query_ms << "\n";
    }

    // 2. Planted 2-target Joint Hub (Mode 1: shared w in D2, X1 = w*k1 + r1, X2 = w*k2 - r2)
    uint64_t w = S1[S1.size() / 4].val + K[6];
    uint64_t r1 = S1[S1.size() / 5].val + K[2];
    uint64_t r2 = S1[S1.size() / 6].val + K[3];
    uint64_t p1 = 0, p2 = 0;
    if (mul_le_limit(w, K[9], L, p1) && mul_le_limit(w, K[10], L, p2) &&
        p1 <= L - r1 && p2 > r2) {
        uint64_t X1 = p1 + r1;
        uint64_t X2 = p2 - r2;
        std::vector<JointPairHit> jhits;
        auto jst = oracle.query_joint_pair_hubs(X1, X2, /*scan_d2_hubs=*/true, jhits);
        int valid_m1 = 0;
        for (const auto& jh : jhits) {
            if (jh.mode != 1) continue;
            std::vector<uint64_t> nv;
            if (!reconstruct_joint_pair_hit(jh, X1, X2, K, S1, {}, L, nv)) continue;
            ++valid_m1;
            // Verify via reg_sched + santa2026::verify_program!
            santa2026::Puzzle p;
            p.id = "joint_pair_m1";
            for (uint64_t kv : K) p.starting_values.push_back(static_cast<int64_t>(kv));
            p.targets = {static_cast<int64_t>(X1), static_cast<int64_t>(X2)};
            p.value_limit = static_cast<int64_t>(L);
            p.registers = 48;
            std::vector<uint64_t> V = K;
            V.insert(V.end(), nv.begin(), nv.end());
            std::sort(V.begin(), V.end());
            V.erase(std::unique(V.begin(), V.end()), V.end());
            auto sr = reg_sched::try_schedule_48(to_sched_spec(p), V, 0, 1);
            check(sr.feasible && sr.verified, "v5 JointPairHit Mode 1 scheduled & verified");
            auto vr = santa2026::verify_program(p, from_sched_program(sr.program), true);
            check(vr.valid && vr.peak_live_regs <= 48, "v5 JointPairHit Mode 1 passes exact verifier.hpp");
            break;
        }
        check(valid_m1 > 0, "v5 query_joint_pair_hubs recovers planted 2-target Mode 1 hub");
        std::cout << "  v5 joint_pair_hubs: X1=" << X1 << " X2=" << X2
                  << " hits=" << jhits.size() << " valid_m1=" << valid_m1
                  << " q_ms=" << jst.total_query_ms << "\n";
    }
    std::cout << "[PASS] test_v5_quot_nudge_and_joint_hubs\n";
}

void test_v6_shifted_factor_and_async_overlap(GpuD2Oracle& oracle) {
    const uint64_t L = 1000000000000000000ULL;
    std::vector<uint64_t> K = {
        3, 7, 13, 29, 64, 131, 509, 1021, 4093, 16381,
        65521, 262139, 1048573, 10000007ULL, 100000007ULL, 500000003ULL
    };
    std::vector<S1Entry> S1;
    build_s1_cpu(K, L, S1, 4000);

    // Planted shifted factor target: X = d1 * d2 + k_shift where d1, d2 in D2!
    // Pick two ~9-digit D2 values so d1 * d2 <= L and both are in D2(K, S1).
    uint64_t d1 = 0, d2 = 0;
    for (const auto& e : S1) {
        if (e.val > 100000000ULL && e.val < 500000000ULL) {
            uint64_t cand = e.val + K[4];
            if (d1 == 0) d1 = cand;
            else if (cand != d1 && d2 == 0) { d2 = cand; break; }
        }
    }
    check(d1 > 0 && d2 > 0, "v6 found two ~9-digit D2 factors");
    uint64_t prod = 0;
    check(mul_le_limit(d1, d2, L, prod) && prod <= L - K[5], "v6 product d1*d2 + K[5] <= L");
    uint64_t X = prod + K[5];

    // Test async 2-phase build_d2_launch + CPU build_shifted_factor_queries overlap + build_d2_finish!
    oracle.build_d2_launch(K, S1, L);
    auto div_q = nt::build_shifted_factor_queries(X, K, &S1, L, 7, 200.0, 65536);
    auto bst = oracle.build_d2_finish();
    check(bst.d2_ops_inserted > 0, "v6 async build_d2_launch/finish inserted D2 values");
    check(!div_q.empty(), "v6 build_shifted_factor_queries produced divisor pairs");

    std::vector<VerifiedGpuHit> hits;
    auto qst = oracle.query_divisor_pairs(div_q, hits);
    int valid_6d = 0;
    for (const auto& h : hits) {
        RebuildCandidate rc;
        if (reconstruct_gpu_hit(h, X, K, S1, L, rc)) ++valid_6d;
    }
    check(valid_6d > 0, "v6 shifted Pollard-Rho + GPU query_divisor_pairs recovers planted X = d1*d2 + k");

    // Also verify balanced pair prioritization: for Y = 1000003 * 1000033, balanced pair is included
    std::vector<DivisorPairQuery> pairs;
    nt::collect_divisor_pairs_for_goal(1000003ULL * 1000033ULL, 0, 0, 2000, 16, pairs);
    bool found_balanced = false;
    for (const auto& pr : pairs) {
        if ((pr.a == 1000003ULL && pr.b == 1000033ULL) ||
            (pr.a == 1000033ULL && pr.b == 1000003ULL)) {
            found_balanced = true;
            break;
        }
    }
    check(found_balanced, "v6 collect_divisor_pairs_for_goal finds balanced semiprime pair");
    std::cout << "[PASS] test_v6_shifted_factor_and_async_overlap (pairs=" << div_q.size()
              << ", valid_6d=" << valid_6d << ", q6d_ms=" << qst.q6d_ms << ")\n";
}

void test_v6_liveness_windows_and_remat_rescue() {
    // 1. Tight R=8 base program with an existing recomputation + liveness window pools
    santa2026::Puzzle p;
    p.id = "v6_tight_remat";
    p.starting_values = {10, 17};
    p.value_limit = 1000000000000ULL;
    p.registers = 8;

    std::vector<santa2026::Instruction> prog;
    prog.push_back({'+', 0, 1, 2});  // r2 = 27
    prog.push_back({'+', 2, 0, 3});  // r3 = 37
    prog.push_back({'+', 3, 1, 4});  // r4 = 54
    prog.push_back({'+', 4, 0, 5});  // r5 = 64
    prog.push_back({'+', 5, 1, 6});  // r6 = 81
    prog.push_back({'+', 6, 1, 7});  // r7 = 98
    prog.push_back({'+', 7, 0, 7});  // r7 = 108
    prog.push_back({'+', 7, 1, 7});  // r7 = 125 (T_old)
    prog.push_back({'*', 2, 3, 2});  // r2 = 999
    prog.push_back({'*', 4, 5, 4});  // r4 = 3456
    prog.push_back({'*', 6, 0, 6});  // r6 = 810
    prog.push_back({'/', 0, 0, 3});  // r3 = 1
    prog.push_back({'+', 2, 3, 2});  // r2 = 1000
    prog.push_back({'+', 4, 1, 4});  // r4 = 3473
    prog.push_back({'+', 6, 1, 6});  // r6 = 827

    p.targets = {125, 1000, 3473, 827};
    auto vr0 = santa2026::verify_program(p, prog, true);
    check(vr0.valid && vr0.peak_live_regs <= 8, "v6 synthetic tight base program valid in <= 8 regs");

    std::vector<uint64_t> K_kept = {1, 10, 17, 27, 37, 54, 64, 81, 810, 827, 999, 1000, 3456, 3473};
    LivenessPools lp;
    bool ok_lp = build_liveness_window_pools(p, prog, K_kept, 125, lp);
    check(ok_lp && !lp.K_local.empty() && !lp.K_tail.empty(), "v6 build_liveness_window_pools succeeds with non-empty K_local & K_tail");
    check(lp.orig_step >= 0, "v6 build_liveness_window_pools locates orig_step");

    std::vector<uint64_t> next_V = K_kept;
    next_V.push_back(44);   // 27 + 17
    next_V.push_back(125);  // 81 + 44
    std::sort(next_V.begin(), next_V.end());
    next_V.erase(std::unique(next_V.begin(), next_V.end()), next_V.end());

    std::vector<santa2026::Instruction> out_prog;
    int out_peak = 0, remats_used = 0;
    bool ok_sp = try_splice_schedule_v6(p, prog, next_V, 125, /*max_remat=*/2,
                                        static_cast<int>(prog.size()) - 1, out_prog, out_peak, remats_used);
    check(ok_sp && out_peak <= 8 && static_cast<int>(out_prog.size()) < static_cast<int>(prog.size()),
          "v6 try_splice_schedule_v6 produces strictly shorter valid program in <= 8 regs");
    if (ok_sp) {
        auto vr1 = santa2026::verify_program(p, out_prog, true);
        check(vr1.valid && vr1.peak_live_regs <= 8, "v6 spliced program passes exact verifier.hpp");
    }

    // 2. Tight R=7 program with 2-temp splice (10-op chain -> 3-op tree {170, 999, 1169})
    santa2026::Puzzle p7;
    p7.id = "v6_belady_remat";
    p7.starting_values = {10, 17};
    p7.value_limit = 1000000000000ULL;
    p7.registers = 7;
    std::vector<santa2026::Instruction> prog7;
    prog7.push_back({'+', 0, 1, 2});  // r2 = 27
    prog7.push_back({'+', 2, 0, 3});  // r3 = 37
    prog7.push_back({'+', 3, 1, 4});  // r4 = 54
    prog7.push_back({'+', 4, 0, 5});  // r5 = 64
    prog7.push_back({'*', 0, 5, 6});  // 640
    prog7.push_back({'+', 6, 5, 6});  // 704
    prog7.push_back({'+', 6, 5, 6});  // 768
    prog7.push_back({'+', 6, 5, 6});  // 832
    prog7.push_back({'+', 6, 5, 6});  // 896
    prog7.push_back({'+', 6, 5, 6});  // 960
    prog7.push_back({'+', 6, 5, 6});  // 1024
    prog7.push_back({'+', 6, 5, 6});  // 1088
    prog7.push_back({'+', 6, 4, 6});  // 1142
    prog7.push_back({'+', 6, 2, 6});  // 1169 (T_old)
    prog7.push_back({'*', 2, 4, 2});  // 27*54 = 1458
    prog7.push_back({'*', 3, 5, 3});  // 37*64 = 2368
    prog7.push_back({'+', 2, 0, 2});  // 1468
    prog7.push_back({'+', 3, 1, 3});  // 2385
    p7.targets = {1169, 1468, 2385};
    auto vr7 = santa2026::verify_program(p7, prog7, true);
    check(vr7.valid && vr7.peak_live_regs == 7, "v6 Belady remat test base program has exact peak = 7");

    std::vector<uint64_t> V7 = {10, 17, 27, 37, 54, 64, 170, 999, 1169, 1458, 1468, 2368, 2385};
    std::vector<santa2026::Instruction> out7;
    int peak7 = 0, remat7 = 0;
    bool ok7 = try_splice_schedule_v6(p7, prog7, V7, 1169, /*max_remat=*/3,
                                      static_cast<int>(prog7.size()) - 1, out7, peak7, remat7);
    check(ok7 && peak7 <= 7 && static_cast<int>(out7.size()) <= static_cast<int>(prog7.size()) - 6,
          "v6 try_splice_schedule_v6 resolves 2-temp peak>R splice into <= 7 regs");
    if (ok7) {
        auto vr7_out = santa2026::verify_program(p7, out7, true);
        check(vr7_out.valid && vr7_out.peak_live_regs <= 7, "v6 rescued 7-reg program passes exact verifier.hpp");
    }

    std::cout << "[PASS] test_v6_liveness_windows_and_remat_rescue (len "
              << prog7.size() << " -> " << out7.size() << ", peak=" << peak7
              << ", remat=" << remat7 << ", |K_local|=" << lp.K_local.size()
              << ", |K_tail|=" << lp.K_tail.size() << ")\n";
}

void test_end_to_end_puzzle(GpuD2Oracle& oracle) {
    // Synthetic hard 55-bit 10-target puzzle: build clean seed, optimize with CUDA D2/D3 lateral walk
    santa2026::Puzzle p;
    p.id = "synth_55bit";
    p.starting_values = {317, 829, 1451};
    p.value_limit = 1000000000000000000LL;
    p.registers = 48;
    std::mt19937_64 rng(2026);
    for (int i = 0; i < 10; ++i) {
        p.targets.push_back(static_cast<int64_t>((rng() % 30000000000000000ULL) + 1000000000000000ULL));
    }

    auto seed_prog = build_clean_seed_program(p, 77);
    auto vr0 = santa2026::verify_program(p, seed_prog, true);
    check(vr0.valid, "Seed program valid");

    SolverOptions sopts;
    sopts.seconds_per_puzzle = 2.0;
    sopts.seed = 42;
    auto rep = solve_puzzle_d2_lateral(p, seed_prog, oracle, sopts);

    check(rep.verified_ok, "End-to-end solved program verified");
    check(rep.reconstruct_failures == 0, "Zero reconstruction failures in end-to-end solve");
    check(rep.final_len < rep.init_len, "CUDA D2/D3 engine strictly reduced synthetic 55-bit seed");
    check(rep.final_peak_regs <= 48, "Peak registers <= 48");
    std::cout << "[PASS] test_end_to_end_puzzle (len " << rep.init_len
              << " -> " << rep.after_compact_len << " -> " << rep.final_len
              << ", builds=" << rep.gpu_d2_builds
              << ", wins=" << rep.accepted_strict_moves
              << ", lat=" << rep.accepted_lateral_moves << ")\n";
}

}  // namespace

int main() {
    test_fast_div64();

    GpuOracleConfig cfg;
    cfg.gpu_id = 0;
    cfg.bloom_mb = 256;  // compact for fast unit tests
    GpuD2Oracle oracle(cfg);
    auto info = oracle.device_info();
    std::cout << "Testing on GPU " << info.device_id << ": " << info.name
              << " (sm_" << info.cc_major << info.cc_minor << ")\n";

    test_bloom_and_witness_recovery(oracle);
    test_planted_rebuilds(oracle);
    test_v5_quot_nudge_and_joint_hubs(oracle);
    test_v6_shifted_factor_and_async_overlap(oracle);
    test_v6_liveness_windows_and_remat_rescue();
    test_end_to_end_puzzle(oracle);

    std::cout << "\nUnit test results: " << g_pass << " passed, " << g_fail << " failed.\n";
    return (g_fail == 0) ? 0 : 1;
}
