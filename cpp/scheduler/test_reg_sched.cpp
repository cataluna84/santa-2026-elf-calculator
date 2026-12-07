#include "reg_sched.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <vector>

using namespace reg_sched;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        g_pass++;
    } else {
        g_fail++;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

// ============================================================================
// Exact 2^n Subset DP for Fixed DAGs (Ground-Truth Optimal Peak Registers!)
// Used to verify our Dominance Cascade theorem AND scheduler optimality.
// ============================================================================
int exact_dp_min_peak(const FixedDag& dag, bool enforce_dominance) {
    detail::DagView dv = detail::build_dag_view(dag, true);
    const std::vector<int>& U = dv.active_non_start_ids;
    const int n = static_cast<int>(U.size());
    assert(n <= 14);
    std::vector<int> idx_of(static_cast<size_t>(dv.N), -1);
    for (int i = 0; i < n; ++i) idx_of[U[i]] = i;

    const int FULL = (1 << n);
    std::vector<int> dp(static_cast<size_t>(FULL), 1e9);

    // Precompute bitmasks of preds and children (among U) for every node
    std::vector<int> pred_mask(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; ++i) {
        int u = U[i];
        if (!dv.any_unit[u]) {
            int a = dv.pred_a[u], b = dv.pred_b[u];
            if (a >= 0 && idx_of[a] >= 0) pred_mask[i] |= (1 << idx_of[a]);
            if (b >= 0 && idx_of[b] >= 0) pred_mask[i] |= (1 << idx_of[b]);
        }
    }

    // Initial live count from starts
    int init_live = 0;
    for (int u = 0; u < dv.N; ++u) {
        if (dv.is_start[u] && dv.out_deg[u] > 0) init_live++;
    }
    dp[0] = std::max(dv.num_start_regs, init_live);

    std::vector<int> rem_uses(static_cast<size_t>(dv.N), 0);

    for (int mask = 0; mask < FULL - 1; ++mask) {
        if (dp[mask] >= 1e8) continue;

        // Reconstruct rem_uses and current live count for `mask`
        rem_uses = dv.out_deg;
        for (int i = 0; i < n; ++i) {
            if ((mask >> i) & 1) {
                int u = U[i];
                if (!dv.any_unit[u]) {
                    int a = dv.pred_a[u], b = dv.pred_b[u];
                    if (a >= 0) rem_uses[a]--;
                    if (b >= 0 && b != a) rem_uses[b]--;
                }
            }
        }
        int live = 0;
        for (int u = 0; u < dv.N; ++u) {
            if (!dv.active[u]) continue;
            bool done = dv.is_start[u] || (idx_of[u] >= 0 && ((mask >> idx_of[u]) & 1));
            if (done && rem_uses[u] > 0) live++;
        }

        // Collect ready nodes
        std::vector<int> ready;
        int forced_killer = -1;
        for (int i = 0; i < n; ++i) {
            if ((mask >> i) & 1) continue;
            if ((pred_mask[i] & mask) != pred_mask[i]) continue;
            ready.push_back(i);
            if (enforce_dominance && forced_killer < 0) {
                int u = U[i];
                int k = 0;
                if (!dv.any_unit[u]) {
                    int a = dv.pred_a[u], b = dv.pred_b[u];
                    if (a >= 0 && rem_uses[a] == 1) k++;
                    if (b >= 0 && b != a && rem_uses[b] == 1) k++;
                }
                if (k >= 1 || (dv.out_deg[u] == 0 && live + 1 <= dp[mask])) {
                    forced_killer = i;
                }
            }
        }

        if (enforce_dominance && forced_killer >= 0) {
            ready.clear();
            ready.push_back(forced_killer);
        }

        for (int i : ready) {
            int u = U[i];
            int k = 0;
            if (!dv.any_unit[u]) {
                int a = dv.pred_a[u], b = dv.pred_b[u];
                if (a >= 0 && rem_uses[a] == 1) k++;
                if (b >= 0 && b != a && rem_uses[b] == 1) k++;
            }
            int rn = live + (k == 0 ? 1 : 0);
            int np = std::max(dp[mask], rn);
            int nmask = mask | (1 << i);
            if (np < dp[nmask]) dp[nmask] = np;
        }
    }
    return dp[FULL - 1];
}

// ============================================================================
// Test 1: Machine Semantics, Verifier & Exact Overwrite-on-Last-Use Edge Cases
// ============================================================================
void test_semantics_and_overwrite_edge_cases() {
    std::cout << "--- Test 1: Semantics & Overwrite-on-Last-Use Edge Cases ---\n";

    // 1a. Arithmetic boundaries near 10^18
    uint64_t out = 0;
    const uint64_t LIM = 1000000000000000000ULL; // 10^18
    check(eval_op(Op::Mul, 1000000000ULL, 1000000000ULL, LIM, out) && out == LIM, "10^9 * 10^9 == 10^18 legal");
    check(!eval_op(Op::Mul, 1000000000ULL, 1000000001ULL, LIM, out), "10^9 * (10^9+1) > 10^18 rejected");
    check(!eval_op(Op::Add, LIM - 1, 2ULL, LIM, out), "Add overflow > 10^18 rejected");
    check(eval_op(Op::Add, LIM - 1, 1ULL, LIM, out) && out == LIM, "Add == 10^18 legal");
    check(!eval_op(Op::Sub, 5, 5, LIM, out), "Sub a==b rejected");
    check(!eval_op(Op::Sub, 3, 5, LIM, out), "Sub a<b rejected");
    check(eval_op(Op::Sub, 6, 5, LIM, out) && out == 1, "Sub 6-5==1 legal");
    check(!eval_op(Op::Div, 7, 3, LIM, out), "Div non-exact rejected");
    check(eval_op(Op::Div, 12, 12, LIM, out) && out == 1, "Div x/x==1 legal");

    // 1b. Target already in starting_values (0 instructions)
    {
        PuzzleSpec sp{{5, 12}, {5, 12}, 1000, 48};
        auto res = schedule_value_set(sp, {5, 12});
        check(res.feasible && res.verified && res.num_instructions == 0, "Targets already in starts -> 0 instr");
    }

    // 1c. Duplicate starting_values: extra register immediately free
    {
        PuzzleSpec sp{{7, 7}, {14, 21}, 1000, 2};
        // Register 0 holds 7, register 1 holds 7. With 2 regs:
        // [+, 0, 0, 1] -> reg1 = 14 (reg0=7 still live), [+, 0, 1, 0] -> reg0 = 21! Peak == 2!
        ScheduleOptions opts;
        opts.target_registers = 2;
        auto res = schedule_value_set(sp, {7, 14, 21}, opts);
        check(res.feasible && res.verified && res.peak_registers == 2, "Duplicate starts fit in 2 regs");
    }

    // 1d. Exact Overwrite-on-Last-Use at the 48-register boundary!
    // Build a chain of 48 live values (s_0 = 2, plus 47 distinct values v_1..v_47 all kept live)
    // Case A: pure target t = v_1 + v_2 while ALL 48 values STILL have a later use (kills == 0) -> MUST need 49 regs!
    // Case B: pure target t = v_1 + v_2 where v_1's LAST USE is t (kills == 1) -> MUST fit in 48 regs via in-place overwrite!
    // Case C: non-sink u = v_1 + v_2 where BOTH v_1 and v_2 die at u (kills == 2) -> MUST fit in 48 regs!
    {
        // Construct FixedDag for Case A (48 values live before step T_mid, all 48 still used AFTER step T_mid)
        // Start with 48 starting values s_0..s_47 (vals 100..147) so we can test step 1 directly at live=48!
        PuzzleSpec sp;
        sp.num_registers = 48;
        sp.value_limit = 1000000000ULL;
        for (int i = 0; i < 48; ++i) sp.starting_values.push_back(100ULL + i);

        // Case A: node 48 = s_0 + s_1 (pure target), AND all s_0..s_47 are consumed later (combined into sink targets)
        // Wait: if we just test allocate_registers on explicit order where node 48 runs FIRST while all 48 starts are live:
        FixedDag dagA;
        dagA.num_nodes = 48;
        for (int i = 0; i < 48; ++i) {
            dagA.values.push_back(100ULL + i);
            dagA.is_start.push_back(true);
            dagA.is_target.push_back(false);
            dagA.start_node_ids.push_back(i);
            dagA.pred_a.push_back(-1);
            dagA.pred_b.push_back(-1);
            dagA.op.push_back(Op::Add);
            dagA.any_defined_unit.push_back(false);
        }
        auto add_node = [&](FixedDag& d, int a, int b, Op op, bool is_t) {
            int id = d.num_nodes++;
            uint64_t val = 0;
            bool ok = eval_op(op, d.values[a], d.values[b], sp.value_limit, val);
            assert(ok);
            d.values.push_back(val);
            d.is_start.push_back(false);
            d.is_target.push_back(is_t);
            d.pred_a.push_back(a);
            d.pred_b.push_back(b);
            d.op.push_back(op);
            d.any_defined_unit.push_back(false);
            return id;
        };

        // Case A: order puts pure target t_mid = s_0 + s_1 FIRST, then 24 pairs (s_{2k} + s_{2k+1}) as targets!
        // At step 1 (t_mid), all 48 starts are STILL needed by the 24 pairs, so kills == 0 -> RegNeed(1) MUST be 49!
        FixedDag dA = dagA;
        std::vector<int> ordA;
        int t_mid = add_node(dA, 0, 1, Op::Add, true);
        ordA.push_back(t_mid);
        sp.targets = {dA.values[t_mid]};
        for (int k = 0; k < 24; ++k) {
            int pk = add_node(dA, 2 * k, 2 * k + 1, Op::Mul, true);
            ordA.push_back(pk);
            sp.targets.push_back(dA.values[pk]);
        }
        int pkA = compute_schedule_peak(dA, ordA);
        check(pkA == 49, "Case A: pure target at live=48 with kills=0 MUST need 49 regs (got " + std::to_string(pkA) + ")");
        auto resA_fixed = allocate_registers(sp, dA, ordA, 48, true);
        check(!resA_fixed.feasible && resA_fixed.peak_registers == 49, "Case A fixed order infeasible at 48");
        // Now let our scheduler reorder dA! By putting pair (s_0*s_1) or another pair first (which kills 2 starts!), peak drops to 48!
        auto resA_sched = schedule_fixed_dag(sp, dA);
        check(resA_sched.feasible && resA_sched.verified && resA_sched.peak_registers == 48,
              "Case A reordered by scheduler fits in 48 regs (got " + std::to_string(resA_sched.peak_registers) + ")");

        // Case B: at step 1, pure target t_kill = s_0 + s_1 kills s_0 (s_0 has NO other uses; s_1..s_47 all used later!)
        FixedDag dB = dagA;
        std::vector<int> ordB;
        int t_kill = add_node(dB, 0, 1, Op::Add, true);
        ordB.push_back(t_kill);
        PuzzleSpec spB = sp;
        spB.targets = {dB.values[t_kill]};
        // Use s_1..s_47 (47 values): s_1+s_2, s_3+s_4, ..., s_45+s_46, and s_47+s_47
        for (int k = 1; k < 47; k += 2) {
            int pk = add_node(dB, k, k + 1, Op::Mul, true);
            ordB.push_back(pk);
            spB.targets.push_back(dB.values[pk]);
        }
        int last47 = add_node(dB, 47, 47, Op::Mul, true);
        ordB.push_back(last47);
        spB.targets.push_back(dB.values[last47]);

        auto resB = allocate_registers(spB, dB, ordB, 48, true);
        check(resB.feasible && resB.verified && resB.peak_registers == 48,
              "Case B: overwrite-on-last-use at live=48 with kills=1 MUST fit in 48 regs (got " + std::to_string(resB.peak_registers) + ")");
        check(resB.program[0].d == resB.program[0].i,
              "Case B step 0 overwrites dying operand reg 0 in-place");

        // Case C: at step 1, non-sink u = s_0 + s_1 kills BOTH s_0 and s_1 (all other 46 starts used later!)
        FixedDag dC = dagA;
        std::vector<int> ordC;
        int u01 = add_node(dC, 0, 1, Op::Add, false);
        ordC.push_back(u01);
        PuzzleSpec spC = sp;
        spC.targets.clear();
        for (int k = 2; k < 48; k += 2) {
            int pk = add_node(dC, k, k + 1, Op::Mul, true);
            ordC.push_back(pk);
            spC.targets.push_back(dC.values[pk]);
        }
        int fin = add_node(dC, u01, u01, Op::Mul, true);
        ordC.push_back(fin);
        spC.targets.push_back(dC.values[fin]);
        auto resC = allocate_registers(spC, dC, ordC, 48, true);
        check(resC.feasible && resC.verified && resC.peak_registers == 48,
              "Case C: kills=2 non-sink at live=48 MUST fit in 48 regs");
    }
}

// ============================================================================
// Test 2: Exact Dominance Theorem & Optimality vs 2^n Exact Subset DP (200 random DAGs)
// ============================================================================
void test_dominance_theorem_vs_exact_dp() {
    std::cout << "--- Test 2: Dominance Cascade Theorem vs Exact 2^n DP (200 Random DAGs) ---\n";
    std::mt19937_64 rng(42);
    int dom_mismatch = 0;
    int sched_optimal = 0;
    int max_gap = 0;
    const int TRIALS = 200;

    for (int tc = 0; tc < TRIALS; ++tc) {
        int m = 2 + static_cast<int>(rng() % 3); // 2..4 starts
        int n = 7 + static_cast<int>(rng() % 5); // 7..11 non-start nodes
        PuzzleSpec sp;
        sp.num_registers = 48;
        sp.value_limit = 1000000000000000000ULL;

        FixedDag dag;
        dag.num_nodes = m;
        for (int i = 0; i < m; ++i) {
            uint64_t sv = 2 + i * 3 + (rng() % 5);
            sp.starting_values.push_back(sv);
            dag.values.push_back(sv);
            dag.is_start.push_back(true);
            dag.is_target.push_back(false);
            dag.start_node_ids.push_back(i);
            dag.pred_a.push_back(-1);
            dag.pred_b.push_back(-1);
            dag.op.push_back(Op::Add);
            dag.any_defined_unit.push_back(false);
        }

        for (int k = 0; k < n; ++k) {
            int cur = dag.num_nodes;
            int a = static_cast<int>(rng() % cur);
            int b = static_cast<int>(rng() % cur);
            uint64_t val = 0;
            Op op = Op::Add;
            if (dag.values[a] > dag.values[b] && (rng() % 4 == 0)) {
                op = Op::Sub;
                eval_op(op, dag.values[a], dag.values[b], sp.value_limit, val);
            } else if (!eval_op(Op::Add, dag.values[a], dag.values[b], sp.value_limit, val)) {
                op = Op::Div;
                b = a;
                eval_op(op, dag.values[a], dag.values[a], sp.value_limit, val);
            }
            dag.num_nodes++;
            dag.values.push_back(val);
            dag.is_start.push_back(false);
            dag.is_target.push_back(false);
            dag.pred_a.push_back(a);
            dag.pred_b.push_back(b);
            dag.op.push_back(op);
            dag.any_defined_unit.push_back(false);
        }
        // Mark all sinks (and 1-2 random internal nodes) as targets
        std::vector<int> outd(static_cast<size_t>(dag.num_nodes), 0);
        for (int u = m; u < dag.num_nodes; ++u) {
            outd[dag.pred_a[u]]++;
            if (dag.pred_b[u] != dag.pred_a[u]) outd[dag.pred_b[u]]++;
        }
        for (int u = m; u < dag.num_nodes; ++u) {
            if (outd[u] == 0) {
                dag.is_target[u] = true;
                sp.targets.push_back(dag.values[u]);
            }
        }
        if (sp.targets.empty()) {
            dag.is_target.back() = true;
            sp.targets.push_back(dag.values.back());
        }

        int k_exact = exact_dp_min_peak(dag, false);
        int k_dom   = exact_dp_min_peak(dag, true);
        if (k_exact != k_dom) {
            dom_mismatch++;
            std::cerr << "  DOMINANCE MISMATCH on tc=" << tc << ": exact=" << k_exact << " dom=" << k_dom << "\n";
        }

        ScheduleOptions opts;
        opts.mode = Mode::Fast;
        opts.early_stop_at_target = false;
        opts.seed = 1000 + tc;
        auto res = schedule_fixed_dag(sp, dag, opts);
        check(res.verified, "Random DAG #" + std::to_string(tc) + " verified");
        check(res.peak_registers >= k_exact, "Peak >= exact lower bound");
        if (res.peak_registers == k_exact) sched_optimal++;
        max_gap = std::max(max_gap, res.peak_registers - k_exact);
    }

    std::cout << "  Dominance theorem mismatches: " << dom_mismatch << " / " << TRIALS << "\n";
    std::cout << "  Fast scheduler exact-optimal: " << sched_optimal << " / " << TRIALS
              << " (max gap = " << max_gap << ")\n";
    check(dom_mismatch == 0, "Dominance cascade theorem matched exact DP on 200/200 DAGs!");
    check(sched_optimal == TRIALS, "Fast scheduler hit exact optimum on 200/200 small DAGs!");
}

// ============================================================================
// Test 3: Tight Synthetic 48-Register Stress Tests (Naive > 48 -> Optimal <= 48)
// ============================================================================
void test_tight_48_register_dags() {
    std::cout << "--- Test 3: Tight Synthetic 48-Register Stress DAGs ---\n";

    // Helper to add a node to FixedDag
    auto make_dag_add = [](FixedDag& d, int a, int b, Op op, bool is_t, uint64_t vlim) {
        int id = d.num_nodes++;
        uint64_t val = 0;
        bool ok = eval_op(op, d.values[a], d.values[b], vlim, val);
        assert(ok);
        d.values.push_back(val);
        d.is_start.push_back(false);
        d.is_target.push_back(is_t);
        d.pred_a.push_back(a);
        d.pred_b.push_back(b);
        d.op.push_back(op);
        d.any_defined_unit.push_back(false);
        return id;
    };

    // Helper to build a gated core + K parallel width-3 diamond clusters!
    // Structure:
    //   - `C` core values c_0..c_{C-1} combined sequentially into `gate_in` (so ALL C core values exist before gate_in)
    //   - `K` parallel clusters all hanging off `gate_in` (same BFS depth!) -> naive BFS opens all K clusters at once
    //     (live = C + 3*K), while optimal finishes 1 cluster at a time (live = C + 3..5)!
    //   - `gate_out` combines all K cluster outputs, then `fin_i = gate_out + core[i]` keeps all C core values live
    //     across ALL clusters!
    auto build_gated_clusters = [&](int C, int K, PuzzleSpec& sp, FixedDag& dag) {
        sp.starting_values = {3, 5, 7, 11};
        sp.value_limit = 1000000000000000000ULL;
        sp.num_registers = 48;
        sp.targets.clear();

        dag = FixedDag{};
        dag.num_nodes = 4;
        for (int i = 0; i < 4; ++i) {
            dag.values.push_back(sp.starting_values[i]);
            dag.is_start.push_back(true);
            dag.is_target.push_back(false);
            dag.start_node_ids.push_back(i);
            dag.pred_a.push_back(-1);
            dag.pred_b.push_back(-1);
            dag.op.push_back(Op::Add);
            dag.any_defined_unit.push_back(false);
        }

        std::vector<int> core = {0, 1, 2, 3};
        for (int k = 4; k < C; ++k) {
            int nid = make_dag_add(dag, core[k - 1], core[k % 4], Op::Add, false, sp.value_limit);
            core.push_back(nid);
        }
        // gate_in folds all C core nodes so EVERY core node must exist before any cluster starts
        int gate_in = make_dag_add(dag, core[0], core[1], Op::Add, false, sp.value_limit);
        for (int k = 2; k < C; ++k) {
            gate_in = make_dag_add(dag, gate_in, core[k], Op::Add, false, sp.value_limit);
        }

        // K parallel clusters all starting directly from gate_in (identical BFS depth!)
        std::vector<int> cl_out;
        for (int cl = 0; cl < K; ++cl) {
            int c0 = core[(cl * 3 + 0) % C];
            int c1 = core[(cl * 3 + 1) % C];
            int c2 = core[(cl * 3 + 2) % C];
            int x1 = make_dag_add(dag, gate_in, c0, Op::Add, false, sp.value_limit);
            int x2 = make_dag_add(dag, gate_in, c1, Op::Add, false, sp.value_limit);
            int x3 = make_dag_add(dag, gate_in, c2, Op::Add, false, sp.value_limit);
            int y1 = make_dag_add(dag, x1, x2, Op::Add, false, sp.value_limit);
            int y2 = make_dag_add(dag, x2, x3, Op::Add, false, sp.value_limit);
            int z1 = make_dag_add(dag, y1, y2, Op::Add, false, sp.value_limit);
            int z2 = make_dag_add(dag, z1, x1, Op::Add, true, sp.value_limit);
            cl_out.push_back(z2);
            sp.targets.push_back(dag.values[z2]);
        }

        // gate_out combines all cluster outputs; fin_i = gate_out + core[i] forces all C core nodes live across clusters
        int gate_out = make_dag_add(dag, cl_out[0], cl_out[1], Op::Add, false, sp.value_limit);
        for (int cl = 2; cl < K; ++cl) {
            gate_out = make_dag_add(dag, gate_out, cl_out[cl], Op::Add, false, sp.value_limit);
        }
        for (int k = 0; k < C; ++k) {
            int fin = make_dag_add(dag, gate_out, core[k], Op::Add, true, sp.value_limit);
            sp.targets.push_back(dag.values[fin]);
        }
    };

    // Test 3a: C=36 core + K=6 parallel clusters -> naive BFS peak >= 54, optimal <= 44!
    {
        PuzzleSpec sp;
        FixedDag dag;
        build_gated_clusters(36, 6, sp, dag);

        ScheduleOptions opts;
        opts.mode = Mode::Fast;
        opts.early_stop_at_target = false;
        auto res = schedule_fixed_dag(sp, dag, opts);
        std::cout << "  Test 3a (36-core + 6 gated clusters): baseline BFS peak=" << res.baseline_peak_registers
                  << " -> scheduled peak=" << res.peak_registers
                  << " (" << std::fixed << std::setprecision(2) << res.elapsed_ms << " ms)\n";
        check(res.baseline_peak_registers >= 54, "Test 3a naive BFS peak >= 54 (got " + std::to_string(res.baseline_peak_registers) + ")");
        check(res.feasible && res.verified && res.peak_registers <= 44,
              "Test 3a compacted peak <= 44 and verified (got " + std::to_string(res.peak_registers) + ")");
    }

    // Test 3b: Razor-Thin Exact 48-Register Boundary (C=42 core + K=5 clusters -> naive BFS >= 57, optimal == 48!)
    {
        PuzzleSpec sp;
        FixedDag dag;
        build_gated_clusters(42, 5, sp, dag);

        ScheduleOptions opts;
        opts.mode = Mode::Fast;
        opts.early_stop_at_target = false;
        auto res = schedule_fixed_dag(sp, dag, opts);
        std::cout << "  Test 3b (Razor-thin 48-reg boundary): baseline BFS peak=" << res.baseline_peak_registers
                  << " -> scheduled peak=" << res.peak_registers
                  << " (" << std::fixed << std::setprecision(2) << res.elapsed_ms << " ms)\n";
        check(res.baseline_peak_registers >= 56, "Test 3b naive BFS peak >= 56 (got " + std::to_string(res.baseline_peak_registers) + ")");
        check(res.feasible && res.verified && res.peak_registers <= 48,
              "Test 3b compacted to <= 48 regs and verified (got " + std::to_string(res.peak_registers) + ")");
    }

    // ------------------------------------------------------------------------
    // Test 3c: Cross-Recipe Rescue!
    // Fixed original program PROVABLY requires >= 50 live registers,
    // while cross-recipe discovery on the SAME value set V rescues it to <= 48 at 0 extra cost!
    // Construction:
    //   - 45 core values c_0..c_44 + 3 early sums e1=c_0+c_1, e2=c_2+c_3, e3=c_4+c_5.
    //   - gate_in folds c_0..c_44 AND e1, e2, e3 (so ALL 48 values exist before gate_in!).
    //   - After gate_in, a 2-reg diamond produces gate_out (so c_0..c_44 + e1,e2,e3 + diamond = 50 regs!).
    //   - Late targets:
    //       fin_i = gate_out + c_i (for i=0..44)
    //       t1 = gate_out + e1  == (gate_out + c_0) + c_1 == fin_0 + c_1  (CROSS-RECIPE!)
    //       t2 = gate_out + e2  == (gate_out + c_2) + c_3 == fin_2 + c_3  (CROSS-RECIPE!)
    //       t3 = gate_out + e3  == (gate_out + c_4) + c_5 == fin_4 + c_5  (CROSS-RECIPE!)
    //   - Under fixed DAG: e1, e2, e3 MUST remain live across gate_in -> diamond -> gate_out => peak == 50!
    //   - Under cross-recipes: t1,t2,t3 use fin_0+c_1, fin_2+c_3, fin_4+c_5, so e1,e2,e3 DIE at gate_in => peak <= 47!
    // ------------------------------------------------------------------------
    {
        PuzzleSpec sp;
        sp.starting_values = {10007};
        sp.value_limit = 1000000000000000000ULL;
        sp.num_registers = 48;

        FixedDag dag;
        dag.num_nodes = 1;
        dag.values.push_back(10007);
        dag.is_start.push_back(true);
        dag.is_target.push_back(false);
        dag.start_node_ids.push_back(0);
        dag.pred_a.push_back(-1);
        dag.pred_b.push_back(-1);
        dag.op.push_back(Op::Add);
        dag.any_defined_unit.push_back(false);

        // Build 45 strictly super-increasing core values: 10007 * 2^k (zero value collisions!)
        std::vector<int> core = {0};
        for (int k = 1; k < 45; ++k) {
            int nid = make_dag_add(dag, core[k - 1], core[k - 1], Op::Add, false, sp.value_limit);
            core.push_back(nid);
        }
        int e1 = make_dag_add(dag, core[0], core[1], Op::Add, true, sp.value_limit);
        int e2 = make_dag_add(dag, core[2], core[3], Op::Add, true, sp.value_limit);
        int e3 = make_dag_add(dag, core[4], core[5], Op::Add, true, sp.value_limit);
        sp.targets.push_back(dag.values[e1]);
        sp.targets.push_back(dag.values[e2]);
        sp.targets.push_back(dag.values[e3]);

        // gate_in depends on all 45 core nodes AND e1, e2, e3 (start from core[10]+e1 so no power-of-2 collision!)
        int gate_in = make_dag_add(dag, core[10], e1, Op::Add, false, sp.value_limit);
        gate_in = make_dag_add(dag, gate_in, e2, Op::Add, false, sp.value_limit);
        gate_in = make_dag_add(dag, gate_in, e3, Op::Add, false, sp.value_limit);
        for (int k = 0; k < 45; ++k) {
            if (k == 10) continue;
            gate_in = make_dag_add(dag, gate_in, core[k], Op::Add, false, sp.value_limit);
        }
        // Small 2-reg diamond after gate_in: d1 = gate_in + core[6], d2 = gate_in + core[7], gate_out = d1 + d2
        // Peak at d2: 45 core + (e1,e2,e3) + gate_in + d1 = 50 live!
        int d1 = make_dag_add(dag, gate_in, core[6], Op::Add, false, sp.value_limit);
        int d2 = make_dag_add(dag, gate_in, core[7], Op::Add, false, sp.value_limit);
        int gate_out = make_dag_add(dag, d1, d2, Op::Add, false, sp.value_limit);

        // Late targets: fin_i = gate_out + core[i] (for i=0..44)
        for (int k = 0; k < 45; ++k) {
            int fin = make_dag_add(dag, gate_out, core[k], Op::Add, true, sp.value_limit);
            sp.targets.push_back(dag.values[fin]);
        }
        // Original recipes for t1, t2, t3 use e1, e2, e3 (forcing e1, e2, e3 live across gate_in -> d1, d2 -> gate_out!)
        // Cross-recipes: t1 == fin_0 + core[1], t2 == fin_2 + core[3], t3 == fin_4 + core[5]!
        int t1 = make_dag_add(dag, gate_out, e1, Op::Add, true, sp.value_limit);
        int t2 = make_dag_add(dag, gate_out, e2, Op::Add, true, sp.value_limit);
        int t3 = make_dag_add(dag, gate_out, e3, Op::Add, true, sp.value_limit);
        sp.targets.push_back(dag.values[t1]);
        sp.targets.push_back(dag.values[t2]);
        sp.targets.push_back(dag.values[t3]);

        std::vector<int> orig_ord;
        for (int u = 1; u < dag.num_nodes; ++u) orig_ord.push_back(u);
        auto orig_alloc = allocate_registers(sp, dag, orig_ord, 64, true, false);
        assert(orig_alloc.valid_program && orig_alloc.verified);

        ScheduleOptions opts_no_cr;
        opts_no_cr.mode = Mode::Fast;
        opts_no_cr.allow_cross_recipes = false;
        opts_no_cr.target_registers = 48;
        opts_no_cr.early_stop_at_target = false;
        auto res_no_cr = compact_program(sp, orig_alloc.program, opts_no_cr);

        ScheduleOptions opts_cr;
        opts_cr.mode = Mode::Thorough;
        opts_cr.allow_cross_recipes = true;
        opts_cr.target_registers = 48;
        opts_cr.early_stop_at_target = true;
        auto res_cr = compact_program(sp, orig_alloc.program, opts_cr);

        std::cout << "  Test 3c (Cross-Recipe Rescue): fixed-DAG peak=" << res_no_cr.peak_registers
                  << " -> cross-recipe peak=" << res_cr.peak_registers
                  << " (instr: " << orig_alloc.num_instructions << " -> " << res_cr.num_instructions
                  << ", " << std::fixed << std::setprecision(2) << res_cr.elapsed_ms << " ms)\n";
        check(res_no_cr.peak_registers >= 50, "Test 3c fixed DAG peak >= 50 (got " + std::to_string(res_no_cr.peak_registers) + ")");
        check(res_cr.feasible && res_cr.verified && res_cr.peak_registers <= 48 &&
              res_cr.num_instructions <= orig_alloc.num_instructions,
              "Test 3c cross-recipe rescued to <= 48 regs at 0 extra cost and verified!");
    }

    // ------------------------------------------------------------------------
    // Test 3d: Zero-Dependency Unit `1 = reg[0]/reg[0]` + Cross-Recipe Rescue!
    // ------------------------------------------------------------------------
    {
        PuzzleSpec sp;
        sp.starting_values = {7, 13};
        sp.value_limit = 1000000000000000000ULL;
        sp.num_registers = 48;

        FixedDag dagU;
        dagU.num_nodes = 2;
        for (int i = 0; i < 2; ++i) {
            dagU.values.push_back(sp.starting_values[i]);
            dagU.is_start.push_back(true);
            dagU.is_target.push_back(false);
            dagU.start_node_ids.push_back(i);
            dagU.pred_a.push_back(-1);
            dagU.pred_b.push_back(-1);
            dagU.op.push_back(Op::Add);
            dagU.any_defined_unit.push_back(false);
        }
        int u_one = make_dag_add(dagU, 0, 0, Op::Div, false, sp.value_limit);
        int uc0 = make_dag_add(dagU, 0, 1, Op::Add, false, sp.value_limit);
        int uc1 = make_dag_add(dagU, 1, uc0, Op::Add, false, sp.value_limit);
        std::vector<int> uc = {uc0, uc1};
        for (int k = 2; k < 47; ++k) {
            int nid = make_dag_add(dagU, uc[k - 1], uc[k - 2], Op::Add, false, sp.value_limit);
            uc.push_back(nid);
        }
        int g = make_dag_add(dagU, uc[46], uc[45], Op::Add, false, sp.value_limit);
        for (int k = 0; k < 47; ++k) {
            int fk = make_dag_add(dagU, g, uc[k], Op::Add, true, sp.value_limit);
            sp.targets.push_back(dagU.values[fk]);
        }
        int f_one = make_dag_add(dagU, g, u_one, Op::Add, true, sp.value_limit);
        sp.targets.push_back(dagU.values[f_one]);

        std::vector<int> u_ord;
        for (int u = 2; u < dagU.num_nodes; ++u) u_ord.push_back(u);
        auto u_alloc = allocate_registers(sp, dagU, u_ord, 64, true, false);
        assert(u_alloc.valid_program && u_alloc.verified);

        ScheduleOptions o_off;
        o_off.mode = Mode::Fast;
        o_off.allow_cross_recipes = false;
        o_off.target_registers = 48;
        auto r_off = compact_program(sp, u_alloc.program, o_off);

        ScheduleOptions o_on;
        o_on.mode = Mode::Fast;
        o_on.allow_cross_recipes = true;
        o_on.target_registers = 48;
        auto r_on = compact_program(sp, u_alloc.program, o_on);

        std::cout << "  Test 3d (Zero-dep 1=r0/r0 + Cross-Recipe Rescue): fixed peak=" << r_off.peak_registers
                  << " -> rescued peak=" << r_on.peak_registers
                  << " (" << std::fixed << std::setprecision(2) << r_on.elapsed_ms << " ms)\n";
        check(r_off.peak_registers == 49, "Test 3d fixed DAG peak == 49 (got " + std::to_string(r_off.peak_registers) + ")");
        check(r_on.feasible && r_on.verified && r_on.peak_registers <= 48 &&
              r_on.num_instructions <= u_alloc.num_instructions,
              "Test 3d rescued to <= 48 regs at 0 extra instructions!");
    }

    // ------------------------------------------------------------------------
    // Test 3e: Cheap Recomputation Fallback (+1 instruction rescues provably 49-reg DAG to 48!)
    // Use the same 47-core + gate structure, where `u_one` is used BOTH BEFORE `g` (early target
    // `e_t = uc[0] + u_one`? Wait: if `u_one` is needed early AND late, AND `u_one = 1` is recomputable via reg[0]/reg[0]!)
    // Better: use `s_0` or a value `v = s_0 + s_1` used EARLY by `early_t = v + s_0` (which is needed before core[46]!)
    // Wait: even simpler: make `one` a value `v = 1` that is ALSO needed to build `uc[0]` (early!) AND `g + 1` (late!)!
    // Then `1` MUST exist before `uc[0]` AND after `g` -> in ANY 0-extra-cost schedule, `1` spans `g`,
    // forcing `peak = 49`! With `max_recomputations = 1`, `1` dies after `uc[0]` and is recomputed as `reg[0]/reg[0]`
    // after `fin_0..fin_2` -> `peak = 48` with `+1` instruction!
    // ------------------------------------------------------------------------
    {
        PuzzleSpec sp;
        sp.starting_values = {7, 13};
        sp.value_limit = 1000000000000000000ULL;
        sp.num_registers = 48;

        FixedDag dagR;
        dagR.num_nodes = 2;
        for (int i = 0; i < 2; ++i) {
            dagR.values.push_back(sp.starting_values[i]);
            dagR.is_start.push_back(true);
            dagR.is_target.push_back(false);
            dagR.start_node_ids.push_back(i);
            dagR.pred_a.push_back(-1);
            dagR.pred_b.push_back(-1);
            dagR.op.push_back(Op::Add);
            dagR.any_defined_unit.push_back(false);
        }
        int u_one = make_dag_add(dagR, 0, 0, Op::Div, false, sp.value_limit); // 1
        int uc0 = make_dag_add(dagR, 1, u_one, Op::Add, false, sp.value_limit); // 14 (uses u_one EARLY!)
        int uc1 = make_dag_add(dagR, 0, uc0, Op::Add, false, sp.value_limit);   // 21
        std::vector<int> uc = {uc0, uc1};
        for (int k = 2; k < 47; ++k) {
            int nid = make_dag_add(dagR, uc[k - 1], uc[k - 2], Op::Add, false, sp.value_limit);
            uc.push_back(nid);
        }
        int g = make_dag_add(dagR, uc[46], uc[45], Op::Add, false, sp.value_limit);
        for (int k = 0; k < 47; ++k) {
            int fk = make_dag_add(dagR, g, uc[k], Op::Add, true, sp.value_limit);
            sp.targets.push_back(dagR.values[fk]);
        }
        // Uses u_one LATE too!
        int f_late = make_dag_add(dagR, g, u_one, Op::Add, true, sp.value_limit);
        sp.targets.push_back(dagR.values[f_late]);

        ScheduleOptions o0;
        o0.mode = Mode::Fast;
        o0.target_registers = 48;
        o0.max_recomputations = 0;
        auto r0 = schedule_fixed_dag(sp, dagR, o0);

        ScheduleOptions o1;
        o1.mode = Mode::Fast;
        o1.target_registers = 48;
        o1.max_recomputations = 1;
        auto r1 = schedule_fixed_dag(sp, dagR, o1);

        std::cout << "  Test 3e (Cheap Recomputation Rescue): 0-recomp peak=" << r0.peak_registers
                  << " -> 1-recomp peak=" << r1.peak_registers
                  << " (recomps=" << r1.num_recomputations
                  << ", instr: " << r0.num_instructions << " -> " << r1.num_instructions
                  << ", " << std::fixed << std::setprecision(2) << r1.elapsed_ms << " ms)\n";
        check(!r0.feasible && r0.peak_registers == 49, "Test 3e provably needs 49 regs at 0 recomp");
        check(r1.feasible && r1.verified && r1.peak_registers == 48 && r1.num_recomputations == 1,
              "Test 3e rescued to 48 regs with +1 cheap recomputation and verified!");
    }
}

// ============================================================================
// Test 4: Frontier-Scale Speed & Reduction Benchmark (50 DAGs, N=100..180)
// ============================================================================
void test_frontier_speed_benchmark() {
    std::cout << "--- Test 4: Frontier-Scale Speed Benchmark (50 DAGs, N=100..180, 32 targets) ---\n";
    std::mt19937_64 rng(2026);
    double sum_fast_ms = 0.0, max_fast_ms = 0.0;
    double sum_probe_ms = 0.0;
    int sum_base = 0, sum_fast = 0, feasible_fast = 0, verified_all = 0;
    const int COUNT = 50;

    for (int tc = 0; tc < COUNT; ++tc) {
        PuzzleSpec sp;
        sp.starting_values = {3 + (rng() % 20), 25 + (rng() % 30), 60 + (rng() % 40), 110 + (rng() % 50)};
        sp.value_limit = 1000000000000000000ULL;
        sp.num_registers = 48;

        int N = 100 + static_cast<int>(rng() % 81); // 100..180
        std::vector<uint64_t> vals = sp.starting_values;
        std::set<uint64_t> seen(vals.begin(), vals.end());

        // Generate structured multi-cluster arithmetic DAG resembling Santa 2026 frontier programs
        for (int k = 4; k < N; ++k) {
            bool added = false;
            for (int tries = 0; tries < 50; ++tries) {
                int a, b;
                if (k < 40) {
                    a = static_cast<int>(rng() % vals.size());
                    b = static_cast<int>(rng() % vals.size());
                } else {
                    // Mix recent local cluster values + earlier hub values
                    int win = std::min(static_cast<int>(vals.size()), 18);
                    a = (rng() % 3 == 0) ? static_cast<int>(rng() % std::min<size_t>(vals.size(), 35))
                                         : static_cast<int>(vals.size() - 1 - (rng() % win));
                    b = static_cast<int>(vals.size() - 1 - (rng() % win));
                }
                Op op = static_cast<Op>(rng() % 3); // +, -, *
                uint64_t out = 0;
                if (eval_op(op, vals[a], vals[b], sp.value_limit, out) && !seen.count(out)) {
                    vals.push_back(out);
                    seen.insert(out);
                    added = true;
                    break;
                }
            }
            if (!added) break;
        }
        // Pick last 32 values as targets
        int t_start = std::max(4, static_cast<int>(vals.size()) - 32);
        for (int i = t_start; i < static_cast<int>(vals.size()); ++i) {
            sp.targets.push_back(vals[i]);
        }

        ScheduleOptions o_fast;
        o_fast.mode = Mode::Fast;
        o_fast.early_stop_at_target = false;
        o_fast.seed = 9000 + tc;
        auto rf = schedule_value_set(sp, vals, o_fast);

        auto rp = try_schedule_48(sp, vals, 0, 9000 + tc);

        sum_base += rf.baseline_peak_registers;
        sum_fast += rf.peak_registers;
        sum_fast_ms += rf.elapsed_ms;
        max_fast_ms = std::max(max_fast_ms, rf.elapsed_ms);
        sum_probe_ms += rp.elapsed_ms;
        if (rf.feasible) feasible_fast++;
        if (rf.verified && rp.verified) verified_all++;
    }

    std::cout << "  50 frontier-scale value sets:\n"
              << "    Mean baseline peak: " << std::fixed << std::setprecision(2) << (sum_base / double(COUNT))
              << " -> Mean compacted peak: " << (sum_fast / double(COUNT)) << "\n"
              << "    Feasible <= 48:     " << feasible_fast << " / " << COUNT << "\n"
              << "    Verified:           " << verified_all << " / " << COUNT << "\n"
              << "    Fast mode mean ms:  " << (sum_fast_ms / COUNT) << " ms (max " << max_fast_ms << " ms)\n"
              << "    try_schedule_48 ms: " << (sum_probe_ms / COUNT) << " ms\n";
    check(verified_all == COUNT, "All 50 frontier-scale schedules strictly verified");
    check((sum_probe_ms / COUNT) < 10.0, "try_schedule_48 mean runtime < 10 ms/puzzle");
}

} // namespace

int main() {
    test_semantics_and_overwrite_edge_cases();
    test_dominance_theorem_vs_exact_dp();
    test_tight_48_register_dags();
    test_frontier_speed_benchmark();

    std::cout << "\n========================================\n"
              << "SUMMARY: " << g_pass << " passed, " << g_fail << " failed\n"
              << "========================================\n";
    return g_fail == 0 ? 0 : 1;
}
