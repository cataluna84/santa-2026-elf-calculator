#include "sos_drag_sched.hpp"

#include <algorithm>
#include <cassert>
#include <iostream>
#include <numeric>
#include <vector>

using namespace reg_sched;
using namespace sos_drag;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

// Test 1: Exact SOS-DP window solver vs brute-force enumeration of ALL valid topological orders
static void test_sos_dp_exactness_vs_bruteforce() {
    std::cout << "[Test 1] Exact SOS-DP vs brute-force on 25 random DAG windows (w=6..8)... ";
    sos_drag::detail::Rng rng(1234567ULL);

    for (int tc = 0; tc < 25; ++tc) {
        const int n_starts = 2 + rng.below(3);
        const int n_pre = 2 + rng.below(4);
        const int w = 6 + rng.below(3); // 6..8
        const int n_suf = 2 + rng.below(4);
        const int M = n_pre + w + n_suf;
        const int N = n_starts + M;

        FixedDag dag;
        dag.num_nodes = N;
        dag.values.resize(N);
        dag.is_start.assign(N, false);
        dag.is_target.assign(N, false);
        dag.pred_a.assign(N, -1);
        dag.pred_b.assign(N, -1);
        dag.op.assign(N, Op::Add);
        dag.any_defined_unit.assign(N, false);

        for (int s = 0; s < n_starts; ++s) {
            dag.is_start[s] = true;
            dag.values[s] = static_cast<uint64_t>(s + 2);
            dag.start_node_ids.push_back(s);
        }
        for (int u = n_starts; u < N; ++u) {
            int a = rng.below(u);
            int b = rng.below(u);
            if (rng.below(5) == 0) b = a; // self-op edge case
            dag.pred_a[u] = a;
            dag.pred_b[u] = b;
            dag.op[u] = Op::Add;
            dag.values[u] = dag.values[a] + dag.values[b];
        }
        // Mark last few nodes as targets so all active
        for (int u = n_starts; u < N; ++u) dag.is_target[u] = true;

        auto cd = sos_drag::detail::build_compact_dag(dag, false);
        std::vector<int> ord(M);
        for (int i = 0; i < M; ++i) ord[i] = n_starts + i;

        sos_drag::detail::WeightTable wt;
        wt.init(48);
        wt.base_r = 1; // Exercise exponential weighting even on small register counts!
        for (int r = 0; r < 64; ++r) {
            int d = std::max(0, r - 1);
            wt.w[r] = (d <= 25) ? (static_cast<u128>(1) << (4 * d)) : (static_cast<u128>(1) << 100);
        }

        sos_drag::detail::EvalScratch scratch;
        auto ev0 = scratch.eval_full(cd, ord, wt);

        // Brute-force all valid permutations of window [n_pre, n_pre + w)
        int bf_best_pk = 999999;
        u128 bf_best_sc = ~static_cast<u128>(0);
        std::vector<int> perm(w);
        std::iota(perm.begin(), perm.end(), 0);
        std::vector<int> test_ord = ord;
        do {
            for (int i = 0; i < w; ++i) test_ord[n_pre + i] = ord[n_pre + perm[i]];
            // Check topo validity inside window
            bool valid = true;
            int pos_in_w[16];
            for (int i = 0; i < w; ++i) pos_in_w[perm[i]] = i;
            for (int i = 0; i < w && valid; ++i) {
                int u = ord[n_pre + i];
                int a = cd.pred_a[u], b = cd.pred_b[u];
                if (a >= n_starts + n_pre && a < n_starts + n_pre + w) {
                    if (pos_in_w[a - (n_starts + n_pre)] > pos_in_w[i]) valid = false;
                }
                if (b >= n_starts + n_pre && b < n_starts + n_pre + w) {
                    if (pos_in_w[b - (n_starts + n_pre)] > pos_in_w[i]) valid = false;
                }
            }
            if (!valid) continue;
            auto ev = scratch.eval_full(cd, test_ord, wt);
            int wpk = 0;
            u128 wsc = 0;
            for (int i = 0; i < w; ++i) {
                wpk = std::max(wpk, ev.live_step[n_pre + i]);
                wsc += wt[ev.live_step[n_pre + i]];
            }
            if (sos_drag::detail::lex_better(wpk, wsc, bf_best_pk, bf_best_sc)) {
                bf_best_pk = wpk;
                bf_best_sc = wsc;
            }
        } while (std::next_permutation(perm.begin(), perm.end()));

        // Run our O(w * 2^w) SOS-DP window solver
        sos_drag::detail::SosDpWorkspace dp;
        std::vector<int> dp_ord = ord;
        sos_drag::detail::solve_exact_window_sos_dp(cd, dp_ord, n_pre, w, wt, dp, ev0.live_step);

        auto ev_dp = scratch.eval_full(cd, dp_ord, wt);
        int dp_pk = 0;
        u128 dp_sc = 0;
        for (int i = 0; i < w; ++i) {
            dp_pk = std::max(dp_pk, ev_dp.live_step[n_pre + i]);
            dp_sc += wt[ev_dp.live_step[n_pre + i]];
        }
        check(dp_pk == bf_best_pk && dp_sc == bf_best_sc, "SOS-DP mismatch vs brute-force!");
    }
    std::cout << "OK\n";
}

// Test 2: Duplicate starting values + exact backward liveness match
static void test_duplicate_starting_values() {
    std::cout << "[Test 2] Duplicate starting values & exact backward liveness... ";
    PuzzleSpec spec;
    spec.starting_values = {7, 7, 7, 13, 13};
    spec.targets = {20, 27, 40, 140};
    spec.num_registers = 48;

    // Program using duplicate starting registers
    std::vector<Instruction> prog = {
        {Op::Add, 0, 3, 5}, // 7 + 13 = 20
        {Op::Add, 1, 5, 6}, // 7 + 20 = 27
        {Op::Add, 5, 5, 7}, // 20 + 20 = 40
        {Op::Mul, 2, 5, 8}, // 7 * 20 = 140
    };
    auto vr0 = verify_program(spec, prog, 48, true);
    check(vr0.ok, "initial dup-start program valid");

    Options opts;
    opts.time_budget_ms = 200.0;
    opts.sa_iters_per_round = 500;
    auto cr = compact_program(spec, prog, opts);
    check(cr.feasible && cr.verified, "compacted dup-start program feasible & verified");
    check(cr.final_peak <= 3, "compacted dup-start peak <= 3 (duplicate regs freed)");
    int bw = sos_drag::detail::compute_exact_backward_peak_live(cr.program);
    check(bw == cr.final_peak, "exact backward peak matches final_peak");
    std::cout << "OK (peak " << cr.orig_peak << "->" << cr.final_peak << ")\n";
}

// Test 3: Irreducible peak == 48 boundary test (minimum possible peak is EXACTLY 48, naive is 51)
static void test_peak_48_boundary() {
    std::cout << "[Test 3] Irreducible peak == 48 boundary compaction (naive >= 50 -> exact 48)... ";
    PuzzleSpec spec;
    spec.starting_values = {2, 3};
    spec.num_registers = 48;

    // Build 47 values v[0..46] that ALL must be simultaneously alive before ANY of them can die:
    // Make v[k] feed two sinks: first sink reads v[46] + v[0], second reads v[45] + v[1], etc.,
    // AND make every v[k] (0..45) needed by a chain rooted at v[46] so v[0..46] are all alive when v[46] is born!
    // When v[46] is computed from v[45] + start0 (which doesn't kill v[45] because v[45] is needed by the reduction),
    // live_before = 47 (start0 + v[0..45]), kills = 0 => reg_need = 48!
    // Then add 4 independent extra nodes interleaved BEFORE the reduction so naive order hits peak >= 51!
    FixedDag dag;
    dag.num_nodes = 2;
    dag.values = {2, 3};
    dag.is_start = {true, true};
    dag.is_target = {false, false};
    dag.pred_a = {-1, -1};
    dag.pred_b = {-1, -1};
    dag.op = {Op::Add, Op::Add};
    dag.any_defined_unit = {false, false};
    dag.start_node_ids = {0, 1};

    auto add_node = [&](int a, int b, Op op, bool is_t) -> int {
        int id = dag.num_nodes++;
        uint64_t out = 0;
        bool ok = eval_op(op, dag.values[a], dag.values[b], spec.value_limit, out);
        check(ok, "valid synthetic op");
        dag.values.push_back(out);
        dag.is_start.push_back(false);
        dag.is_target.push_back(is_t);
        dag.pred_a.push_back(a);
        dag.pred_b.push_back(b);
        dag.op.push_back(op);
        dag.any_defined_unit.push_back(false);
        if (is_t) spec.targets.push_back(out);
        return id;
    };

    // v[0..45]: 46 values derived sequentially from start0 (2), each ALSO used after v[45] is born!
    std::vector<int> v;
    int prev = add_node(0, 1, Op::Add, false); // 5 (start1 dies here if we don't reuse start1 in extras!)
    v.push_back(prev);
    for (int k = 1; k < 46; ++k) {
        int nxt = add_node(prev, 0, Op::Add, false); // kills=0 because prev is used in reverse reduction!
        v.push_back(nxt);
        prev = nxt;
    }
    // Wait: at v[45] (k=45), start0 + v[0..44] = 46 live, v[45] needs +1 -> 47. Add v[46] -> 48!
    int v46 = add_node(prev, 0, Op::Add, false); // live_before = 47 (start0 + v[0..45]), kills=0 => reg_need = 48!
    v.push_back(v46); // 47 nodes in v[0..46]
    // Independent extra branch using start1 (3)
    int e1 = add_node(1, 1, Op::Mul, false);
    int e2 = add_node(e1, 1, Op::Add, false);
    int e3 = add_node(e2, 1, Op::Add, false);
    int e4 = add_node(e3, e1, Op::Add, true);
    (void)e4;
    // Reverse reduction starting from v[46] down to v[0] so v[0..45] CANNOT die until v[46] is computed!
    // Also read start0 in the final step so start0 stays live across v[46]!
    int acc = v[46];
    for (int k = 45; k >= 0; --k) {
        acc = add_node(acc, v[k], Op::Add, false);
    }
    int fin = add_node(acc, 0, Op::Add, true);
    (void)fin;

    // Naive order: v[0..46], then e1..e4 (holding start1 + e1 + e2 + e3 across v!), then reverse reduction!
    std::vector<int> naive_ord;
    for (int u = 2; u < dag.num_nodes; ++u) naive_ord.push_back(u);

    Options opts;
    opts.target_registers = 48;
    opts.window_width = 14;
    opts.time_budget_ms = 1000.0;
    opts.enable_stage_c_recipes = false;
    opts.enable_stage_c_regroup = false;
    auto cr = compact_fixed_dag(spec, dag, &naive_ord, opts);
    check(cr.orig_peak >= 50, "naive order genuinely exceeded 48 regs");
    check(cr.feasible && cr.verified && cr.final_peak == 48, "irreducible peak == 48 boundary packed to exact 48");
    std::cout << "OK (peak " << cr.orig_peak << "->" << cr.final_peak << ", len=" << cr.final_len << ")\n";
}

// Test 4: cnt >= 1024 adversarial large-DAG test
static void test_large_dag_ge_1024() {
    std::cout << "[Test 4] Large DAG adversarial test (M = 1200 >= 1024)... ";
    PuzzleSpec spec;
    spec.starting_values = {2, 3, 5};
    spec.num_registers = 48;

    FixedDag dag;
    dag.num_nodes = 3;
    dag.values = {2, 3, 5};
    dag.is_start = {true, true, true};
    dag.is_target = {false, false, false};
    dag.pred_a = {-1, -1, -1};
    dag.pred_b = {-1, -1, -1};
    dag.op = {Op::Add, Op::Add, Op::Add};
    dag.any_defined_unit = {false, false, false};
    dag.start_node_ids = {0, 1, 2};

    int cur = 0;
    for (int k = 0; k < 1200; ++k) {
        int a = (k == 0) ? 0 : cur;
        int b = (k % 3 == 0) ? 1 : ((k % 3 == 1) ? 2 : 0);
        uint64_t val = dag.values[a] + dag.values[b];
        int id = dag.num_nodes++;
        dag.values.push_back(val);
        dag.is_start.push_back(false);
        bool is_t = (k % 200 == 199);
        dag.is_target.push_back(is_t);
        dag.pred_a.push_back(a);
        dag.pred_b.push_back(b);
        dag.op.push_back(Op::Add);
        dag.any_defined_unit.push_back(false);
        if (is_t) spec.targets.push_back(val);
        cur = id;
    }

    Options opts;
    opts.window_width = 12;
    opts.dp_max_passes = 4;
    opts.alt_rounds = 1;
    opts.sa_iters_per_round = 1000;
    opts.enable_stage_c_recipes = false;
    opts.enable_stage_c_regroup = false;
    opts.time_budget_ms = 500.0;

    auto cr = compact_fixed_dag(spec, dag, nullptr, opts);
    check(cr.feasible && cr.verified && cr.final_len == 1200, "1200-node DAG verified cleanly");
    std::cout << "OK (len=" << cr.final_len << ", peak=" << cr.final_peak << ", " << cr.elapsed_ms << "ms)\n";
}

// Test 5: Stage C Associative chain regrouping (-1 op & peak reduction)
static void test_associative_regrouping() {
    std::cout << "[Test 5] Stage C associative +/- chain regrouping... ";
    PuzzleSpec spec;
    spec.starting_values = {10, 20, 30};
    spec.targets = {50, 60};
    spec.num_registers = 48;
    // Program computes:
    //   r3 = 10 + 30 = 40 (single-use non-target)
    //   r4 = 40 + 20 = 60 (target 60)
    //   r5 = 20 + 30 = 50 (target 50)
    // Notice (10+30)+20 == 10+(20+30) == 10+50! Regrouping discovers 50 already exists -> drops 40 -> 2 ops instead of 3!
    std::vector<Instruction> prog = {
        {Op::Add, 0, 2, 3}, // 40
        {Op::Add, 3, 1, 4}, // 60
        {Op::Add, 1, 2, 5}, // 50
    };
    Options opts;
    opts.enable_stage_c_recipes = false; // test pure associative regrouping!
    opts.enable_stage_c_regroup = true;
    opts.stage_c_rounds = 80;
    opts.alt_rounds = 1;
    opts.sa_iters_per_round = 200;
    opts.time_budget_ms = 500.0;

    auto cr = compact_program(spec, prog, opts);
    check(cr.feasible && cr.verified, "regrouped program valid");
    check(cr.final_len == 2, "regrouping eliminated redundant intermediate (3 -> 2 ops)!");
    std::cout << "OK (len " << cr.orig_len << "->" << cr.final_len << ")\n";
}

// Test 6: Stage C3 forced bounded 1-node recomputation (irreducible peak 6 -> 5 via 1 recomputation!)
static void test_bounded_recomputation() {
    std::cout << "[Test 6] Stage C3 forced 1-node recomputation (irreducible peak 6 -> 5 on 5-reg cap)... ";
    // On a 5-register machine:
    // Start0=2, Start1=3. Compute one = 2/2 = 1.
    // Phase 1 (early): use `one` + `Start1` -> t_early (kills Start1).
    // Bottleneck: build v0, v1, v2, v3 (4 nodes) sequentially using Start0, reduced in reverse order starting from v3!
    //   When v3 is born: Start0 + v0 + v1 + v2 = 4 live, kills=0 => reg_need = 5 (exact 5-reg capacity!).
    //   If `one` is ALSO live across this bottleneck (because Phase 2 after reduction reads `one`),
    //   then live_before = 5 (`one` + Start0 + v0..v2), kills=0 => irreducible 0-recomp peak = 6!
    //   Cloning `one` via zero-dep `r/r` after the bottleneck drops peak from 6 -> 5 with recomps_used == 1!
    PuzzleSpec spec;
    spec.starting_values = {2, 3};
    spec.num_registers = 5;

    FixedDag dag;
    dag.num_nodes = 2;
    dag.values = {2, 3};
    dag.is_start = {true, true};
    dag.is_target = {false, false};
    dag.pred_a = {-1, -1};
    dag.pred_b = {-1, -1};
    dag.op = {Op::Add, Op::Add};
    dag.any_defined_unit = {false, false};
    dag.start_node_ids = {0, 1};

    auto add_node = [&](int a, int b, Op op, bool is_t) -> int {
        int id = dag.num_nodes++;
        uint64_t out = 0;
        eval_op(op, dag.values[a], dag.values[b], spec.value_limit, out);
        dag.values.push_back(out);
        dag.is_start.push_back(false);
        dag.is_target.push_back(is_t);
        dag.pred_a.push_back(a);
        dag.pred_b.push_back(b);
        dag.op.push_back(op);
        dag.any_defined_unit.push_back(false);
        if (is_t) spec.targets.push_back(out);
        return id;
    };

    int one = add_node(0, 0, Op::Div, false); // 1
    // Early bottleneck uses Start1 + one + creates v0..v3? Make BOTH an early 5-reg phase AND a late 5-reg phase?
    // Even simpler: v0 depends on (one + Start1), and v3 is reduced with v2, v1, v0, AND then fin = acc + one!
    // Wait: at v3 birth: {one, Start0, v0, v1, v2} = 5 live, kills=0 => reg_need = 6!
    // Neither pushing `one` later (v0 depends on `one`) nor pulling `fin` earlier (`fin` depends on `acc` which depends on v3) is possible!
    // So 0-recomp minimum peak is PROVABLY 6, and 1-recomp of `one` drops peak to PROVABLY 5!
    int v0 = add_node(one, 1, Op::Add, false); // 4 (kills Start1)
    int v1 = add_node(v0, 0, Op::Add, false);  // 6
    int v2 = add_node(v1, 0, Op::Add, false);  // 8
    int v3 = add_node(v2, 0, Op::Add, false);  // 10 (needs {one, Start0, v0, v1, v2} + new reg = 6!)
    int r1 = add_node(v3, v2, Op::Add, false); // kills v3, v2
    int r2 = add_node(r1, v1, Op::Add, false); // kills r1, v1
    int r3 = add_node(r2, v0, Op::Add, false); // kills r2, v0
    int r4 = add_node(r3, 0, Op::Add, false);  // keeps Start0 live across v3!
    int fin = add_node(r4, one, Op::Add, true); // keeps `one` live across v3!
    (void)fin;

    // First verify 0-recomp fails 5-reg cap (peak == 6)
    Options opts0;
    opts0.target_registers = 5;
    opts0.max_recomputations = 0;
    opts0.time_budget_ms = 300.0;
    opts0.enable_stage_c_recipes = false;
    opts0.enable_stage_c_regroup = false;
    auto cr0 = compact_fixed_dag(spec, dag, nullptr, opts0);
    check(!cr0.feasible && cr0.final_peak == 6, "0-recomp minimum peak is provably 6");

    // Now enable bounded 1-node recomputation with incumbent_len > raw_len + 1
    Options opts1 = opts0;
    opts1.max_recomputations = 1;
    opts1.incumbent_len = cr0.orig_len + 3;
    auto cr1 = compact_fixed_dag(spec, dag, nullptr, opts1);
    check(cr1.feasible && cr1.verified && cr1.final_peak <= 5 && cr1.recomps_used == 1,
          "1-node recomputation dropped peak 6 -> 5!");
    std::cout << "OK (0-recomp pk=" << cr0.final_peak << " -> 1-recomp pk=" << cr1.final_peak
              << ", len " << cr1.orig_len << "->" << cr1.final_len << ")\n";
}

// Test 7: any_defined_unit backward-liveness consistency
static void test_any_defined_unit_liveness() {
    std::cout << "[Test 7] any_defined_unit (1 = r/r) exact backward liveness... ";
    PuzzleSpec spec;
    spec.starting_values = {17, 19};
    spec.targets = {37};
    spec.num_registers = 48;

    FixedDag dag;
    dag.num_nodes = 4;
    dag.values = {17, 19, 36, 1};
    dag.is_start = {true, true, false, false};
    dag.is_target = {false, false, false, false};
    dag.pred_a = {-1, -1, 0, -1};
    dag.pred_b = {-1, -1, 1, -1};
    dag.op = {Op::Add, Op::Add, Op::Add, Op::Div};
    dag.any_defined_unit = {false, false, false, true};
    dag.start_node_ids = {0, 1};
    // Add node 4: 36 + 1 = 37
    dag.num_nodes = 5;
    dag.values.push_back(37);
    dag.is_start.push_back(false);
    dag.is_target.push_back(true);
    dag.pred_a.push_back(2);
    dag.pred_b.push_back(3);
    dag.op.push_back(Op::Add);
    dag.any_defined_unit.push_back(false);

    std::vector<int> ord = {2, 3, 4}; // compute 36 (kills 17,19 -> live=1), compute 1 via live reg (live=2), compute 37
    auto sr = sos_drag::detail::allocate_registers_exact(spec, dag, ord, 48, true, true);
    check(sr.feasible && sr.verified, "any_defined_unit verified");
    // Step 0: 17+19=36 (peak 2); Step 1: r/r=1 reading the live reg holding 36 (peak 2!); Step 2: 36+1=37 (peak 2)
    check(sr.peak_registers == 2, "any_defined_unit did not inflate backward liveness");
    std::cout << "OK (peak=" << sr.peak_registers << ")\n";
}

int main() {
    test_sos_dp_exactness_vs_bruteforce();
    test_duplicate_starting_values();
    test_peak_48_boundary();
    test_large_dag_ge_1024();
    test_associative_regrouping();
    test_bounded_recomputation();
    test_any_defined_unit_liveness();
    std::cout << "ALL 7 SOS-DRAG UNIT & ADVERSARIAL TESTS PASSED!\n";
    return 0;
}
