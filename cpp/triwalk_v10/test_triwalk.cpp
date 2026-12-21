// Comprehensive unit & integration tests for cpp/triwalk.
// Verifies forward closure, exact descendant quencher, cone destruction,
// 1/2/3-step MITM + ceiling-safe division, multi-target hub bridge, lateral tabu,
// register-wall scheduling, dual verifier parity, I/O round-trips, and real puzzles.

#include "engine.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (cond) {                                                                \
            ++g_passed;                                                            \
        } else {                                                                   \
            ++g_failed;                                                            \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " " << (msg)  \
                      << "\n";                                                     \
        }                                                                          \
    } while (0)

static triwalk::PuzzleRecord make_puzzle(
    const std::string& id,
    std::vector<uint64_t> starts,
    std::vector<uint64_t> targets,
    uint64_t limit,
    int regs = 48) {
    triwalk::PuzzleRecord pz;
    pz.id = id;
    pz.spec.starting_values = starts;
    pz.spec.targets = targets;
    pz.spec.value_limit = limit;
    pz.spec.num_registers = regs;
    pz.verifier_puzzle.id = id;
    pz.verifier_puzzle.value_limit = static_cast<int64_t>(limit);
    pz.verifier_puzzle.registers = regs;
    for (uint64_t v : starts) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
    for (uint64_t v : targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));
    return pz;
}

static void test_forward_closure_and_quench() {
    auto pz = make_puzzle("unit_fc", {3, 7}, {42, 43, 1}, 10000);
    triwalk::PuzzleContext ctx;
    ctx.init(pz.spec);
    triwalk::ClosureScratch sc;

    // 3, 7 -> 21 (=3*7), 42 (=21+21), 1 (=3/3), 43 (=42+1), plus redundant junk helpers 10, 14, 999
    std::vector<uint64_t> V = {3, 7, 1, 10, 14, 21, 42, 43, 999};
    triwalk::ClosureDag dag;
    bool ok = triwalk::run_forward_closure(ctx, V, ctx.unique_targets, dag, sc, true);
    CHECK(ok, "forward_closure should reach all targets");

    std::vector<uint64_t> qV = V;
    CHECK(triwalk::quench_value_set(ctx, qV, sc), "quench should succeed");
    // Minimal set: starts {3, 7}, unit {1}, target {42}, target {43}, helper {21} -> 6 unique vals (4 non-start ops)
    // Wait: 3*7=21, 21+21=42, 1=s0/s0, 42+1=43 => 4 ops; OR 7-3=4, 7-1=6, 6*7=42 => 5 ops. Quench keeps <= 6!
    CHECK(qV.size() <= 6, "quench should prune redundant helpers 10, 14, 999");
    for (uint64_t tv : ctx.unique_targets) {
        CHECK(std::binary_search(qV.begin(), qV.end(), tv), "quenched set must keep all targets");
    }

    // Reverse derivation test: 50 = 10*5, 45 = 50 - 5, suppose 5 is derived via 50/10!
    auto pz_rev = make_puzzle("unit_rev", {10, 50}, {45}, 1000);
    triwalk::PuzzleContext ctx_rev;
    ctx_rev.init(pz_rev.spec);
    std::vector<uint64_t> Vrev = {10, 50, 5, 45};
    triwalk::ClosureDag dag_rev;
    CHECK(triwalk::run_forward_closure(ctx_rev, Vrev, ctx_rev.unique_targets, dag_rev, sc, true),
          "forward_closure should discover division 5 = 50/10 and subtraction 45 = 50-5");
}

static void test_descendant_quench_exact_equivalence() {
    // Compare fast can_remove_helper_exact against brute-force full forward_closure on random value sets!
    auto pz = make_puzzle("unit_desc_eq", {4, 11}, {100, 173, 455, 812}, 100000);
    triwalk::PuzzleContext ctx;
    ctx.init(pz.spec);
    triwalk::ClosureScratch sc;

    std::vector<uint64_t> V;
    reg_sched::ScheduleResult sr;
    CHECK(triwalk::generate_clean_room_seed(pz, ctx, 12345ULL, V, sr), "seed should build");

    // Add extra reachable helpers to create dense multi-recipe graph
    triwalk::PoolIndex pi;
    pi.build(ctx, V);
    for (std::size_t i = 0; i < std::min<std::size_t>(40, pi.S1_sorted.size()); i += 2) {
        V.push_back(pi.S1_sorted[i]);
    }

    triwalk::ClosureDag dag;
    CHECK(triwalk::run_forward_closure(ctx, V, ctx.unique_targets, dag, sc, false), "dense closure ok");
    triwalk::build_dag_children(dag);

    int checked = 0;
    int mismatches = 0;
    for (int h = 0; h < static_cast<int>(dag.vals.size()); ++h) {
        if (dag.is_start[static_cast<std::size_t>(h)] || dag.is_target[static_cast<std::size_t>(h)]) continue;
        bool fast_ans = triwalk::can_remove_helper_exact(ctx, dag, h, sc);
        triwalk::ClosureDag bf_dag;
        bool bf_ans = triwalk::run_forward_closure(ctx, dag.vals, ctx.unique_targets, bf_dag, sc,
                                                   true, dag.vals[static_cast<std::size_t>(h)]);
        if (fast_ans != bf_ans) ++mismatches;
        ++checked;
    }
    CHECK(checked > 10, "tested > 10 helpers");
    CHECK(mismatches == 0, "descendant-only helper removal must match brute-force 100%");
}

static void test_mitm_and_ceiling_safe_division() {
    // Test 1/2/3-step MITM and ceiling-safe exact division (T * w <= L vs > L)
    // Pool K = {2, 3, 100}. S1 includes 300 (=3*100), 297 (=300? no 100-3=97, 97*3=291 not in S1).
    // Wait: S1({3, 10, 100}) includes 300 (=3*100), 30 (=3*10), 1000 (=10*100), 103 (=100+3), 90 (=100-10).
    // Consider target T = 1000/3? Not exact. T = 100/2? Let K = {3, 7, 100}.
    // S1 includes 700 (=7*100), 300 (=3*100), 21 (=3*7), 107 (=100+7), 97 (=100-3).
    // If T = 140: 140 * 5 = 700 (5 not in K). If K = {5, 7, 100}: 700 = 7*100 in S1, so T = 140 = 700 / 5 (Cost 2 via division!)
    {
        auto pz_ok = make_puzzle("div_ok", {5, 7, 100}, {140}, 700);  // L = 700 allows 140*5 = 700!
        triwalk::PuzzleContext ctx;
        ctx.init(pz_ok.spec);
        triwalk::PoolIndex pi;
        pi.build(ctx, {5, 7, 100});
        triwalk::FastRng rng(7);
        triwalk::RebuildOptions ro;
        ro.max_cost = 2;
        auto cands = triwalk::rebuild_single_target(pi, 140ULL, ro, nullptr, rng);
        CHECK(!cands.empty() && cands[0].cost() == 2,
              "Cost-2 ceiling-safe division 140 = (7*100)/5 should succeed when L=700");
    }
    {
        auto pz_ceil = make_puzzle("div_ceil", {5, 7, 100}, {140}, 699);  // L = 699 blocks 700!
        triwalk::PuzzleContext ctx;
        ctx.init(pz_ceil.spec);
        triwalk::PoolIndex pi;
        pi.build(ctx, {5, 7, 100});
        triwalk::FastRng rng(7);
        triwalk::RebuildOptions ro;
        ro.max_cost = 2;
        auto cands = triwalk::rebuild_single_target(pi, 140ULL, ro, nullptr, rng);
        // Check none of the returned candidates use 700 (> L)!
        bool any_over = false;
        for (const auto& c : cands) {
            for (uint64_t v : c.added) if (v > 699ULL) any_over = true;
        }
        CHECK(!any_over, "Rebuilder must NEVER emit any intermediate > value_limit");
    }

    // Cost-3A symmetric MITM: K = {3, 11, 100}, S1 has 33 (=3*11) and 1100 (=11*100) => T = 1133 = 1100 + 33 (Cost 3!)
    {
        auto pz3 = make_puzzle("mitm3", {3, 11, 100}, {1133}, 10000);
        triwalk::PuzzleContext ctx;
        ctx.init(pz3.spec);
        triwalk::PoolIndex pi;
        pi.build(ctx, {3, 11, 100});
        triwalk::FastRng rng(9);
        triwalk::RebuildOptions ro;
        ro.max_cost = 3;
        auto cands = triwalk::rebuild_single_target(pi, 1133ULL, ro, nullptr, rng);
        CHECK(!cands.empty() && cands[0].cost() <= 3, "Cost-3A MITM should hit 1133 = 1100 + 33 in <= 3 ops");
    }
}

static void test_multi_target_bridge_and_tabu() {
    // K = {3, 10, 100}. Targets D = {303, 310}.
    // Bridge h = 300 (=3*100 in S1) directly gives 303 = 300+3 and 310 = 300+10 => 3 ops TOTAL for BOTH targets!
    auto pz = make_puzzle("bridge2", {3, 10, 100}, {303, 310}, 10000);
    triwalk::PuzzleContext ctx;
    ctx.init(pz.spec);
    triwalk::PoolIndex pi;
    triwalk::FastRng rng(11);
    auto mr = triwalk::rebuild_multi_targets(ctx, {3, 10, 100}, {303, 310}, 6, nullptr, false, rng, pi);
    CHECK(mr.ok && mr.cost() == 3, "Multi-target rebuild should discover shared bridge 300 (3 ops total for 2 targets)");

    // Lateral tabu test: if helper 300 is forbidden, Cost-2 for 303 must pick a DIFFERENT helper (e.g. 303 = 303? wait 103*3=309, 101*3=303 (101 not in S1), 300+3 banned => should NOT include 300!)
    triwalk::StampedU64Map tabu;
    tabu.init(8);
    tabu.insert_or_assign(300ULL, 1ULL);
    triwalk::RebuildOptions ro;
    ro.max_cost = 3;
    ro.strict_tabu = true;
    auto cands = triwalk::rebuild_single_target(pi, 303ULL, ro, &tabu, rng);
    bool used_300 = false;
    for (const auto& c : cands) {
        for (uint64_t v : c.added) if (v == 300ULL) used_300 = true;
    }
    CHECK(!used_300, "strict_tabu must forbid re-introducing removed helper 300");
}

static void test_high_ceiling_and_edge_cases() {
    // Extreme ceiling ratio > 0.99999 * value_limit, duplicate starts, target already in start!
    uint64_t L = 999999999999999999ULL;
    auto pz = make_puzzle("high_ceil", {7, 7, 19}, {7, L, L - 1, L - 13, 12345678901234567ULL}, L);
    triwalk::EngineConfig cfg;
    cfg.seconds_per_puzzle = 0.5;
    cfg.seed = 99;
    auto res = triwalk::solve_puzzle(pz, nullptr, cfg, 99ULL);
    CHECK(res.stats.valid && res.verify.valid, "Extreme high-ceiling + duplicate-start puzzle must be strictly valid");
    CHECK(res.verify.peak_live_regs <= 48, "Peak registers must be <= 48");

    // Trivial 0-missing-target puzzle
    auto pz0 = make_puzzle("zero_missing", {5, 12}, {5, 12}, 100);
    auto res0 = triwalk::solve_puzzle(pz0, nullptr, cfg, 100ULL);
    CHECK(res0.stats.valid && res0.verify.length == 0, "0-missing-target puzzle should emit 0-op program");
}

static void test_io_roundtrip_and_real_puzzles() {
    // Load 1 puzzle per family from practice_puzzles.csv (if present in workspace)
    std::string pcsv = "/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data/practice_puzzles.csv";
    if (!std::filesystem::exists(pcsv)) {
        pcsv = "/kaggle/input/competitions/santa-2026/practice_puzzles.csv";
    }
    if (!std::filesystem::exists(pcsv)) {
        std::cout << "[SKIP] practice_puzzles.csv not found\n";
        return;
    }
    std::vector<triwalk::PuzzleRecord> recs;
    std::unordered_map<std::string, std::size_t> id_map;
    std::string err;
    CHECK(triwalk::load_puzzles_csv(pcsv, recs, id_map, err), "load practice_puzzles.csv");

    // Pick first puzzle of each family: tiny, shared, multiplicative, mixed, independent
    std::unordered_set<std::string> seen_fam;
    std::vector<triwalk::PuzzleRecord> sample;
    for (const auto& r : recs) {
        if (seen_fam.insert(r.family).second) sample.push_back(r);
        if (sample.size() == 5) break;
    }
    CHECK(sample.size() == 5, "Found all 5 families in practice_puzzles.csv");

    triwalk::EngineConfig cfg;
    cfg.seconds_per_puzzle = 0.6;
    cfg.seed = 42;

    std::vector<std::pair<std::string, std::vector<reg_sched::Instruction>>> csv_rows;
    for (const auto& pz : sample) {
        auto out = triwalk::solve_puzzle(pz, nullptr, cfg, 42ULL);
        CHECK(out.stats.valid && out.verify.valid, ("Real puzzle " + pz.id + " must pass dual verify").c_str());
        CHECK(out.stats.best_length <= out.stats.init_length,
              ("Triwalk must never regress init_length on " + pz.id).c_str());
        CHECK(out.verify.peak_live_regs <= 48, ("Peak <= 48 on " + pz.id).c_str());
        csv_rows.emplace_back(pz.id, out.best_program);
    }

    // Determinism check (seed-only mode is 100% deterministic, independent of wall-clock)
    triwalk::EngineConfig dcfg;
    dcfg.seed_only = true;
    dcfg.seed = 777;
    auto d1 = triwalk::solve_puzzle(sample[0], nullptr, dcfg, 777ULL);
    auto d2 = triwalk::solve_puzzle(sample[0], nullptr, dcfg, 777ULL);
    CHECK(d1.stats.valid && d2.stats.valid && d1.stats.best_length == d2.stats.best_length &&
          d1.best_values == d2.best_values, "Deterministic seed generation under fixed seed");

    // CSV write -> reload as --init -> solve starting from --init!
    std::string tmp_csv = "/home/cataluna84/Documents/Workspace/santa_2026_kaggle/runs/triwalk/_test_triwalk_roundtrip.csv";
    CHECK(triwalk::write_submission_csv(tmp_csv, csv_rows), "Write CSV roundtrip");
    std::unordered_map<std::string, std::vector<reg_sched::Instruction>> reloaded;
    CHECK(triwalk::load_init_programs(tmp_csv, reloaded, err), "Reload CSV as --init");
    CHECK(reloaded.size() == sample.size(), "Reloaded all rows from CSV");

    auto out_init = triwalk::solve_puzzle(sample[1], &reloaded[sample[1].id], cfg, 123ULL);
    CHECK(out_init.stats.valid && out_init.stats.used_init &&
          out_init.stats.best_length <= static_cast<int>(reloaded[sample[1].id].size()),
          "Warm-start from --init must be valid and never regress");
    std::filesystem::remove(tmp_csv);
}

static void test_rebuilder_beam_acyclicity() {
    // Regression test: Layer-5 backward beam must NEVER emit cyclic/unreachable candidates
    // (e.g. g -> g*m -> g) on large real puzzles!
    std::string pcsv = "/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data/puzzles.csv";
    std::string init_csv = "/home/cataluna84/Documents/Workspace/santa_2026_kaggle/runs/constructor/baseline_v1.csv";
    if (!std::filesystem::exists(pcsv) || !std::filesystem::exists(init_csv)) return;

    std::vector<triwalk::PuzzleRecord> recs;
    std::unordered_map<std::string, std::size_t> id_map;
    std::string err;
    CHECK(triwalk::load_puzzles_csv(pcsv, recs, id_map, err), "load puzzles.csv for beam acyclicity test");
    std::unordered_map<std::string, std::vector<reg_sched::Instruction>> init_progs;
    CHECK(triwalk::load_init_programs(init_csv, init_progs, err), "load baseline_v1.csv for beam test");

    for (const char* pid : {"scored_0255", "scored_0361"}) {
        if (!id_map.count(pid) || !init_progs.count(pid)) continue;
        const auto& pz = recs[id_map[pid]];
        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);
        auto V = triwalk::detail::values_from_program(ctx, init_progs[pid]);
        triwalk::ClosureScratch sc;
        triwalk::FastRng rng(42);
        triwalk::PoolIndex pi;
        auto costs = triwalk::compute_target_exclusive_costs(ctx, V, sc);
        std::vector<int> idx(ctx.missing_targets.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return costs[a] > costs[b]; });
        std::vector<uint64_t> D = {ctx.missing_targets[idx[0]], ctx.missing_targets[idx[1]]};
        auto dr = triwalk::destroy_cone(ctx, V, D, {}, 4, sc);
        pi.build(ctx, dr.surviving_pool, dr.destroyed_targets);

        bool all_acyclic = true;
        for (uint64_t t : dr.destroyed_targets) {
            triwalk::RebuildOptions ro;
            ro.max_cost = 8;
            ro.enable_layer4 = true;
            ro.enable_beam = true;
            auto cands = triwalk::rebuild_single_target(pi, t, ro, nullptr, rng);
            for (const auto& c : cands) {
                std::vector<uint64_t> testV = dr.surviving_pool;
                testV.insert(testV.end(), c.added.begin(), c.added.end());
                triwalk::ClosureDag dag;
                if (!triwalk::run_forward_closure(ctx, testV, {t}, dag, sc, true)) {
                    all_acyclic = false;
                }
            }
        }
        CHECK(all_acyclic, (std::string("All rebuild candidates acyclic on ") + pid).c_str());
    }
}

static void test_v2_d2_mitm_and_ceiling_safety() {
    // Verify Layer-4B two-pointer, Filtered-D2 quotient-nudge, and SharedCoreD2Index
    // strictly respect value_limit (including >0.99 ceiling ratios) and emit acyclic derivations!
    const uint64_t L = 999999999999999999ULL;
    // Construct a puzzle where targets sit at >0.995 * L and test both PoolIndex D2 and SharedCoreD2Index
    auto pz = make_puzzle("v2_ceil_d2", {487, 947, 1513, 1965},
                          {L - 17ULL, L - 123456789ULL, 487ULL * 947ULL * 1513ULL + 1965ULL}, L);
    triwalk::PuzzleContext ctx;
    ctx.init(pz.spec);
    triwalk::ClosureScratch sc;

    // 1. Test SharedCoreD2Index build + solve_target (D2*D2, quotient-nudge, mixed-radix)
    std::vector<uint64_t> core = {1, 2, 3, 5, 7, 11, 19, 37, 487, 947, 1513, 1965,
                                  487 + 947, 947 * 2, 1513 + 1965, 487 * 37};
    triwalk::SharedCoreD2Index d2i;
    d2i.build(ctx, core, 600);
    CHECK(!d2i.D2.empty(), "SharedCoreD2Index should populate D2 entries");
    bool all_within_limit = true;
    for (const auto& e : d2i.D2) {
        if (e.val == 0ULL || e.val > L) { all_within_limit = false; break; }
    }
    CHECK(all_within_limit, "SharedCoreD2Index D2 entries must stay strictly in [1, value_limit]");

    // Exact D2*D2 / mixed-radix witness check on a reachable high-bit target
    uint64_t T_exact = 487ULL * 947ULL * 1513ULL + 1965ULL;
    std::vector<uint64_t> sol;
    bool hit = d2i.solve_target(T_exact, 8, sol, true, true);
    CHECK(hit && !sol.empty(), "SharedCoreD2Index should solve 487*947*1513+1965 within <= 8 ops");
    if (hit) {
        bool ok_lim = true;
        for (uint64_t v : sol) if (v == 0ULL || v > L) ok_lim = false;
        CHECK(ok_lim, "SharedCoreD2Index witness values must be <= value_limit");
        std::vector<uint64_t> fullV = core;
        fullV.insert(fullV.end(), sol.begin(), sol.end());
        triwalk::ClosureDag dag;
        CHECK(triwalk::run_forward_closure(ctx, fullV, {T_exact}, dag, sc, true),
              "SharedCoreD2Index witness must pass exact forward closure");
    }

    // 2. Test PoolIndex 4B-TP + 4E filtered-D2 quotient-nudge at extreme ceiling > 0.99999 * L
    triwalk::PoolIndex pi;
    pi.build(ctx, core, {L - 17ULL});
    pi.ensure_d2({L - 17ULL}, 12000);
    triwalk::FastRng rng(2026);
    triwalk::RebuildOptions ro;
    ro.max_cost = 6;
    ro.enable_layer4 = true;
    ro.enable_d2_mitm = true;
    ro.enable_beam = true;
    auto cands = triwalk::rebuild_single_target(pi, L - 17ULL, ro, nullptr, rng);
    bool all_safe = true;
    for (const auto& c : cands) {
        for (uint64_t v : c.added) if (v == 0ULL || v > L) all_safe = false;
        std::vector<uint64_t> tv = core;
        tv.insert(tv.end(), c.added.begin(), c.added.end());
        triwalk::ClosureDag dag;
        if (!triwalk::run_forward_closure(ctx, tv, {L - 17ULL}, dag, sc, true)) all_safe = false;
    }
    CHECK(all_safe, "Filtered-D2 & Quotient-Nudge MITM must never overflow value_limit or emit cycles");
}

static void test_v2_multiscale_cold_seeder() {
    // Verify multi-scale cold seeder (rolling_reg_cap=true) produces valid <=48-reg non-binary seed
    // on a real 60-bit independent puzzle (scored_0255) AND on a synthetic 50-bit puzzle!
    auto pz_syn = make_puzzle("v2_cold_syn", {311, 719, 1021},
                              {112556152396720ULL, 345678912345678ULL, 789012345678901ULL, 996353739075063ULL},
                              1000000000000000ULL);
    triwalk::PuzzleContext ctx_syn;
    ctx_syn.init(pz_syn.spec);
    std::vector<uint64_t> V_syn;
    reg_sched::ScheduleResult sr_syn;
    CHECK(triwalk::generate_multiscale_cold_seed(pz_syn, ctx_syn, 42ULL, V_syn, sr_syn, 0, true),
          "Multiscale cold seeder must succeed on synthetic 50-bit puzzle");
    auto vo_syn = triwalk::strict_verify_program(pz_syn, sr_syn.program);
    CHECK(vo_syn.valid && vo_syn.peak_live_regs <= 48,
          "Synthetic multiscale cold seed must pass dual verifier with peak <= 48");

    std::string pcsv = "/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data/puzzles.csv";
    if (std::filesystem::exists(pcsv)) {
        std::vector<triwalk::PuzzleRecord> recs;
        std::unordered_map<std::string, std::size_t> id_map;
        std::string err;
        if (triwalk::load_puzzles_csv(pcsv, recs, id_map, err) && id_map.count("scored_0255")) {
            const auto& pz = recs[id_map["scored_0255"]];
            triwalk::PuzzleContext ctx;
            ctx.init(pz.spec);
            std::vector<uint64_t> V;
            reg_sched::ScheduleResult sr;
            CHECK(triwalk::generate_multiscale_cold_seed(pz, ctx, 42ULL, V, sr, 0, true),
                  "Multiscale cold seeder must succeed on scored_0255");
            auto vo = triwalk::strict_verify_program(pz, sr.program);
            CHECK(vo.valid && vo.peak_live_regs <= 48 && vo.length < 450,
                  "scored_0255 cold seed must be strictly valid, peak <= 48, and < 450 ops (zero binary fallback)");
        }
    }
}

static void test_v2_splice_schedule_and_helper_drop() {
    // Verify try_splice_schedule grafts a modified value set onto an incumbent program cleanly,
    // and Move 4 helper-drop + multi-island solve preserves strict validity without regression!
    std::string pcsv = "/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data/puzzles.csv";
    std::string init_csv = "/home/cataluna84/Documents/Workspace/santa_2026_kaggle/runs/constructor/baseline_v1.csv";
    if (!std::filesystem::exists(pcsv) || !std::filesystem::exists(init_csv)) return;

    std::vector<triwalk::PuzzleRecord> recs;
    std::unordered_map<std::string, std::size_t> id_map;
    std::string err;
    CHECK(triwalk::load_puzzles_csv(pcsv, recs, id_map, err), "load puzzles.csv for splice test");
    std::unordered_map<std::string, std::vector<reg_sched::Instruction>> init_progs;
    CHECK(triwalk::load_init_programs(init_csv, init_progs, err), "load baseline_v1.csv for splice test");

    if (id_map.count("scored_0702") && init_progs.count("scored_0702")) {
        const auto& pz = recs[id_map["scored_0702"]];
        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);
        triwalk::ClosureScratch sc;
        const auto& inc_prog = init_progs["scored_0702"];
        auto V = triwalk::detail::values_from_program(ctx, inc_prog);

        auto sres = triwalk::detail::try_splice_schedule(ctx, V, inc_prog, sc);
        CHECK(sres.feasible && sres.verified && sres.peak_registers <= 48,
              "try_splice_schedule must produce feasible verified <=48-reg schedule on scored_0702");
        if (sres.feasible) {
            auto vo = triwalk::strict_verify_program(pz, sres.program);
            CHECK(vo.valid && vo.peak_live_regs <= 48,
                  "try_splice_schedule output must pass dual strict_verify_program");
        }

        // Run short solve with Move 4 helper-drop + splice + D2 MITM enabled
        triwalk::EngineConfig cfg;
        cfg.seconds_per_puzzle = 1.2;
        cfg.enable_d2_mitm = true;
        cfg.enable_helper_drop = true;
        cfg.enable_splice = true;
        cfg.seed = 42;
        auto out = triwalk::solve_puzzle(pz, &inc_prog, cfg, 42ULL);
        CHECK(out.stats.valid && out.verify.valid && out.verify.peak_live_regs <= 48,
              "v2 solve_puzzle with helper-drop/splice/D2 must pass dual verify");
        CHECK(out.stats.best_length <= static_cast<int>(inc_prog.size()),
              "v2 solve_puzzle must never regress init_length on scored_0702");
    }
}

static void test_v3_shifted_pollard_rho_and_overlay() {
    // 1. Verify Miller-Rabin + Brent Pollard-Rho on 60-bit primes & semiprimes
    const uint64_t p1 = 1000000007ULL;
    const uint64_t p2 = 1000000009ULL;
    CHECK(triwalk::factor::is_prime_u64(p1), "1000000007 must be prime");
    CHECK(triwalk::factor::is_prime_u64(p2), "1000000009 must be prime");
    CHECK(!triwalk::factor::is_prime_u64(p1 * p2), "p1*p2 must be composite");

    std::vector<uint64_t> primes;
    CHECK(triwalk::factor::factorize_u64(p1 * p2, primes), "factorize_u64 must split 60-bit semiprime");
    CHECK(primes.size() == 2 && primes[0] == p1 && primes[1] == p2,
          "factorize_u64 must recover exact prime factors {p1, p2}");

    // 2. Build FullDagFactorIndex over a pool P and test:
    //    (a) T = A * B + p with A, B in S1(P) -> <= 4 ops!
    //    (b) T = A * B * C - p with A, B, C in P U S1(P) (3-factor split!)
    //    (c) d * T = A * B + p exact-division lift + strict ceiling safety!
    reg_sched::PuzzleSpec sp;
    sp.starting_values = {3ULL, 7ULL, 11ULL, 19ULL, 29ULL, 1000003ULL, 1000033ULL, 2000003ULL, 3000017ULL};
    const uint64_t A = 1000003ULL + 1000033ULL;  // in S1(P)
    const uint64_t B = 2000003ULL + 3000017ULL;  // in S1(P)
    const uint64_t T_s1s1 = A * B + 29ULL;       // 4 ops: {A, B, A*B, T_s1s1}
    const uint64_t T_3fac = 19ULL * A * 1000033ULL - 7ULL;  // 3-factor split!
    const uint64_t T_div = (A * B + 11ULL) / 3ULL;          // check if divisible by 3
    uint64_t T_div_exact = T_div;
    for (uint64_t off : {3ULL, 7ULL, 11ULL, 19ULL, 29ULL}) {
        if (((A * B + off) % 7ULL) == 0ULL) {
            T_div_exact = (A * B + off) / 7ULL;
            break;
        }
    }
    sp.targets = {T_s1s1, T_3fac, T_div_exact};
    sp.value_limit = 100000000000000000ULL;  // 10^17
    sp.num_registers = 48;

    triwalk::PuzzleContext ctx;
    ctx.init(sp);
    triwalk::FullDagFactorIndex ff;
    ff.build(ctx, sp.starting_values, nullptr, true);
    CHECK(ff.in_S1(A) && ff.in_S1(B), "A and B must be indexed in FullDagFactorIndex S1(P)");

    triwalk::FastRng rng(123ULL);
    triwalk::ShiftedFactorOptions sfo;
    sfo.max_shifts = 32;
    sfo.max_div_lifts = 6;
    sfo.max_div_shifts = 8;
    sfo.enable_three_factor = true;
    sfo.enable_two_level = true;
    sfo.max_returned = 4;

    triwalk::ClosureScratch sc;
    auto c1 = ff.solve_shifted_factor(T_s1s1, 6, sfo, rng, nullptr);
    CHECK(!c1.empty() && c1[0].cost() <= 4, "T = S1*S1 + p must collapse in <= 4 ops");
    if (!c1.empty()) {
        std::vector<uint64_t> V = sp.starting_values;
        V.insert(V.end(), c1[0].added.begin(), c1[0].added.end());
        triwalk::ClosureDag dag;
        CHECK(triwalk::run_forward_closure(ctx, V, {T_s1s1}, dag, sc, true),
              "T_s1s1 shifted-factor witness must pass exact forward closure");
    }

    auto c2 = ff.solve_shifted_factor(T_3fac, 6, sfo, rng, nullptr);
    CHECK(!c2.empty() && c2[0].cost() <= 4, "T = P*S1*P - p (3-factor) must collapse in <= 4 ops");
    if (!c2.empty()) {
        std::vector<uint64_t> V = sp.starting_values;
        V.insert(V.end(), c2[0].added.begin(), c2[0].added.end());
        triwalk::ClosureDag dag;
        CHECK(triwalk::run_forward_closure(ctx, V, {T_3fac}, dag, sc, true),
              "T_3fac 3-factor witness must pass exact forward closure");
    }

    // Verify zero-copy overlay add/clear in FullDagFactorIndex
    const uint64_t ov_v = 1234567ULL;
    ff.add_overlay_values({ov_v});
    CHECK(ff.in_P(ov_v) && ff.in_S1(ov_v + 29ULL), "overlay value & its S1 neighbor must be visible");
    ff.clear_overlay();
    CHECK(!ff.in_P(ov_v), "clear_overlay must cleanly remove overlay values");

    // Verify strict ceiling safety: if value_limit < 2*T, exact-division lift must never overflow value_limit!
    reg_sched::PuzzleSpec tight_sp = sp;
    tight_sp.value_limit = T_s1s1 + 5ULL;
    triwalk::PuzzleContext tight_ctx;
    tight_ctx.init(tight_sp);
    triwalk::FullDagFactorIndex ff_tight;
    ff_tight.build(tight_ctx, tight_sp.starting_values, nullptr, true);
    auto ct = ff_tight.solve_shifted_factor(T_s1s1, 6, sfo, rng, nullptr);
    for (const auto& cc : ct) {
        for (uint64_t v : cc.added) {
            CHECK(v >= 1ULL && v <= tight_sp.value_limit,
                  "All shifted-factor intermediates must strictly satisfy 1 <= v <= value_limit");
        }
    }
}

static void test_v3_peak_shedding_and_rr2_integration() {
    std::string pcsv = "/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data/puzzles.csv";
    std::string init_csv = "/home/cataluna84/Documents/Workspace/santa_2026_kaggle/submissions/cleanroom_wave5_current.csv";
    if (!std::filesystem::exists(pcsv) || !std::filesystem::exists(init_csv)) return;

    std::vector<triwalk::PuzzleRecord> recs;
    std::unordered_map<std::string, std::size_t> id_map;
    std::string err;
    CHECK(triwalk::load_puzzles_csv(pcsv, recs, id_map, err), "load puzzles.csv for v3 test");
    std::unordered_map<std::string, std::vector<reg_sched::Instruction>> init_progs;
    CHECK(triwalk::load_init_programs(init_csv, init_progs, err), "load wave5 init for v3 test");

    if (id_map.count("scored_0661") && init_progs.count("scored_0661")) {
        const auto& pz = recs[id_map["scored_0661"]];
        const auto& inc_prog = init_progs["scored_0661"];
        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);

        // Verify bottleneck analysis runs cleanly on peak=48 Wave 5 program
        auto ba = triwalk::detail::analyze_program_bottlenecks(ctx, inc_prog);
        CHECK(ba.peak_live >= 40 && ba.peak_live <= 48,
              "analyze_program_bottlenecks must compute valid peak_live on scored_0661");

        // Run short v3 solve with Moves 5, 6, 7 + Thorough-before-Splice enabled!
        triwalk::EngineConfig cfg;
        cfg.seconds_per_puzzle = 2.5;
        cfg.enable_shifted_factor = true;
        cfg.enable_peak_shed = true;
        cfg.enable_rr2 = true;
        cfg.enable_splice = true;
        cfg.seed = 42ULL;
        auto out = triwalk::solve_puzzle(pz, &inc_prog, cfg, 42ULL);
        CHECK(out.stats.valid && out.verify.valid && out.verify.peak_live_regs <= 48,
              "v3 solve_puzzle must pass dual verify with peak <= 48 on scored_0661");
        CHECK(out.stats.best_length <= static_cast<int>(inc_prog.size()),
              "v3 solve_puzzle must never regress init_length on scored_0661");
        CHECK(out.stats.sfactor_tries > 0, "Move 5 shifted-factor must execute during v3 solve");
    }
}

static void test_v4_cross_merge_braider() {
    // 1. Pattern 8B (|v - u| in S1): target T2 has a genuine 6-op private chain for v = u + 19*29
    //    (cannot shortcut via starts directly!), which CrossMerge collapses to {551, v} (2 ops)!
    {
        reg_sched::PuzzleSpec sp;
        sp.starting_values = {3ULL, 7ULL, 11ULL, 19ULL, 29ULL, 100003ULL};
        const uint64_t u = 100003ULL * 11ULL;   // 1100033 (in cone 1)
        const uint64_t T1 = u + 3ULL;
        // s1 = 19 * 29 = 551 (NOT in V, in S1(K))
        // v = u + 551 = 1100584 = 100054 * 11 - 10
        const uint64_t a1 = 100003ULL + 29ULL;  // 100032
        const uint64_t a2 = a1 + 19ULL;         // 100051
        const uint64_t a3 = a2 + 3ULL;          // 100054
        const uint64_t a4 = a3 * 11ULL;         // 1100594
        const uint64_t a5 = 7ULL + 3ULL;        // 10
        const uint64_t v = a4 - a5;             // 1100584 = u + 551!
        const uint64_t T2 = v * 7ULL;
        sp.targets = {T1, T2};
        sp.value_limit = 10000000000ULL;
        sp.num_registers = 48;

        triwalk::PuzzleContext ctx;
        ctx.init(sp);
        std::vector<uint64_t> V = sp.starting_values;
        V.insert(V.end(), {u, T1, a1, a2, a3, a4, a5, v, T2});

        triwalk::ClosureDag dag;
        triwalk::ClosureScratch sc;
        CHECK(triwalk::run_forward_closure(ctx, V, ctx.unique_targets, dag, sc, false),
              "CrossMerge 8B initial DAG must be valid");
        triwalk::build_dag_children(dag);

        triwalk::CrossMergeScratch cm_sc;
        triwalk::CrossMergeOptions cmo;
        cmo.allow_neutral = false;
        cmo.enable_birthday_4node = true;
        cmo.enable_dual_parent = true;
        cmo.max_returned = 8;

        auto cands = triwalk::find_cross_merge_candidates(ctx, dag, cm_sc, cmo);
        CHECK(!cands.empty() && cands[0].net_saving >= 1,
              "CrossMerge must discover cross-cone S1 bridge saving >= 1 op");
        if (!cands.empty()) {
            triwalk::ClosureDag cdag;
            CHECK(triwalk::run_forward_closure(ctx, cands[0].cand_V, ctx.unique_targets, cdag, sc, true),
                  "CrossMerge 8B candidate must pass exact acyclic forward closure");
            CHECK(cands[0].cand_V.size() < V.size(),
                  "CrossMerge 8B candidate must strictly reduce value set size");
        }
    }

    // 2. Pattern 8C (Small-multiple bridge v = 3*u + 7) & ceiling safety!
    {
        reg_sched::PuzzleSpec sp;
        sp.starting_values = {7ULL, 11ULL, 13ULL, 500009ULL};
        const uint64_t u = 500009ULL * 11ULL;          // 5500099
        const uint64_t T1 = u + 13ULL;
        // Build v = 3*u + 7 = 16500304 via a 5-op private chain
        const uint64_t b1 = 500009ULL * 13ULL;         // 6500117
        const uint64_t b2 = b1 + b1;                   // 13000234
        const uint64_t b3 = b2 + 500009ULL;            // 13500243
        const uint64_t b4 = 16500304ULL - b3;          // 3000061 (actually make chain exact!)
        (void)b4;
        // Exact 5-op chain for v = 16500304 = 33 * 500009 + 7:
        // c1 = 11+11 = 22, c2 = 22+11 = 33, c3 = 33*500009 = 16500297? Wait that's 4 ops:
        // Make it 5 ops: d1 = 13+13=26, d2 = 26+7=33, d3 = 33*500009=16500297, v = d3+7=16500304!
        const uint64_t d1 = 13ULL + 13ULL;
        const uint64_t d2 = d1 + 7ULL;
        const uint64_t d3 = d2 * 500009ULL;
        const uint64_t v = d3 + 7ULL;                  // 3*u + 7 (cost 3 via {2*u, 3*u, v} vs 4 ops!)
        const uint64_t T2 = v + 11ULL;
        sp.targets = {T1, T2};
        sp.value_limit = T2 + 100ULL;                  // tight ceiling!
        sp.num_registers = 48;

        triwalk::PuzzleContext ctx;
        ctx.init(sp);
        std::vector<uint64_t> V = sp.starting_values;
        V.insert(V.end(), {u, T1, d1, d2, d3, v, T2});

        triwalk::ClosureDag dag;
        triwalk::ClosureScratch sc;
        CHECK(triwalk::run_forward_closure(ctx, V, ctx.unique_targets, dag, sc, false),
              "CrossMerge 8C initial DAG must be valid");
        triwalk::build_dag_children(dag);

        triwalk::CrossMergeScratch cm_sc;
        triwalk::CrossMergeOptions cmo;
        cmo.allow_neutral = false;
        auto cands = triwalk::find_cross_merge_candidates(ctx, dag, cm_sc, cmo);
        CHECK(!cands.empty() && cands[0].net_saving >= 1,
              "CrossMerge 8C must find small-multiple bridge v = 3*u + 7");
        for (const auto& cc : cands) {
            for (uint64_t val : cc.cand_V) {
                CHECK(val >= 1ULL && val <= sp.value_limit,
                      "All CrossMerge values must strictly obey 1 <= val <= value_limit");
            }
            triwalk::ClosureDag cdag;
            CHECK(triwalk::run_forward_closure(ctx, cc.cand_V, ctx.unique_targets, cdag, sc, true),
                  "Every CrossMerge 8C candidate must pass exact forward closure");
        }
    }

    // 3. Pattern 8D (Birthday 4-node shared difference v1 - u1 == v2 - u2, NOT in K U S1!)
    {
        reg_sched::PuzzleSpec sp;
        sp.starting_values = {3ULL, 5ULL, 11ULL, 1000003ULL, 2000003ULL};
        // Pair 1: u1 = 1000003 * 3 = 3000009, v1 = 2000003 * 5 = 10000015 -> diff d = 7000006 (NOT in K U S1!)
        const uint64_t u1 = 1000003ULL * 3ULL;
        const uint64_t v1 = 2000003ULL * 5ULL;
        const uint64_t T1 = u1 + 11ULL;
        const uint64_t T2 = v1 + 11ULL;
        // Pair 2: u2 = 1000003 * 11 = 11000033, v2 = u2 + 7000006 = 18000039
        // Build v2 via bloated 4-op private chain:
        // 18000039 = 1000003 * 18 - 15 -> 18 = 5+5=10, +5=15, +3=18; p = 18*1000003 = 18000054; v2 = p - 15!
        const uint64_t u2 = 1000003ULL * 11ULL;
        const uint64_t T3 = u2 + 3ULL;
        const uint64_t e1 = 5ULL + 5ULL;              // 10
        const uint64_t e2 = e1 + 5ULL;                // 15
        const uint64_t e3 = e2 + 3ULL;                // 18
        const uint64_t e4 = e3 * 1000003ULL;          // 18000054
        const uint64_t v2 = e4 - e2;                  // 18000039 = u2 + (v1 - u1)!
        const uint64_t T4 = v2 * 3ULL;
        sp.targets = {T1, T2, T3, T4};
        sp.value_limit = 10000000000ULL;
        sp.num_registers = 48;

        triwalk::PuzzleContext ctx;
        ctx.init(sp);
        std::vector<uint64_t> V = sp.starting_values;
        V.insert(V.end(), {u1, v1, T1, T2, u2, T3, e1, e2, e3, e4, v2, T4});

        triwalk::ClosureDag dag;
        triwalk::ClosureScratch sc;
        CHECK(triwalk::run_forward_closure(ctx, V, ctx.unique_targets, dag, sc, false),
              "CrossMerge 8D initial DAG must be valid");
        triwalk::build_dag_children(dag);

        triwalk::CrossMergeScratch cm_sc;
        triwalk::CrossMergeOptions cmo;
        cmo.allow_neutral = false;
        cmo.enable_birthday_4node = true;
        cmo.enable_dual_parent = false;
        cmo.max_s1_entries = 0;  // isolate Scan 2's 4-node birthday collision table directly!
        auto cands = triwalk::find_cross_merge_candidates(ctx, dag, cm_sc, cmo);
        bool found_4node = false;
        for (const auto& cc : cands) {
            if (cc.kind == 3 && cc.net_saving >= 2) {
                triwalk::ClosureDag cdag;
                if (triwalk::run_forward_closure(ctx, cc.cand_V, ctx.unique_targets, cdag, sc, true)) {
                    found_4node = true;
                    break;
                }
            }
        }
        CHECK(found_4node, "CrossMerge 8D must discover 4-node birthday parallelogram collision saving >= 2 ops");
    }

    // 4. Pattern 8E (2-node Midpoint H = (u+v)/2 collapse!)
    {
        reg_sched::PuzzleSpec sp;
        sp.starting_values = {3ULL, 7ULL, 11ULL, 100003ULL};
        // H = 100003 * 11 = 1100033 (in S1(K)!), delta = 7 (in K!)
        // u = H - 7 = 1100026, v = H + 7 = 1100040
        // Give BOTH u and v bloated 3-op private cones so combined E(u,v) >= 6 ops,
        // whereas {H, u, v} costs only 3 ops!
        const uint64_t a1 = 100003ULL + 100003ULL;    // 200006
        const uint64_t a2 = a1 + a1;                  // 400012
        const uint64_t a3 = a2 + a2;                  // 800024
        const uint64_t a4 = a3 + a1;                  // 1000030
        const uint64_t a5 = a4 + 100003ULL;           // 1100033 (actually that's H itself! Avoid putting H in V!)
        (void)a5;
        // Build u = 1100026 without H: p1 = 100003 - 7 = 99996? Let's do:
        // u = 1100026 = (100003 + 7)*11 - 84 -> even simpler:
        // p1 = 100003 - 3 = 100000, p2 = p1 * 11 = 1100000, p3 = 11 + 11 = 22? 1100026 = 1100000 + 26:
        // p3 = 11 + 11 = 22? No, p3 = 1100000 + 11 = 1100011, p4 = p3 + 11 = 1100022? +4 no 4.
        // Use 3s and 7s: 26 = 11 + 11 + 4 (no); 26 = 7 + 7 + 7 + 5 (no); 33 - 7 = 26!
        // p1 = 100003 - 3 = 100000, p2 = p1 * 11 = 1100000, p3 = 3 * 11 = 33, p4 = p2 + p3 = 1100033 -> that's H!
        // Instead: u = H - 7 = 1100026 = 1100000 + 11 + 11? Wait: p1 = 100003 - 7 = 99996, p2 = p1 * 11 = 1099956,
        // p3 = 1099956 + 70? 70 = 7*10. Easier: 1100026 = 1099956 + 70; 70 = 7*(3+7)!
        const uint64_t u1 = 100003ULL - 7ULL;         // 99996
        const uint64_t u2 = u1 * 11ULL;               // 1099956
        const uint64_t u3 = 3ULL + 7ULL;              // 10
        const uint64_t u4 = u3 * 7ULL;                // 70
        const uint64_t u = u2 + u4;                   // 1100026 = H - 7!
        // Build v = H + 7 = 1100040 = (100003 + 7)*11 - 70!
        const uint64_t v1 = 100003ULL + 7ULL;         // 100010
        const uint64_t v2 = v1 * 11ULL;               // 1100110
        const uint64_t v = v2 - u4;                   // 1100040 = H + 7!
        const uint64_t T1 = u * 3ULL;
        const uint64_t T2 = v * 3ULL;
        sp.targets = {T1, T2};
        sp.value_limit = 10000000000ULL;
        sp.num_registers = 48;

        triwalk::PuzzleContext ctx;
        ctx.init(sp);
        std::vector<uint64_t> V = sp.starting_values;
        V.insert(V.end(), {u1, u2, u3, u4, u, v1, v2, v, T1, T2});

        triwalk::ClosureDag dag;
        triwalk::ClosureScratch sc;
        CHECK(triwalk::run_forward_closure(ctx, V, ctx.unique_targets, dag, sc, false),
              "CrossMerge 8E initial DAG must be valid");
        triwalk::build_dag_children(dag);

        triwalk::CrossMergeScratch cm_sc;
        triwalk::CrossMergeOptions cmo;
        cmo.allow_neutral = false;
        cmo.enable_birthday_4node = false;
        cmo.enable_dual_parent = true;
        auto cands = triwalk::find_cross_merge_candidates(ctx, dag, cm_sc, cmo);
        bool found_mid = false;
        for (const auto& cc : cands) {
            if (cc.kind == 4 && cc.net_saving >= 2) {
                triwalk::ClosureDag cdag;
                if (triwalk::run_forward_closure(ctx, cc.cand_V, ctx.unique_targets, cdag, sc, true)) {
                    found_mid = true;
                    break;
                }
            }
        }
        CHECK(found_mid, "CrossMerge 8E must collapse dual cones via midpoint H = (u+v)/2");
    }
}

static void test_v4_neutral_walk_ils_and_rrk() {
    // 1. RecentTabuRing O(1) lookup, generation rollover, and clear
    {
        triwalk::detail::RecentTabuRing ring;
        ring.init();
        CHECK(!ring.contains(12345ULL), "empty RecentTabuRing must not contain hash");
        for (uint64_t i = 1; i <= 2500ULL; ++i) ring.push(triwalk::splitmix64(i));
        CHECK(ring.contains(triwalk::splitmix64(2500ULL)), "RecentTabuRing must retain newest hashes");
        CHECK(ring.contains(triwalk::splitmix64(1ULL)), "RecentTabuRing must retain previous generation hashes");
        for (uint64_t i = 2501ULL; i <= 5000ULL; ++i) ring.push(triwalk::splitmix64(i));
        CHECK(!ring.contains(triwalk::splitmix64(1ULL)), "RecentTabuRing must evict hashes older than 2 generations");
        CHECK(ring.contains(triwalk::splitmix64(5000ULL)), "RecentTabuRing must retain latest hash after rollover");
        ring.clear();
        CHECK(!ring.contains(triwalk::splitmix64(5000ULL)), "clear() must empty RecentTabuRing");
    }

    // 2. Cone concentration & sorted symmetric difference helpers
    {
        auto c1 = triwalk::detail::compute_cone_concentration({3, 3, 3});
        auto c2 = triwalk::detail::compute_cone_concentration({1, 3, 5});
        CHECK(c1.first == 3 && c1.second == 27, "balanced cone concentration check");
        CHECK(c2.first == 5 && c2.second == 35 && c2.second > c1.second,
              "concentrated cones must have strictly higher sum-of-squares concentration");
        const std::vector<uint64_t> a = {1, 3, 5, 7, 9};
        const std::vector<uint64_t> b = {1, 3, 6, 8, 9};
        CHECK(triwalk::detail::sorted_sym_diff_count(a, b) == 4, "sorted_sym_diff_count must equal 4");
    }

    // 3. Full v4 integration test (Move 8 CrossMerge + Neutral-Walk/ILS rollback safety + Move 9 R&R-K)
    //    on real Wave 7 puzzle (scored_0661) if present, plus synthetic 4-target shared cluster!
    {
        triwalk::PuzzleRecord pz;
        pz.id = "synth_v4_rrk";
        pz.family = "shared";
        pz.spec.starting_values = {3ULL, 7ULL, 11ULL, 19ULL};
        // 4 targets clustered around H = 19 * 11 * 7 = 1463 -> 1463 * 1463 = 2140369
        const uint64_t H = 1463ULL * 1463ULL;
        pz.spec.targets = {H - 19ULL, H + 11ULL, H * 3ULL - 7ULL, H * 7ULL + 3ULL};
        pz.spec.value_limit = 1000000000ULL;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = pz.id;
        pz.verifier_puzzle.registers = pz.spec.num_registers;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(pz.spec.value_limit);
        for (uint64_t v : pz.spec.starting_values) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : pz.spec.targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

        triwalk::EngineConfig cfg;
        cfg.seconds_per_puzzle = 1.6;
        cfg.enable_cross_merge = true;
        cfg.enable_ils = true;
        cfg.enable_rrk = true;
        cfg.seed = 2026ULL;
        auto out = triwalk::solve_puzzle(pz, nullptr, cfg, 2026ULL);
        CHECK(out.stats.valid && out.verify.valid && out.verify.peak_live_regs <= 48,
              "v4 synthetic 4-target solve must pass dual verify");
        CHECK(out.stats.cross_merge_tries > 0, "Move 8 CrossMerge must execute in v4 solve");
        CHECK(out.stats.rrk_tries > 0, "Move 9 R&R-K must execute on 4-target puzzle");
    }

    std::string pcsv = "/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data/puzzles.csv";
    std::string init_csv = "/home/cataluna84/Documents/Workspace/santa_2026_kaggle/submissions/cleanroom_wave7_current.csv";
    if (std::filesystem::exists(pcsv) && std::filesystem::exists(init_csv)) {
        std::vector<triwalk::PuzzleRecord> recs;
        std::unordered_map<std::string, std::size_t> id_map;
        std::string err;
        CHECK(triwalk::load_puzzles_csv(pcsv, recs, id_map, err), "load puzzles.csv for v4 test");
        std::unordered_map<std::string, std::vector<reg_sched::Instruction>> init_progs;
        CHECK(triwalk::load_init_programs(init_csv, init_progs, err), "load wave7 init for v4 test");

        if (id_map.count("scored_0661") && init_progs.count("scored_0661")) {
            const auto& pz = recs[id_map["scored_0661"]];
            const auto& inc_prog = init_progs["scored_0661"];
            triwalk::EngineConfig cfg;
            cfg.seconds_per_puzzle = 4.0;
            cfg.enable_cross_merge = true;
            cfg.enable_ils = true;
            cfg.enable_rrk = true;
            cfg.seed = 2026ULL;
            auto out = triwalk::solve_puzzle(pz, &inc_prog, cfg, 2026ULL);
            CHECK(out.stats.valid && out.verify.valid && out.verify.peak_live_regs <= 48,
                  "v4 solve_puzzle on scored_0661 W7 must pass dual verify with peak <= 48");
            CHECK(out.stats.best_length <= static_cast<int>(inc_prog.size()),
                  "v4 ILS rollback safety: best_length must never regress Wave 7 init");
            CHECK(out.stats.cross_merge_tries > 0 && out.stats.rrk_tries > 0,
                  "v4 Move 8 CrossMerge and Move 9 R&R-K must fire on scored_0661");
        }
    }
}

static void test_v5_hub_insert_and_d2_local() {
    // 1. Move 10: Brand-new shared hub discovery (exact/shifted GCD + CF) & cone compression
    {
        triwalk::PuzzleContext ctx;
        reg_sched::PuzzleSpec spec;
        spec.starting_values = {3ULL, 5ULL, 7ULL, 11ULL, 13ULL};
        // Non-existent hub H = 13 * 11 * 7 = 1001 -> H2 = 1001 * 5 = 5005 (not in K!)
        // Wait: make H = (13 * 11) + 7 = 150? No, make H = 13 * 11 * 7 + 5 = 1006, 2-op from {13,11,7,5} -> wait 3-op: 143, 1001, 1006
        // Better: H = 13 * 11 = 143 (1-op S1!) -> 143^2 = 20449 (2-op D2_local!)
        // Let targets share H = 20449: T1 = 3*H + 5, T2 = 5*H - 7, T3 = 7*H + 11, T4 = 11*H - 3
        const uint64_t H = 143ULL * 143ULL;  // 20449 (not in K, 2-op from K={3,5,7,11,13}!)
        const uint64_t T1 = 3ULL * H + 5ULL;
        const uint64_t T2 = 5ULL * H - 7ULL;
        const uint64_t T3 = 7ULL * H + 11ULL;
        const uint64_t T4 = 11ULL * H - 3ULL;
        spec.targets = {T1, T2, T3, T4};
        spec.value_limit = 1000000000ULL;
        spec.num_registers = 48;
        ctx.init(spec);

        // Build an intentionally unshared 4-cone value set (each target built independently via 3-4 private ops)
        // T1 = 61352: 11*13=143 -> no, avoid 143! Build via 5*7=35, 35*13=455, ...
        // Actually build each target via its own private binary chain so H is NOT in cur_V!
        auto build_chain = [&](uint64_t tv, std::vector<uint64_t>& V) {
            // Simple valid ops from {3,5,7,11,13} without hitting H=20449:
            // Use 1 = 11 - 10? Let's put 2 = 5 - 3, 1 = 3 - 2 in V so binary chain is always valid!
            std::vector<uint64_t> bits;
            uint64_t x = tv;
            while (x > 13ULL) {
                bits.push_back(x);
                if ((x & 1ULL) == 0ULL) x >>= 1;
                else x -= 1ULL;
            }
            for (auto it = bits.rbegin(); it != bits.rend(); ++it) V.push_back(*it);
        };
        std::vector<uint64_t> cur_V = {1ULL, 2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 4ULL, 6ULL, 8ULL, 9ULL, 10ULL, 12ULL};
        build_chain(T1, cur_V);
        build_chain(T2, cur_V);
        build_chain(T3, cur_V);
        build_chain(T4, cur_V);
        std::sort(cur_V.begin(), cur_V.end());
        cur_V.erase(std::unique(cur_V.begin(), cur_V.end()), cur_V.end());

        triwalk::ClosureScratch sc;
        CHECK(triwalk::quench_value_set(ctx, cur_V, sc, nullptr, false),
              "v5 Move 10 synthetic unshared value set must quench validly");
        CHECK(std::find(cur_V.begin(), cur_V.end(), H) == cur_V.end(),
              "v5 Move 10 synthetic cur_V must not initially contain brand-new hub H");

        auto tc = triwalk::compute_target_exclusive_costs(ctx, cur_V, sc);
        triwalk::PoolIndex pi;
        triwalk::FullDagFactorIndex ff;
        triwalk::FastRng rng(5001ULL);
        triwalk::HubInsertOptions hio;
        hio.max_targets_per_hub = 6;
        hio.max_hubs_to_try = 8;
        hio.max_hub_build_cost = 4;
        hio.allow_neutral = false;
        hio.enable_d2_local = true;
        auto cands = triwalk::find_hub_insert_candidates(ctx, cur_V, tc, hio, sc, pi, ff, rng);
        CHECK(!cands.empty() && cands[0].net_saving >= 4,
              "Move 10 find_hub_insert_candidates must discover brand-new shared hub and compress >= 4 ops");
        if (!cands.empty()) {
            triwalk::ClosureDag cdag;
            CHECK(triwalk::run_forward_closure(ctx, cands[0].cand_V, ctx.unique_targets, cdag, sc, true),
                  "Move 10 candidate value set must pass exact Horn-SAT forward closure");
        }
    }

    // 2. Move 12: Compact D2_local witness oracle (<= 16,384 entries, hash caching, 2-op/3-op witnesses)
    {
        triwalk::PuzzleContext ctx;
        reg_sched::PuzzleSpec spec;
        spec.starting_values = {3ULL, 7ULL, 11ULL, 19ULL};
        // S1: 19*11 = 209; D2_local: 209*7 = 1463; 3-op target: 1463 + 3 = 1466
        spec.targets = {1463ULL, 1466ULL};
        spec.value_limit = 1000000000ULL;
        spec.num_registers = 48;
        ctx.init(spec);

        triwalk::PoolIndex pi;
        pi.build(ctx, spec.starting_values, spec.targets);
        pi.ensure_d2_local(nullptr, 16384);
        CHECK(pi.has_d2_local && pi.D2_local_map.count > 0 && pi.D2_local_map.count <= 16384,
              "D2_local must populate compact table <= 16384 entries");
        uint64_t u2 = 0ULL;
        CHECK(pi.in_D2_local(1463ULL, u2) && pi.in_S1(u2),
              "D2_local must contain 1463 = (19*11)*7 with S1 witness");

        // Rebuild with enable_d2_mitm=false and enable_d2_local=true must find 2-op and 3-op witnesses!
        triwalk::FastRng rng(5002ULL);
        triwalk::RebuildOptions ro;
        ro.max_cost = 3;
        ro.enable_d2_mitm = false;
        ro.enable_d2_local = true;
        ro.enable_layer4 = false;
        ro.enable_beam = false;
        auto c2 = triwalk::rebuild_single_target(pi, 1463ULL, ro, nullptr, rng);
        CHECK(!c2.empty() && c2[0].cost() == 2,
              "D2_local must solve 2-op target 1463 with enable_d2_mitm=false");
        auto c3 = triwalk::rebuild_single_target(pi, 1466ULL, ro, nullptr, rng);
        CHECK(!c3.empty() && c3[0].cost() == 3,
              "D2_local must solve 3-op target 1466 = 1463+3 with enable_d2_mitm=false");

        // Peak-48 Decompression lexicographic tie-breaking
        triwalk::detail::PeakProfile pa{48, 5, 2};
        triwalk::detail::PeakProfile pb{48, 7, 1};
        triwalk::detail::PeakProfile pc{48, 5, 1};
        triwalk::detail::PeakProfile pd{44, 0, 0};
        triwalk::detail::PeakProfile pe{44, 3, 0};
        CHECK(triwalk::detail::is_peak_lex_better(100, pa, 100, pb, 48),
              "Peak-48 lex must prefer fewer near_peak_steps at peak=48");
        CHECK(triwalk::detail::is_peak_lex_better(100, pc, 100, pa, 48),
              "Peak-48 lex must break near_peak ties by fewer at_peak_steps");
        CHECK(!triwalk::detail::is_peak_lex_better(100, pd, 100, pe, 48),
              "Peak-48 lex must NOT trigger when peak_live < num_regs - 1");
    }
}

static void test_v5_memetic_crossover_and_backbone_rrk() {
    // 1. Move 11: Multi-Parent Exact Sub-DAG Memetic Crossover beats both parents strictly!
    {
        triwalk::PuzzleRecord pz;
        pz.id = "synth_v5_memetic";
        pz.family = "mixed";
        pz.spec.starting_values = {2ULL, 3ULL, 5ULL, 7ULL};
        // Low pair: 1000000 (10^6: 10=2*5, 100=10*10, 1000=100*10, 1000000=1000*1000 -> 4 ops) & 1000003 (+3 -> 5 ops)
        // High pair: 5764801 (7^8: 49=7^2, 2401=49^2, 5764801=2401^2 -> 3 ops) & 5764806 (+5 -> 4 ops)
        // Optimal combined = 9 ops!
        pz.spec.targets = {1000000ULL, 1000003ULL, 5764801ULL, 5764806ULL};
        pz.spec.value_limit = 100000000ULL;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = pz.id;
        pz.verifier_puzzle.registers = 48;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(pz.spec.value_limit);
        for (uint64_t v : pz.spec.starting_values) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : pz.spec.targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);
        triwalk::ClosureScratch sc;

        auto push_bin_chain = [](uint64_t target, std::vector<uint64_t>& V) {
            V.push_back(1ULL);  // 3 - 2
            std::vector<uint64_t> seq;
            uint64_t x = target;
            while (x > 7ULL) {
                seq.push_back(x);
                if ((x & 1ULL) == 0ULL) x >>= 1;
                else x -= 1ULL;
            }
            for (auto it = seq.rbegin(); it != seq.rend(); ++it) V.push_back(*it);
        };

        // Parent A: optimal 5-op cone for {1000000, 1000003}, bloated binary chain (~25 ops) for {5764801, 5764806}
        std::vector<uint64_t> V_A = {2ULL, 3ULL, 5ULL, 7ULL, 10ULL, 100ULL, 1000ULL, 1000000ULL, 1000003ULL};
        push_bin_chain(5764801ULL, V_A);
        V_A.push_back(5764806ULL);

        // Parent B: optimal 4-op cone for {5764801, 5764806}, bloated binary chain (~22 ops) for {1000000, 1000003}
        std::vector<uint64_t> V_B = {2ULL, 3ULL, 5ULL, 7ULL, 49ULL, 2401ULL, 5764801ULL, 5764806ULL};
        push_bin_chain(1000000ULL, V_B);
        V_B.push_back(1000003ULL);

        CHECK(triwalk::quench_value_set(ctx, V_A, sc, nullptr, false), "Parent A must quench validly");
        CHECK(triwalk::quench_value_set(ctx, V_B, sc, nullptr, false), "Parent B must quench validly");
        auto sA = reg_sched::try_schedule_48(ctx.spec, V_A, 0, 101ULL);
        auto sB = reg_sched::try_schedule_48(ctx.spec, V_B, 0, 102ULL);
        CHECK(sA.feasible && sA.verified && sB.feasible && sB.verified,
              "Both memetic parents must schedule cleanly under 48 regs");

        auto tA = triwalk::trace_parent_program(ctx, sA.program);
        auto tB = triwalk::trace_parent_program(ctx, sB.program);
        CHECK(tA.valid && tB.valid, "trace_parent_program must succeed on both parents");
        CHECK(tA.raw_len >= 18 && tB.raw_len >= 18, "both synthetic parents should have >= 18 ops");

        triwalk::MemeticCrossOptions mopts;
        mopts.num_subset_trials = 6;
        mopts.max_returned = 6;
        mopts.max_len_slack = 4;
        triwalk::FastRng rng(5003ULL);
        auto offspring = triwalk::generate_memetic_offspring(ctx, {tA, tB}, mopts, sc, rng);
        CHECK(!offspring.empty(), "generate_memetic_offspring must produce valid offspring");
        if (!offspring.empty()) {
            const int min_par = std::min(tA.raw_len, tB.raw_len);
            CHECK(offspring[0].raw_len == 9 && offspring[0].raw_len < min_par,
                  "Memetic crossover must combine best low/high cones into optimal 9-op offspring");
            auto sOff = reg_sched::try_schedule_48(ctx.spec, offspring[0].values, 0, 103ULL);
            CHECK(sOff.feasible && sOff.verified && sOff.num_instructions == 9,
                  "Memetic offspring must dual-verify at 9 instructions");
        }

        // Also test solve_puzzle with pool_programs parameter!
        std::vector<std::vector<reg_sched::Instruction>> pool = {sB.program};
        triwalk::EngineConfig cfg;
        cfg.seconds_per_puzzle = 1.2;
        cfg.enable_memetic = true;
        cfg.seed = 5004ULL;
        auto out = triwalk::solve_puzzle(pz, &sA.program, cfg, 5004ULL, &pool);
        CHECK(out.stats.valid && out.verify.valid && out.stats.best_length <= 9,
              "solve_puzzle with pool_programs must find <= 9 ops via Move 11");
        CHECK(out.stats.memetic_offspring > 0 && out.stats.memetic_won,
              "solve_puzzle must record memetic_offspring and memetic_won");
    }

    // 2. Move 13: Deep K=4..6 Shared-Backbone R&R full integration test on 6-target shared puzzle
    {
        triwalk::PuzzleRecord pz;
        pz.id = "synth_v5_backbone6";
        pz.family = "shared";
        pz.spec.starting_values = {3ULL, 5ULL, 7ULL, 11ULL, 13ULL};
        const uint64_t H = 13ULL * 11ULL * 7ULL;  // 1001
        const uint64_t H2 = H * H;                // 1002001
        pz.spec.targets = {
            H2 - 13ULL, H2 + 11ULL, H2 * 3ULL + 7ULL,
            H2 * 5ULL - 3ULL, H2 * 7ULL + 5ULL, H2 * 11ULL - 7ULL
        };
        pz.spec.value_limit = 100000000000ULL;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = pz.id;
        pz.verifier_puzzle.registers = 48;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(pz.spec.value_limit);
        for (uint64_t v : pz.spec.starting_values) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : pz.spec.targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

        triwalk::EngineConfig cfg;
        cfg.seconds_per_puzzle = 2.0;
        cfg.enable_hub_insert = true;
        cfg.enable_memetic = true;
        cfg.enable_d2_local = true;
        cfg.enable_peak48_decomp = true;
        cfg.enable_backbone_rrk = true;
        cfg.seed = 5005ULL;
        auto out = triwalk::solve_puzzle(pz, nullptr, cfg, 5005ULL);
        CHECK(out.stats.valid && out.verify.valid && out.verify.peak_live_regs <= 48,
              "v5 6-target shared-backbone solve must pass dual verify with peak <= 48");
        CHECK(out.stats.hub_insert_tries > 0, "Move 10 Hub-Insert must fire in v5 solve");
        CHECK(out.stats.backbone_rrk_tries > 0, "Move 13 Backbone R&R must fire on 6-target shared puzzle");
    }
}

static void test_v6_mitm3_off1xoff1_exactdiv_and_bilinear() {
    // 1. Exact-Division 3-op Off1 x Off1 MITM: T = (4036 * 8104) / (13 + 19) = 1022117
    {
        triwalk::PuzzleContext ctx;
        reg_sched::PuzzleSpec sp;
        sp.starting_values = {13ULL, 19ULL, 4036ULL, 8104ULL};
        sp.targets = {1022117ULL};
        sp.value_limit = 50000000ULL;
        sp.num_registers = 48;
        ctx.init(sp);

        triwalk::Mitm3Table mt;
        mt.build(ctx, sp.starting_values, {1022117ULL});
        std::vector<triwalk::Mitm3Candidate> cands;
        CHECK(mt.solve_target(1022117ULL, 3, nullptr, false, cands, 4) && !cands.empty(),
              "Move 14 Mitm3Table must solve exact-div Off1xOff1 target 1022117 in <= 3 ops");
        if (!cands.empty()) {
            CHECK(cands[0].cost() == 3 && cands[0].kind == 5,
                  "Move 14 exact-div Off1xOff1 must find 3-op exact division (kind == 5)");
            std::vector<uint64_t> V = sp.starting_values;
            V.insert(V.end(), cands[0].added.begin(), cands[0].added.end());
            auto sr = reg_sched::try_schedule_48(sp, V, 0, 6001ULL);
            CHECK(sr.feasible && sr.verified && sr.num_instructions == 3,
                  "Move 14 exact-div Off1xOff1 candidate must schedule & verify in 3 ops");
        }

        // Ceiling guard: lower value_limit below 32707744 => MUST reject overflowing exact-div!
        sp.value_limit = 30000000ULL;
        ctx.init(sp);
        mt.build(ctx, sp.starting_values, {1022117ULL});
        cands.clear();
        bool found_under_cap = mt.solve_target(1022117ULL, 3, nullptr, false, cands, 4);
        bool all_within_limit = true;
        for (const auto& cc : cands) {
            for (uint64_t v : cc.added) {
                if (v == 0ULL || v > sp.value_limit) all_within_limit = false;
            }
        }
        CHECK(all_within_limit && !found_under_cap,
              "Move 14 exact-div must strictly respect value_limit ceiling guard");
    }

    // 2. 50-bit Scale-Matched Bilinear T = q * x + r (q in D1, r in V => 3 ops!)
    {
        triwalk::PuzzleContext ctx;
        reg_sched::PuzzleSpec sp;
        sp.starting_values = {3ULL, 5ULL, 7ULL, 1000003ULL, 1000000007ULL};
        const uint64_t q = 1000003ULL + 7ULL;
        const uint64_t T = q * 1000000007ULL + 5ULL;  // ~50-bit target
        sp.targets = {T};
        sp.value_limit = (1ULL << 60);
        sp.num_registers = 48;
        ctx.init(sp);

        triwalk::Mitm3Table mt;
        mt.build(ctx, sp.starting_values, {T});
        std::vector<triwalk::Mitm3Candidate> cands;
        CHECK(mt.solve_target(T, 3, nullptr, false, cands, 4) && !cands.empty() && cands[0].cost() == 3,
              "Move 14 bilinear must solve 50-bit T = q*x + r in 3 ops");
        if (!cands.empty()) {
            std::vector<uint64_t> V = sp.starting_values;
            V.insert(V.end(), cands[0].added.begin(), cands[0].added.end());
            auto sr = reg_sched::try_schedule_48(sp, V, 0, 6002ULL);
            CHECK(sr.feasible && sr.verified && sr.num_instructions == 3,
                  "Move 14 50-bit bilinear candidate must verify in 3 ops");
        }
    }

    // 3. Standalone Move 14 Mid-Tree Internal-Node Compression preserving downstream targets
    {
        triwalk::PuzzleRecord pz;
        pz.id = "synth_v6_mitm3_midtree";
        pz.family = "mixed";
        pz.spec.starting_values = {13ULL, 19ULL, 4036ULL, 8104ULL};
        const uint64_t U = 1022117ULL;
        pz.spec.targets = {U + 13ULL, U + 19ULL};
        pz.spec.value_limit = 50000000ULL;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = pz.id;
        pz.verifier_puzzle.registers = 48;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(pz.spec.value_limit);
        for (uint64_t v : pz.spec.starting_values) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : pz.spec.targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);
        // Bloated internal chain for U: 1=13/13, 2, 4, ..., binary chain to U (> 20 ops!)
        std::vector<uint64_t> V = pz.spec.starting_values;
        V.push_back(1ULL);
        V.push_back(2ULL);
        std::vector<uint64_t> seq;
        uint64_t x = U;
        while (x > 2ULL) {
            seq.push_back(x);
            if ((x & 1ULL) == 0ULL) x >>= 1;
            else x -= 1ULL;
        }
        for (auto it = seq.rbegin(); it != seq.rend(); ++it) V.push_back(*it);
        V.push_back(U + 13ULL);
        V.push_back(U + 19ULL);

        triwalk::ClosureScratch sc;
        CHECK(triwalk::quench_value_set(ctx, V, sc, nullptr, false), "Initial midtree V must quench");
        const int before_ops = triwalk::non_start_count(ctx, V);
        triwalk::ClosureDag dag;
        CHECK(triwalk::run_forward_closure(ctx, V, ctx.unique_targets, dag, sc, false), "Closure must succeed");
        triwalk::build_dag_children(dag);

        triwalk::Mitm3Table mt;
        triwalk::FastRng rng(6003ULL);
        auto mvs = triwalk::find_mitm3_midtree_moves(ctx, dag, mt, rng, false, 16, 4);
        CHECK(!mvs.empty() && mvs[0].net_saving() >= 5,
              "Move 14 find_mitm3_midtree_moves must compress internal mid-tree node by >= 5 ops");
        if (!mvs.empty()) {
            std::vector<uint64_t> cV = mvs[0].cand_V;
            CHECK(triwalk::quench_value_set(ctx, cV, sc, nullptr, false), "Move 14 cand_V must quench");
            auto sr = reg_sched::try_schedule_48(pz.spec, cV, 0, 6004ULL);
            auto dv = triwalk::strict_verify_program(pz, sr.program);
            CHECK(sr.feasible && dv.valid && dv.peak_live_regs <= 48 && dv.length <= before_ops - 5,
                  "Move 14 compressed mid-tree program must strictly dual-verify with <= 48 regs");
        }
    }
}

static void test_v6_internal_lll_shared_hub() {
    // Hidden shared hub H = 1009 * 1013 = 1022117 (1 op in D1(V_prefix))
    // Cluster of 3 targets with non-zero remainders (no trivial common divisor = H):
    //   T1 = 3*H + 7, T2 = 5*H - 11, T3 = 7*H + 13
    triwalk::PuzzleRecord pz;
    pz.id = "synth_v6_internal_lll";
    pz.family = "shared";
    pz.spec.starting_values = {3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 1009ULL, 1013ULL};
    const uint64_t H = 1009ULL * 1013ULL;  // 1022117
    const uint64_t T1 = 3ULL * H + 7ULL;   // 3066358
    const uint64_t T2 = 5ULL * H - 11ULL;  // 5110574
    const uint64_t T3 = 7ULL * H + 13ULL;  // 7154832
    pz.spec.targets = {T1, T2, T3};
    pz.spec.value_limit = 1000000000ULL;
    pz.spec.num_registers = 48;
    pz.verifier_puzzle.id = pz.id;
    pz.verifier_puzzle.registers = 48;
    pz.verifier_puzzle.value_limit = static_cast<int64_t>(pz.spec.value_limit);
    for (uint64_t v : pz.spec.starting_values) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
    for (uint64_t v : pz.spec.targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

    triwalk::PuzzleContext ctx;
    ctx.init(pz.spec);

    // Build bloated independent binary chains for T1, T2, T3 WITHOUT H
    std::vector<uint64_t> V = pz.spec.starting_values;
    V.push_back(1ULL);
    V.push_back(2ULL);
    auto push_bin = [&](uint64_t target) {
        std::vector<uint64_t> seq;
        uint64_t x = target;
        while (x > 2ULL) {
            seq.push_back(x);
            if ((x & 1ULL) == 0ULL) x >>= 1;
            else x -= 1ULL;
        }
        for (auto it = seq.rbegin(); it != seq.rend(); ++it) V.push_back(*it);
    };
    push_bin(T1);
    push_bin(T2);
    push_bin(T3);

    triwalk::ClosureScratch sc;
    CHECK(triwalk::quench_value_set(ctx, V, sc, nullptr, false), "Initial LLL test V must quench");
    const int before_ops = triwalk::non_start_count(ctx, V);
    triwalk::ClosureDag dag;
    CHECK(triwalk::run_forward_closure(ctx, V, ctx.unique_targets, dag, sc, false), "Closure must succeed");
    triwalk::build_dag_children(dag);

    triwalk::Mitm3Table mt;
    triwalk::FastRng rng(6005ULL);
    auto mvs = triwalk::find_internal_lll_hub_moves(ctx, dag, mt, rng, false, 6, 4);
    CHECK(!mvs.empty() && mvs[0].net_saving() >= 5,
          "Move 15 internal LLL hub discovery must find shared hub H and compress >= 5 ops");
    if (!mvs.empty()) {
        std::vector<uint64_t> cV = mvs[0].cand_V;
        CHECK(triwalk::quench_value_set(ctx, cV, sc, nullptr, false), "Move 15 cand_V must quench");
        auto sr = reg_sched::try_schedule_48(pz.spec, cV, 0, 6006ULL);
        auto dv = triwalk::strict_verify_program(pz, sr.program);
        CHECK(sr.feasible && dv.valid && dv.peak_live_regs <= 48 && dv.length < before_ops,
              "Move 15 LLL-rewired program must strictly dual-verify shorter with <= 48 regs");
    }
}

static void test_v6_midtree_dominator_rr_and_integration() {
    // 1. Move 16: Rip connected 2-node bloated internal sub-DAG {h1, h2} feeding 3-node frontier F
    //    which in turn feeds 3 downstream targets; rewire F via shared hub H_new = 1009 * 1013!
    {
        triwalk::PuzzleRecord pz;
        pz.id = "synth_v6_midtree_rr";
        pz.family = "multiplicative";
        pz.spec.starting_values = {3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 1009ULL, 1013ULL};
        const uint64_t H = 1009ULL * 1013ULL;  // 1022117
        const uint64_t F1 = H * 3ULL;
        const uint64_t F2 = H * 5ULL;
        const uint64_t F3 = H * 7ULL;
        pz.spec.targets = {F1 + 3ULL, F2 + 5ULL, F3 + 7ULL};
        pz.spec.value_limit = 1000000000ULL;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = pz.id;
        pz.verifier_puzzle.registers = 48;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(pz.spec.value_limit);
        for (uint64_t v : pz.spec.starting_values) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : pz.spec.targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);

        // Build bloated sub-DAG: h0 -> h1 -> h2 -> {F1, F2, F3} -> targets (without direct 1009*1013!)
        // Use bad hub h2 = H - 1 = 1022116 built via binary chain, so F1 = 3*h2 + 3, F2 = 5*h2 + 5, F3 = 7*h2 + 7!
        const uint64_t bad_h = H - 1ULL;  // 1022116
        std::vector<uint64_t> V = pz.spec.starting_values;
        V.push_back(1ULL);
        V.push_back(2ULL);
        std::vector<uint64_t> seq;
        uint64_t x = bad_h;
        while (x > 2ULL) {
            seq.push_back(x);
            if ((x & 1ULL) == 0ULL) x >>= 1;
            else x -= 1ULL;
        }
        for (auto it = seq.rbegin(); it != seq.rend(); ++it) V.push_back(*it);
        V.push_back(bad_h * 3ULL);
        V.push_back(F1);
        V.push_back(bad_h * 5ULL);
        V.push_back(F2);
        V.push_back(bad_h * 7ULL);
        V.push_back(F3);
        V.push_back(F1 + 3ULL);
        V.push_back(F2 + 5ULL);
        V.push_back(F3 + 7ULL);

        triwalk::ClosureScratch sc;
        CHECK(triwalk::quench_value_set(ctx, V, sc, nullptr, false), "Initial midtree R&R V must quench");
        const int before_ops = triwalk::non_start_count(ctx, V);
        triwalk::ClosureDag dag;
        CHECK(triwalk::run_forward_closure(ctx, V, ctx.unique_targets, dag, sc, false), "Closure must succeed");
        triwalk::build_dag_children(dag);

        triwalk::Mitm3Table mt;
        triwalk::FastRng rng(6007ULL);
        auto mvs = triwalk::find_midtree_rr_moves(ctx, dag, mt, rng, false, 12, 4);
        CHECK(!mvs.empty() && mvs[0].net_saving() >= 3,
              "Move 16 mid-tree R&R must rip bad internal hub & compress frontier by >= 3 ops");
        if (!mvs.empty()) {
            std::vector<uint64_t> cV = mvs[0].cand_V;
            CHECK(triwalk::quench_value_set(ctx, cV, sc, nullptr, false), "Move 16 cand_V must quench");
            auto sr = reg_sched::try_schedule_48(pz.spec, cV, 0, 6008ULL);
            auto dv = triwalk::strict_verify_program(pz, sr.program);
            CHECK(sr.feasible && dv.valid && dv.peak_live_regs <= 48 && dv.length <= before_ops - 3,
                  "Move 16 rewired program must strictly dual-verify shorter with <= 48 regs");
        }
    }

    // 2. Full Triwalk v6 solve_puzzle integration verifying Move 14/15/16 telemetry & dual verification
    {
        triwalk::PuzzleRecord pz;
        pz.id = "synth_v6_full_integration";
        pz.family = "shared";
        pz.spec.starting_values = {3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL};
        const uint64_t H = 13ULL * 17ULL * 11ULL;  // 2431
        const uint64_t H2 = H * H;
        pz.spec.targets = {
            H2 - 13ULL, H2 + 11ULL, H2 * 3ULL + 7ULL,
            H2 * 5ULL - 3ULL, H2 * 7ULL + 5ULL, H2 * 11ULL - 17ULL
        };
        pz.spec.value_limit = 100000000000ULL;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = pz.id;
        pz.verifier_puzzle.registers = 48;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(pz.spec.value_limit);
        for (uint64_t v : pz.spec.starting_values) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : pz.spec.targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

        triwalk::EngineConfig cfg;
        cfg.seconds_per_puzzle = 1.5;
        cfg.enable_mitm3 = true;
        cfg.enable_internal_lll = true;
        cfg.enable_midtree_rr = true;
        cfg.seed = 6009ULL;
        auto out = triwalk::solve_puzzle(pz, nullptr, cfg, 6009ULL);
        CHECK(out.stats.valid && out.verify.valid && out.verify.peak_live_regs <= 48,
              "Triwalk v6 full integration must pass dual verify with peak <= 48");
        CHECK(out.stats.mitm3_tries > 0, "Move 14 mitm3 must fire in v6 solve");
        CHECK(out.stats.illl_tries > 0, "Move 15 illl must fire in v6 solve");
        CHECK(out.stats.mtrr_tries > 0, "Move 16 mtrr must fire in v6 solve");
    }
}

// ============================================================================
// Test 20: Triwalk v7 — FastDiv64, Implicit Exact-D2(V_rem) Oracle, Move 17A/17B/17C,
//          Liveness-Aware Multi-Hit Ranking, and Full Engine Integration
// ============================================================================
static void test_v7_exact_d2_bilin_oracle_and_moves() {
    // 1. Exhaustive edge-case + randomized exactness of FastDiv64
    {
        const uint64_t edge_vs[] = {
            1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 7ULL, 8ULL, 15ULL, 16ULL, 64ULL,
            1009ULL, 65536ULL, 1048583ULL, (1ULL << 31), (1ULL << 31) - 1ULL,
            (1ULL << 40) + 17ULL, (1ULL << 59), (1ULL << 60), (1ULL << 63),
            std::numeric_limits<uint64_t>::max()
        };
        triwalk::FastRng rng(7001ULL);
        bool all_ok = true;
        for (uint64_t v : edge_vs) {
            const triwalk::FastDiv64 fd = triwalk::FastDiv64::make(v);
            const uint64_t qs[] = {
                0ULL, 1ULL, v, (v <= (std::numeric_limits<uint64_t>::max() >> 1)) ? (v * 2ULL) : v,
                (v > 1ULL) ? (v - 1ULL) : 1ULL,
                (v < std::numeric_limits<uint64_t>::max()) ? (v + 1ULL) : v,
                std::numeric_limits<uint64_t>::max()
            };
            for (uint64_t q : qs) {
                uint64_t got = 0;
                const bool ok = fd.divides(q, got);
                const bool exp = (q % v) == 0ULL;
                if (ok != exp || (ok && got != (q / v))) all_ok = false;
            }
            for (int r = 0; r < 120; ++r) {
                const uint64_t max_mult = std::numeric_limits<uint64_t>::max() / v;
                const uint64_t mult = (r % 2 == 0)
                    ? ((v == 1ULL) ? rng.next_u64() : (rng.next_u64() % (max_mult + 1ULL)))
                    : 0ULL;
                const uint64_t q = (r % 2 == 0) ? (mult * v) : rng.next_u64();
                uint64_t got = 0;
                const bool ok = fd.divides(q, got);
                const bool exp = (q % v) == 0ULL;
                if (ok != exp || (ok && got != (q / v))) all_ok = false;
            }
        }
        CHECK(all_ok, "FastDiv64 must match exact uint64_t % and / on all edge and random cases");
    }

    // 2. 100% Exact Agreement of Implicit in_D2_exact against Brute-Force Materialized D2(V)
    {
        triwalk::PuzzleRecord pz;
        pz.id = "synth_v7_d2_oracle_exact";
        pz.spec.starting_values = {3ULL, 5ULL, 12ULL, 19ULL, 36ULL};
        pz.spec.targets = {1000ULL};
        pz.spec.value_limit = 200000ULL;
        pz.spec.num_registers = 48;
        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);

        const std::vector<uint64_t> pool = {3ULL, 5ULL, 12ULL, 19ULL, 36ULL, 47ULL};
        triwalk::ExactD2Index ed2;
        ed2.build(ctx, pool);

        // Brute-force S1 and D2 over the exact same pool
        std::unordered_set<uint64_t> k_bf(pool.begin(), pool.end());
        std::unordered_set<uint64_t> s1_bf;
        const uint64_t L = ctx.value_limit;
        if (!k_bf.count(1ULL)) s1_bf.insert(1ULL);
        auto add_s1 = [&](uint64_t z) {
            if (z >= 1ULL && z <= L && !k_bf.count(z)) s1_bf.insert(z);
        };
        for (uint64_t a : pool) {
            for (uint64_t b : pool) {
                if (a <= L - b) add_s1(a + b);
                if (a > b) add_s1(a - b);
                if (static_cast<triwalk::u128>(a) * b <= L) add_s1(a * b);
                if (b >= 2ULL && a >= b && (a % b) == 0ULL) add_s1(a / b);
            }
        }
        CHECK(ed2.S1_set.count == s1_bf.size(), "ExactD2Index S1 cardinality must match brute-force S1");

        std::unordered_set<uint64_t> d2_bf;
        auto add_d2 = [&](uint64_t z) {
            if (z >= 1ULL && z <= L && !k_bf.count(z) && !s1_bf.count(z)) d2_bf.insert(z);
        };
        for (uint64_t d1 : s1_bf) {
            if (d1 <= L - d1) add_d2(d1 + d1);
            if (static_cast<triwalk::u128>(d1) * d1 <= L) add_d2(d1 * d1);
            for (uint64_t v : pool) {
                if (d1 <= L - v) add_d2(d1 + v);
                if (d1 > v) add_d2(d1 - v);
                if (v > d1) add_d2(v - d1);
                if (static_cast<triwalk::u128>(d1) * v <= L) add_d2(d1 * v);
                if (v >= 2ULL && d1 >= v && (d1 % v) == 0ULL) add_d2(d1 / v);
                if (d1 >= 2ULL && v >= d1 && (v % d1) == 0ULL) add_d2(v / d1);
            }
        }

        // Verify zero false negatives across ALL brute-force D2 values!
        int fn_cnt = 0;
        for (uint64_t z : d2_bf) {
            triwalk::D2Hit h[2];
            const int nh = ed2.query_cost_le2(z, h, 2, 2);
            if (nh <= 0 || h[0].cost != 2 || !s1_bf.count(h[0].d1)) ++fn_cnt;
        }
        CHECK(fn_cnt == 0, "in_D2_exact must have ZERO false negatives across all brute-force D2 values");

        // Verify zero false positives across 500 non-D2 values!
        int fp_cnt = 0;
        int checked_non = 0;
        triwalk::FastRng rng(7002ULL);
        for (int tries = 0; tries < 20000 && checked_non < 500; ++tries) {
            const uint64_t q = 1ULL + (rng.next_u64() % L);
            if (k_bf.count(q) || s1_bf.count(q) || d2_bf.count(q)) continue;
            ++checked_non;
            triwalk::D2Hit h[2];
            if (ed2.query_cost_le2(q, h, 2, 2) > 0) ++fp_cnt;
        }
        CHECK(checked_non == 500 && fp_cnt == 0, "in_D2_exact must have ZERO false positives on non-D2 values");
    }

    // 3. Move 17C (3-op D2 op V), Move 17A (4-op 40b, 5-op 50b, 6-op 60b >0.999, Div-Dual), Move 17B (D1*D1+-D2)
    auto verify_cand = [](const std::string& label, uint64_t limit,
                          const std::vector<uint64_t>& pool, uint64_t T,
                          int max_ops, int expected_kind_or_0) {
        triwalk::PuzzleRecord pz;
        pz.id = label;
        pz.spec.starting_values = pool;
        pz.spec.targets = {T};
        pz.spec.value_limit = limit;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = label;
        pz.verifier_puzzle.registers = 48;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(limit);
        for (uint64_t v : pool) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(T));

        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);
        triwalk::ExactD2Index ed2;
        const uint64_t sq = triwalk::isqrt_u64(T);
        ed2.build(ctx, pool, std::max<uint64_t>(2ULL, sq >> 6), std::min<uint64_t>(T - 1ULL, sq + 1ULL), 16000);

        triwalk::ExactD2SearchOptions sopts;
        sopts.max_new_ops = max_ops;
        sopts.dk_max = 6;
        sopts.max_hits = 8;
        sopts.max_returned = 4;
        sopts.time_cap_ms = 200.0;
        auto cands = triwalk::search_exact_d2_single(ed2, T, sopts);
        CHECK(!cands.empty() && cands[0].cost() <= max_ops, (label + ": must find <= max_ops candidate").c_str());
        if (!cands.empty()) {
            if (expected_kind_or_0 > 0) {
                bool saw_kind = false;
                for (const auto& c : cands) {
                    if (c.kind == expected_kind_or_0) saw_kind = true;
                }
                CHECK(saw_kind, (label + ": expected Move 17 sub-kind hit").c_str());
            }
            std::vector<uint64_t> V = pool;
            V.insert(V.end(), cands[0].added.begin(), cands[0].added.end());
            triwalk::ClosureScratch sc;
            CHECK(triwalk::quench_value_set(ctx, V, sc, nullptr, false), (label + ": cand V must quench").c_str());
            auto sr = reg_sched::try_schedule_48(pz.spec, V, 0, 7003ULL);
            auto dv = triwalk::strict_verify_program(pz, sr.program);
            CHECK(sr.feasible && dv.valid && dv.peak_live_regs <= 48 && dv.length <= max_ops,
                  (label + ": dual verify must pass with <= max_ops and <= 48 regs").c_str());
        }
    };

    // 3a. Move 17C: 3-op 50b D2 op V
    {
        const std::vector<uint64_t> pool = {17ULL, 29ULL, 1000003ULL, 1048583ULL};
        const uint64_t d1 = 1000003ULL * 1048583ULL;
        const uint64_t d2 = d1 * 29ULL;
        const uint64_t T = d2 + 17ULL;
        verify_cand("synth_17c_3op", 1ULL << 50, pool, T, 3, 1);
    }
    // 3b. Move 17A: 4-op 40b D2 * V + V
    {
        const std::vector<uint64_t> pool = {17ULL, 29ULL, 43ULL, 1009ULL, 100003ULL, 1048583ULL};
        const uint64_t q = 100003ULL * 17ULL + 29ULL;
        const uint64_t T = q * 1048583ULL + 1009ULL;
        verify_cand("synth_17a_4op_40b", 1ULL << 41, pool, T, 4, 2);
    }
    // 3c. Move 17A: 5-op 50b D2 * V + D1
    {
        const std::vector<uint64_t> pool = {19ULL, 31ULL, 47ULL, 1013ULL, 262147ULL, 4194319ULL};
        const uint64_t q = 262147ULL * 1013ULL + 31ULL;
        const uint64_t r = 262147ULL + 47ULL;
        const uint64_t T = q * 4194319ULL + r;
        verify_cand("synth_17a_5op_50b", 1ULL << 51, pool, T, 5, 2);
    }
    // 3d. Move 17A: 6-op 60b >0.999 ceiling D2 * V + D2
    {
        const std::vector<uint64_t> pool = {23ULL, 37ULL, 53ULL, 1023ULL, 1048583ULL, 1073741827ULL};
        const uint64_t q = 1048583ULL * 1023ULL + 23ULL;
        const uint64_t r = 1048583ULL * 37ULL + 53ULL;
        const uint64_t T = q * 1073741827ULL + r;  // 0.999030 * 2^60!
        CHECK(T > ((1ULL << 60) - (1ULL << 50)) && T < (1ULL << 60), "60b target must be >0.999 of 2^60");
        verify_cand("synth_17a_6op_60b", 1ULL << 60, pool, T, 6, 2);
    }
    // 3e. Move 17A Division Dual: 4-op (d2 + v) / x
    {
        const std::vector<uint64_t> pool = {7ULL, 19ULL, 29ULL, 10007ULL, 100003ULL};
        const uint64_t d2 = (100003ULL * 10007ULL) * 19ULL;
        const uint64_t P = d2 + 29ULL;
        CHECK((P % 7ULL) == 0ULL, "Div-dual numerator must be exact multiple of 7");
        verify_cand("synth_17a_divdual_4op", 1ULL << 50, pool, P / 7ULL, 4, 3);
    }
    // 3f. Move 17B: 6-op 55b D1 * D1 + D2
    {
        const std::vector<uint64_t> pool = {19ULL, 31ULL, 53ULL, 1009ULL, 131071ULL, 262147ULL};
        const uint64_t x = 131071ULL * 1009ULL;
        const uint64_t q = 262147ULL * 1009ULL;
        const uint64_t r = 131071ULL * 31ULL + 53ULL;
        const uint64_t T = x * q + r;
        verify_cand("synth_17b_6op_55b", 1ULL << 56, pool, T, 6, 4);
    }

    // 4. Liveness-Aware Multi-Hit Ranking: prefer currently-live operands over long-dead early operands
    {
        triwalk::PuzzleRecord pz;
        pz.id = "synth_v7_liveness_rank";
        const std::vector<uint64_t> pool = {
            45ULL, 345ULL, 1000ULL, 12000ULL, 12300ULL
        };
        pz.spec.starting_values = pool;
        const uint64_t T = 1000000ULL + 12345ULL;
        pz.spec.targets = {T};
        pz.spec.value_limit = 1ULL << 40;
        pz.spec.num_registers = 48;
        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);

        // Two distinct 3-op derivations of T from pool:
        //   Dead early pair:  v_dead1=1000, v_dead2=12000 (birth=0, death=1) -> 1000*1000 + (12000+345)
        //   Live late pair:   v_live1=1000, v_live2=12300 (birth=40, death=50) -> 1000*1000 + (12300+45)
        triwalk::ExactD2Index ed2;
        ed2.build(ctx, pool);

        triwalk::LivenessTable lt;
        lt.valid = true;
        lt.num_ops = 60;
        lt.peak_live = 48;
        lt.peak_lo = 15;
        lt.peak_hi = 35;
        // Dead early values (stretching them crosses peak [15..35]!)
        lt.intervals[345ULL] = triwalk::LiveInterval{0, 2, 1};
        lt.intervals[12000ULL] = triwalk::LiveInterval{1, 3, 2};
        // Live late values (simultaneously live at step 42!)
        lt.intervals[1000ULL] = triwalk::LiveInterval{40, 55, 41};
        lt.intervals[12300ULL] = triwalk::LiveInterval{41, 55, 42};
        lt.intervals[45ULL] = triwalk::LiveInterval{42, 55, 43};

        triwalk::ExactD2SearchOptions sopts;
        sopts.max_new_ops = 3;
        sopts.dk_max = 2;
        sopts.max_hits = 8;
        sopts.max_returned = 4;
        sopts.enable_17a = false;
        sopts.enable_17b = false;
        sopts.enable_17c = true;
        auto cands = triwalk::search_exact_d2_single(ed2, T, sopts, &lt, true);
        CHECK(cands.size() >= 2, "Liveness test must discover >= 2 distinct equal-cost candidates");
        if (cands.size() >= 2) {
            CHECK(cands[0].liveness_score < cands.back().liveness_score,
                  "Liveness-aware ranking must put lower-span candidate strictly first");
            CHECK(cands[0].liveness_score == 0,
                  "Candidate referencing simultaneously-live operands must achieve 0 liveness penalty");
        }
    }

    // 5. Full Triwalk v7 solve_puzzle integration + --no-exact-d2 toggle
    {
        triwalk::PuzzleRecord pz;
        pz.id = "synth_v7_full_integration";
        pz.family = "independent";
        pz.spec.starting_values = {17ULL, 29ULL, 43ULL, 1009ULL, 100003ULL, 1048583ULL};
        const uint64_t q1 = 100003ULL * 17ULL + 29ULL;
        const uint64_t q2 = 100003ULL * 29ULL + 43ULL;
        pz.spec.targets = {
            q1 * 1048583ULL + 1009ULL,
            q2 * 1048583ULL + 17ULL,
            q1 * 1009ULL + 43ULL
        };
        pz.spec.value_limit = 1ULL << 45;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = pz.id;
        pz.verifier_puzzle.registers = 48;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(pz.spec.value_limit);
        for (uint64_t v : pz.spec.starting_values) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : pz.spec.targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

        triwalk::EngineConfig cfg;
        cfg.seconds_per_puzzle = 1.2;
        cfg.enable_exact_d2 = true;
        cfg.seed = 7009ULL;
        auto out_on = triwalk::solve_puzzle(pz, nullptr, cfg, 7009ULL);
        CHECK(out_on.stats.valid && out_on.verify.valid && out_on.verify.peak_live_regs <= 48,
              "Triwalk v7 full integration (exact_d2 ON) must pass dual verify with peak <= 48");
        CHECK(out_on.stats.exact_d2_tries > 0, "Move 17 exact_d2 must fire when enabled");

        cfg.enable_exact_d2 = false;
        cfg.seconds_per_puzzle = 0.5;
        auto out_off = triwalk::solve_puzzle(pz, nullptr, cfg, 7009ULL);
        CHECK(out_off.stats.valid && out_off.stats.exact_d2_tries == 0,
              "Move 17 exact_d2 must stay silent when --no-exact-d2 is set");
    }
}

// ============================================================================
// Test 21: Triwalk v8 — Move 17B-rev (60b >0.999), Move 18 (2-Target CF Shared-Hub
//          Exact-D2 on 54b & 60b), Move 17D (Shifted Exact-D2 on 60b), and --no-v8-d2
// ============================================================================
static void test_v8_exact_d2_plus_moves() {
    auto check_dual_verify = [](const std::string& label, uint64_t limit,
                                const std::vector<uint64_t>& pool,
                                const std::vector<uint64_t>& targets,
                                const std::vector<uint64_t>& added,
                                int max_ops) {
        triwalk::PuzzleRecord pz;
        pz.id = label;
        pz.spec.starting_values = pool;
        pz.spec.targets = targets;
        pz.spec.value_limit = limit;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = label;
        pz.verifier_puzzle.registers = 48;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(limit);
        for (uint64_t v : pool) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);
        std::vector<uint64_t> V = pool;
        V.insert(V.end(), added.begin(), added.end());
        triwalk::ClosureScratch sc;
        CHECK(triwalk::quench_value_set(ctx, V, sc, nullptr, false), (label + ": cand V must quench").c_str());
        auto sr = reg_sched::try_schedule_48(pz.spec, V, 0, 8101ULL);
        auto dv = triwalk::strict_verify_program(pz, sr.program);
        CHECK(sr.feasible && dv.valid && dv.peak_live_regs <= 48 && dv.length <= max_ops,
              (label + ": dual verify must pass with <= max_ops and <= 48 regs").c_str());
    };

    // 1a. Move 17B-rev: exact 5-op recovery on 60b >0.999 ceiling (T = q*x + r, x in S1, q in D2, r in K)
    {
        const uint64_t L = 1ULL << 60;
        const std::vector<uint64_t> pool = {19ULL, 31ULL, 53ULL, 1023ULL, 1024ULL, 1048583ULL};
        const uint64_t x = 1048583ULL * 1023ULL;
        const uint64_t d1_q = 1048583ULL * 1024ULL;
        const uint64_t q = d1_q + 19ULL;
        const uint64_t r = 53ULL;
        const uint64_t T = q * x + r;
        CHECK(T > ((1ULL << 60) - (1ULL << 50)) && T < L, "17B-rev 5-op target must be >0.999 of 2^60");

        reg_sched::PuzzleSpec spec;
        spec.starting_values = pool;
        spec.targets = {T};
        spec.value_limit = L;
        spec.num_registers = 48;
        triwalk::PuzzleContext ctx;
        ctx.init(spec);

        triwalk::ExactD2Index ed2;
        const uint64_t sq = triwalk::isqrt_u64(T);
        ed2.build(ctx, pool, std::max<uint64_t>(2ULL, sq >> 6), std::min<uint64_t>(T - 1ULL, sq << 3), 16000, sq);

        triwalk::ExactD2V8SearchOptions sopts;
        sopts.max_new_ops = 5;
        sopts.enable_17a = false;
        sopts.enable_17a_div = false;
        sopts.enable_17b = false;
        sopts.enable_17b_rev = true;
        sopts.enable_17c = false;
        sopts.enable_17d = false;
        sopts.time_cap_ms = 200.0;
        triwalk::ExactD2V8Telemetry telem;
        auto cands = triwalk::search_exact_d2_v8_single(ed2, T, sopts, nullptr, true, nullptr, &telem, nullptr);
        CHECK(!cands.empty() && cands[0].cost() <= 5 && cands[0].kind == 5 && telem.hits_17b_rev > 0,
              "Move 17B-rev must recover 60b >0.999 target in <= 5 ops");
        if (!cands.empty()) {
            check_dual_verify("synth_v8_17brev_5op_60b", L, pool, {T}, cands[0].added, 5);
        }
    }

    // 1b. Move 17B-rev: exact 6-op ceiling-safe subtraction on 60b >0.999 (T = q*x - r, x in S1, q in D2, r in S1)
    {
        const uint64_t L = 1ULL << 60;
        const std::vector<uint64_t> pool = {19ULL, 31ULL, 53ULL, 1023ULL, 1024ULL, 1048583ULL};
        const uint64_t x = 1048583ULL * 1023ULL;
        const uint64_t d1_q = 1048583ULL * 1024ULL;
        const uint64_t q = d1_q + 31ULL;
        const uint64_t r = 1048583ULL + 53ULL;
        const uint64_t prod = q * x;
        const uint64_t T = prod - r;
        CHECK(prod < L && T > ((1ULL << 60) - (1ULL << 50)), "17B-rev 6-op target must be >0.999 of 2^60 & ceiling-safe");

        reg_sched::PuzzleSpec spec;
        spec.starting_values = pool;
        spec.targets = {T};
        spec.value_limit = L;
        spec.num_registers = 48;
        triwalk::PuzzleContext ctx;
        ctx.init(spec);

        triwalk::ExactD2Index ed2;
        const uint64_t sq = triwalk::isqrt_u64(T);
        ed2.build(ctx, pool, std::max<uint64_t>(2ULL, sq >> 6), std::min<uint64_t>(T - 1ULL, sq << 3), 16000, sq);

        triwalk::ExactD2V8SearchOptions sopts;
        sopts.max_new_ops = 6;
        sopts.enable_17a = false;
        sopts.enable_17a_div = false;
        sopts.enable_17b = false;
        sopts.enable_17b_rev = true;
        sopts.enable_17c = false;
        sopts.enable_17d = false;
        sopts.time_cap_ms = 200.0;
        triwalk::ExactD2V8Telemetry telem;
        auto cands = triwalk::search_exact_d2_v8_single(ed2, T, sopts, nullptr, true, nullptr, &telem, nullptr);
        CHECK(!cands.empty() && cands[0].cost() <= 6 && cands[0].kind == 5 && telem.hits_17b_rev > 0,
              "Move 17B-rev must recover 60b >0.999 subtraction target in <= 6 ops");
        if (!cands.empty()) {
            check_dual_verify("synth_v8_17brev_6op_60b_sub", L, pool, {T}, cands[0].added, 6);
        }
    }

    // 2a. Move 18 (2-Target CF Shared-Hub Exact-D2): 54b pair beating solo cones on full ClosureDag
    {
        const uint64_t L = 1ULL << 56;
        const std::vector<uint64_t> pool = {17ULL, 29ULL, 43ULL, 1009ULL, 100003ULL, 262147ULL};
        const uint64_t H = (262147ULL * 100003ULL + 1009ULL) * 17ULL + 29ULL;  // 39b hub (4 ops)
        const uint64_t qu = 1009ULL * 43ULL;         // 43387 (S1, 1 op)
        const uint64_t qv = 1009ULL * 29ULL + 17ULL; // 29278 (D2, 2 ops)
        const uint64_t Tu = qu * H + 29ULL;
        const uint64_t Tv = qv * H + 43ULL;
        CHECK(Tu < L && Tv < L, "Move 18 54b targets must fit under limit");

        // Build a deliberately sub-optimal 2-target DAG with separate expensive cones (~16 ops)
        triwalk::PuzzleRecord pz;
        pz.id = "synth_v8_move18_54b_dag";
        pz.spec.starting_values = pool;
        pz.spec.targets = {Tu, Tv};
        pz.spec.value_limit = L;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = pz.id;
        pz.verifier_puzzle.registers = 48;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(L);
        for (uint64_t v : pool) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : pz.spec.targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);
        triwalk::ExactD2Index ed2;
        const uint64_t sq_big = triwalk::isqrt_u64(std::max(Tu, Tv));
        ed2.build(ctx, pool, std::max<uint64_t>(2ULL, sq_big >> 10),
                  std::min<uint64_t>(std::max(Tu, Tv) - 1ULL, sq_big >> 1), 12000,
                  std::max<uint64_t>(2ULL, sq_big >> 5));
        triwalk::ExactD2V8Telemetry telem;
        auto m18 = triwalk::search_move18_cf_pair(ed2, Tu, Tv, 12, nullptr, nullptr, -1, 250.0, 3, &telem);
        CHECK(!m18.empty() && m18[0].cost() <= 11 && telem.move18_hits > 0,
              "Move 18 must recover 54b shared-hub pair via CF convergents in <= 11 ops");
        if (!m18.empty()) {
            check_dual_verify("synth_v8_move18_54b", L, pool, {Tu, Tv}, m18[0].added, 11);
        }

        // Also test full find_move18_cf_d2_moves on a wasteful 18-op DAG (separate shifted cones)
        std::vector<uint64_t> bad_V = pool;
        // Build Tu and Tv via unshared distributed chains (14 ops total vs 11 ops with shared H!)
        const uint64_t s0 = 262147ULL * 100003ULL;
        const uint64_t s1 = s0 + 1009ULL;
        const uint64_t s2 = s1 * 17ULL;
        // Unshared chain for Tu: Tu = qu * s2 + 29 * qu + 29
        const uint64_t p_u1 = qu * s2;
        const uint64_t p_u2 = qu * 29ULL;
        const uint64_t p_u3 = p_u1 + p_u2;  // = qu * H
        // Distinct valid chain for Tv: Tv = qv * s2 + 29*qv + 43
        const uint64_t p_v1 = qv * s2;
        const uint64_t p_v2 = qv * 29ULL;
        const uint64_t p_v3 = p_v1 + p_v2;  // = qv * H
        // Add extra distinct intermediate for qv via 29*1009 = 29261 -> +17
        const uint64_t qv_d1 = 1009ULL * 29ULL;
        bad_V.insert(bad_V.end(), {s0, s1, s2, qu, qv_d1, qv, p_u1, p_u2, p_u3, Tu, p_v1, p_v2, p_v3, Tv});
        triwalk::ClosureDag dag;
        triwalk::ClosureScratch sc;
        CHECK(triwalk::run_forward_closure(ctx, bad_V, ctx.unique_targets, dag, sc, false),
              "Move 18 bloated 54b DAG must close");
        triwalk::build_dag_children(dag);
        const int before_ops = triwalk::non_start_count(ctx, bad_V);
        CHECK(before_ops == 14, "Bloated 54b 2-target DAG should have 14 ops");
        triwalk::FastRng rng(8102ULL);
        triwalk::ExactD2V8Telemetry telem2;
        auto mvs = triwalk::find_move18_cf_d2_moves(ctx, dag, ed2, nullptr, rng, false, 3, 250.0, 3, &telem2);
        CHECK(!mvs.empty() && mvs[0].net_saving() >= 3 && mvs[0].kind == 7,
              "find_move18_cf_d2_moves must rip both cones and save >= 3 ops over unshared cones");
        if (!mvs.empty()) {
            std::vector<uint64_t> cV = mvs[0].cand_V;
            CHECK(triwalk::quench_value_set(ctx, cV, sc, nullptr, false), "Move 18 cand_V must quench");
            auto sr = reg_sched::try_schedule_48(pz.spec, cV, 0, 8103ULL);
            auto dv = triwalk::strict_verify_program(pz, sr.program);
            CHECK(sr.feasible && dv.valid && dv.peak_live_regs <= 48 && dv.length <= before_ops - 3,
                  "Move 18 DAG replacement must strictly dual-verify >= 3 ops shorter");
        }
    }

    // 2b. Move 18 (2-Target CF Shared-Hub Exact-D2): 60b >0.99 pair!
    {
        const uint64_t L = 1ULL << 60;
        const std::vector<uint64_t> pool = {19ULL, 31ULL, 53ULL, 1021ULL, 1048583ULL, 1073741ULL};
        const uint64_t H = (1048583ULL * 1021ULL) * 1021ULL + 53ULL;  // 40b hub (3 ops)
        const uint64_t qu = 1048583ULL - 1021ULL;                     // 1,047,562 (S1, 1 op)
        const uint64_t qv = qu - 19ULL;                               // 1,047,543 (D2, shares qu!)
        const uint64_t Tu = qu * H + 31ULL;
        const uint64_t Tv = qv * H + 19ULL;
        CHECK(Tu < L && Tv < L && Tu > ((1ULL << 60) - (1ULL << 54)),
              "Move 18 60b targets must be >0.99 of 2^60 & ceiling-safe");

        reg_sched::PuzzleSpec spec;
        spec.starting_values = pool;
        spec.targets = {Tu, Tv};
        spec.value_limit = L;
        spec.num_registers = 48;
        triwalk::PuzzleContext ctx;
        ctx.init(spec);

        triwalk::ExactD2Index ed2;
        const uint64_t sq_big = triwalk::isqrt_u64(std::max(Tu, Tv));
        ed2.build(ctx, pool, std::max<uint64_t>(2ULL, sq_big >> 10),
                  std::min<uint64_t>(std::max(Tu, Tv) - 1ULL, sq_big >> 1), 12000,
                  std::max<uint64_t>(2ULL, sq_big >> 5));
        triwalk::ExactD2V8Telemetry telem;
        auto m18 = triwalk::search_move18_cf_pair(ed2, Tu, Tv, 12, nullptr, nullptr, -1, 250.0, 3, &telem);
        CHECK(!m18.empty() && m18[0].cost() <= 10 && telem.move18_hits > 0,
              "Move 18 must recover 60b >0.99 pair via shared 40b hub in <= 10 ops");
        if (!m18.empty()) {
            check_dual_verify("synth_v8_move18_60b", L, pool, {Tu, Tv}, m18[0].added, 10);
        }
    }

    // 3. Move 17D: 1-step T +- v shifted Exact-D2 recovery on 60b target (<= 7 ops)
    {
        const uint64_t L = 1ULL << 60;
        const std::vector<uint64_t> pool = {19ULL, 31ULL, 53ULL, 1019ULL, 1021ULL, 1048583ULL};
        const uint64_t x = 1048583ULL * 1019ULL;
        const uint64_t d1_q = 1048583ULL * 1021ULL;
        const uint64_t q = d1_q + 31ULL;
        const uint64_t r = 1048583ULL + 53ULL;
        const uint64_t Tp = q * x + r;
        const uint64_t v_shift = 1048583ULL;
        const uint64_t T = Tp + v_shift;
        CHECK(T >= (1ULL << 59) && T < L, "Move 17D target must be 60b & ceiling-safe");

        reg_sched::PuzzleSpec spec;
        spec.starting_values = pool;
        spec.targets = {T};
        spec.value_limit = L;
        spec.num_registers = 48;
        triwalk::PuzzleContext ctx;
        ctx.init(spec);

        triwalk::ExactD2Index ed2;
        const uint64_t sq = triwalk::isqrt_u64(T);
        ed2.build(ctx, pool, std::max<uint64_t>(2ULL, sq >> 6), std::min<uint64_t>(T - 1ULL, sq << 3), 16000, sq);

        triwalk::ExactD2V8SearchOptions sopts;
        sopts.max_new_ops = 6;
        sopts.max_new_ops_17d = 7;
        sopts.enable_17a = false;
        sopts.enable_17a_div = false;
        sopts.enable_17b = false;
        sopts.enable_17b_rev = false;
        sopts.enable_17c = false;
        sopts.enable_17d = true;
        sopts.shift_17d_count = 24;
        sopts.time_cap_ms = 250.0;
        triwalk::ExactD2V8Telemetry telem;
        triwalk::FastRng rng(8104ULL);
        auto cands = triwalk::search_exact_d2_v8_single(ed2, T, sopts, nullptr, true, nullptr, &telem, &rng);
        CHECK(!cands.empty() && cands[0].cost() <= 7 && cands[0].kind == 6 && telem.hits_17d > 0,
              "Move 17D must recover 60b shifted target in <= 7 ops");
        if (!cands.empty()) {
            check_dual_verify("synth_v8_17d_7op_60b", L, pool, {T}, cands[0].added, 7);
        }
    }

    // 4. Full Triwalk v8 solve_puzzle integration + --no-v8-d2 toggle
    {
        triwalk::PuzzleRecord pz;
        pz.id = "synth_v8_full_integration";
        pz.family = "independent";
        pz.spec.starting_values = {17ULL, 29ULL, 43ULL, 1009ULL, 100003ULL, 262147ULL};
        const uint64_t H = (262147ULL * 100003ULL + 1009ULL) * 17ULL + 29ULL;
        const uint64_t qu = 1009ULL * 43ULL;
        const uint64_t qv = 1009ULL * 29ULL + 17ULL;
        pz.spec.targets = {
            qu * H + 29ULL,
            qv * H + 43ULL,
            (1009ULL * 17ULL) * H + 17ULL
        };
        pz.spec.value_limit = 1ULL << 56;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = pz.id;
        pz.verifier_puzzle.registers = 48;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(pz.spec.value_limit);
        for (uint64_t v : pz.spec.starting_values) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : pz.spec.targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

        triwalk::EngineConfig cfg;
        cfg.seconds_per_puzzle = 1.5;
        cfg.enable_exact_d2 = true;
        cfg.enable_v8_d2 = true;
        cfg.seed = 8109ULL;
        auto out_on = triwalk::solve_puzzle(pz, nullptr, cfg, 8109ULL);
        CHECK(out_on.stats.valid && out_on.verify.valid && out_on.verify.peak_live_regs <= 48,
              "Triwalk v8 full integration (v8_d2 ON) must pass dual verify with peak <= 48");
        CHECK(out_on.stats.exact_d2_tries > 0 && out_on.stats.move18_tries > 0,
              "Triwalk v8 Move 17 & Move 18 must fire when enabled");

        cfg.enable_v8_d2 = false;
        cfg.seconds_per_puzzle = 0.6;
        auto out_off = triwalk::solve_puzzle(pz, nullptr, cfg, 8109ULL);
        CHECK(out_off.stats.valid &&
              out_off.stats.exact_d2_hits_17b_rev == 0 &&
              out_off.stats.exact_d2_hits_17d == 0 &&
              out_off.stats.move18_tries == 0,
              "Triwalk v8 extensions (17B-rev, 17D, Move 18) must stay silent when --no-v8-d2 is set");
    }
}

static void test_v9_upgrades_17e_17f_move19_pruning() {
    auto check_dual_verify = [](const std::string& label, uint64_t limit,
                                const std::vector<uint64_t>& pool,
                                const std::vector<uint64_t>& targets,
                                const std::vector<uint64_t>& added,
                                int max_ops) {
        triwalk::PuzzleRecord pz;
        pz.id = label;
        pz.spec.starting_values = pool;
        pz.spec.targets = targets;
        pz.spec.value_limit = limit;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = label;
        pz.verifier_puzzle.registers = 48;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(limit);
        for (uint64_t v : pool) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);
        std::vector<uint64_t> V = pool;
        V.insert(V.end(), added.begin(), added.end());
        triwalk::ClosureScratch sc;
        CHECK(triwalk::quench_value_set(ctx, V, sc, nullptr, false), (label + ": cand V must quench").c_str());
        auto sr = reg_sched::try_schedule_48(pz.spec, V, 0, 9101ULL);
        auto dv = triwalk::strict_verify_program(pz, sr.program);
        CHECK(sr.feasible && dv.valid && dv.peak_live_regs <= 48 && dv.length <= max_ops,
              (label + ": dual verify must pass with <= max_ops and <= 48 regs").c_str());
    };

    // 1. Move 17E: Exact-Division Target Scaling (T = expr / b via Tp = T * b) inside Exact-D2
    {
        const uint64_t L = 1ULL << 60;
        const std::vector<uint64_t> pool = {19ULL, 31ULL, 53ULL, 1019ULL, 1021ULL, 1048583ULL};
        const uint64_t x = 1048583ULL * 1019ULL;               // S1 (1 op)
        const uint64_t q = 1048583ULL * 1021ULL + 31ULL;       // D2 (2 ops)
        const uint64_t Tp = q * x + 1021ULL;                   // 5-op 17B-rev expr, divisible by 19
        CHECK(Tp < L && (Tp % 19ULL) == 0ULL, "Move 17E Tp must be < 2^60 and divisible by 19");
        const uint64_t T = Tp / 19ULL;                         // 56b target, <= L/2
        CHECK(T <= (L >> 1) && T > (1ULL << 54), "Move 17E target T must be 56b and <= L/2");

        reg_sched::PuzzleSpec spec;
        spec.starting_values = pool;
        spec.targets = {T};
        spec.value_limit = L;
        spec.num_registers = 48;
        triwalk::PuzzleContext ctx;
        ctx.init(spec);

        triwalk::ExactD2Index ed2;
        const uint64_t sq = triwalk::isqrt_u64(T);
        ed2.build(ctx, pool, std::max<uint64_t>(2ULL, sq >> 6),
                  std::min<uint64_t>(T - 1ULL, sq << 3), 16000, sq, T);

        triwalk::ExactD2V8SearchOptions sopts;
        sopts.max_new_ops = 6;
        sopts.enable_17a = false;
        sopts.enable_17a_div = false;
        sopts.enable_17b = false;
        sopts.enable_17b_rev = false;
        sopts.enable_17c = false;
        sopts.enable_17d = false;
        sopts.enable_17e = true;
        sopts.enable_17f = false;
        sopts.div_17e_count = 24;
        sopts.time_cap_ms = 250.0;

        triwalk::ExactD2V8Telemetry telem;
        triwalk::FastRng rng(9101ULL);
        auto cands = triwalk::search_exact_d2_v8_single(ed2, T, sopts, nullptr, true, nullptr, &telem, &rng);
        CHECK(!cands.empty() && cands[0].cost() <= 6 && cands[0].kind == 8 && telem.hits_17e > 0,
              "Move 17E must recover 56b exact-division target T = (q*x + r)/b in <= 6 ops");
        if (!cands.empty()) {
            check_dual_verify("synth_v9_17e_6op_56b", L, pool, {T}, cands[0].added, 6);
        }
    }

    // 2a. Move 17F-1: Multi-Band S1_17f_low 6-op D1 * D2 + D1 (outside S1_band)
    {
        const uint64_t L = 1ULL << 60;
        const std::vector<uint64_t> pool = {19ULL, 31ULL, 53ULL, 1019ULL, 1021ULL, 1048583ULL};
        const uint64_t m = 1019ULL * 53ULL;                         // 54,007 (S1, far below band_lo)
        const uint64_t q = 1048583ULL * 1048583ULL + 31ULL;         // ~40b D2 (2 ops)
        const uint64_t r = 1021ULL * 31ULL;                         // 31,651 (S1, r < m)
        const uint64_t T = m * q + r;                               // ~56b target
        const uint64_t sq = triwalk::isqrt_u64(T);
        const uint64_t band_lo = std::max<uint64_t>(2ULL, sq >> 6);
        CHECK(T < L && m < band_lo && r < m, "Move 17F-1 test target must have m < band_lo and r < m");

        reg_sched::PuzzleSpec spec;
        spec.starting_values = pool;
        spec.targets = {T};
        spec.value_limit = L;
        spec.num_registers = 48;
        triwalk::PuzzleContext ctx;
        ctx.init(spec);

        triwalk::ExactD2Index ed2;
        ed2.build(ctx, pool, band_lo, std::min<uint64_t>(T - 1ULL, sq << 3), 16000, sq, T);

        triwalk::ExactD2V8SearchOptions sopts;
        sopts.max_new_ops = 6;
        sopts.enable_17a = false;
        sopts.enable_17a_div = false;
        sopts.enable_17b = false;
        sopts.enable_17b_rev = false;
        sopts.enable_17c = false;
        sopts.enable_17d = false;
        sopts.enable_17e = false;
        sopts.enable_17f = true;
        sopts.time_cap_ms = 250.0;

        triwalk::ExactD2V8Telemetry telem;
        triwalk::FastRng rng(9102ULL);
        auto cands = triwalk::search_exact_d2_v8_single(ed2, T, sopts, nullptr, true, nullptr, &telem, &rng);
        CHECK(!cands.empty() && cands[0].cost() <= 6 && cands[0].kind == 9 && telem.hits_17f > 0,
              "Move 17F-1 must recover 56b low-band D1*D2+D1 target in <= 6 ops");
        if (!cands.empty()) {
            check_dual_verify("synth_v9_17f1_6op_56b", L, pool, {T}, cands[0].added, 6);
        }
    }

    // 2b. Move 17F-2: FastDiv64 Shifted-Remainder r >> m 6-op D1 * D2 + D1
    {
        const uint64_t L = 1ULL << 60;
        const std::vector<uint64_t> pool = {19ULL, 31ULL, 53ULL, 1019ULL, 1021ULL, 1048583ULL};
        const uint64_t m = 1019ULL * 19ULL;                         // 19,361 (S1)
        const uint64_t q = 1048583ULL * 1048583ULL + 53ULL;         // ~40b D2 (2 ops)
        const uint64_t r = 1048583ULL * 1021ULL;                    // ~30b S1 (r >> m!)
        const uint64_t T = m * q + r;
        CHECK(T < L && r > 1000ULL * m, "Move 17F-2 test target must have r >> m and T < 2^60");

        reg_sched::PuzzleSpec spec;
        spec.starting_values = pool;
        spec.targets = {T};
        spec.value_limit = L;
        spec.num_registers = 48;
        triwalk::PuzzleContext ctx;
        ctx.init(spec);

        triwalk::ExactD2Index ed2;
        const uint64_t sq = triwalk::isqrt_u64(T);
        ed2.build(ctx, pool, std::max<uint64_t>(2ULL, sq >> 6),
                  std::min<uint64_t>(T - 1ULL, sq << 3), 16000, sq, T);

        triwalk::ExactD2V8SearchOptions sopts;
        sopts.max_new_ops = 6;
        sopts.enable_17a = false;
        sopts.enable_17a_div = false;
        sopts.enable_17b = false;
        sopts.enable_17b_rev = false;
        sopts.enable_17c = false;
        sopts.enable_17d = false;
        sopts.enable_17e = false;
        sopts.enable_17f = true;
        sopts.time_cap_ms = 250.0;

        triwalk::ExactD2V8Telemetry telem;
        triwalk::FastRng rng(9103ULL);
        auto cands = triwalk::search_exact_d2_v8_single(ed2, T, sopts, nullptr, true, nullptr, &telem, &rng);
        CHECK(!cands.empty() && cands[0].cost() <= 6 && cands[0].kind == 9 && telem.hits_17f > 0,
              "Move 17F-2 must recover shifted-remainder (r >> m) D1*D2+D1 target in <= 6 ops");
        if (!cands.empty()) {
            check_dual_verify("synth_v9_17f2_6op_r_gt_m", L, pool, {T}, cands[0].added, 6);
        }
    }

    // 3a. Move 19 Stage A: Min-Live Topological Re-Scheduler rescues peak=51 -> <=48 (0 extra ops)
    {
        reg_sched::PuzzleSpec spec;
        spec.starting_values = {3ULL, 5ULL};
        spec.value_limit = 1ULL << 50;
        spec.num_registers = 48;

        std::vector<reg_sched::Instruction> bad_prog;
        std::vector<uint64_t> V = spec.starting_values;
        std::vector<uint64_t> c_vals;
        c_vals.reserve(50);
        uint64_t cur = 3ULL + 5ULL;
        bad_prog.push_back(reg_sched::Instruction{reg_sched::Op::Add, 0, 1, 2});
        c_vals.push_back(cur);
        V.push_back(cur);
        for (int k = 1; k < 50; ++k) {
            uint64_t nxt = cur + 3ULL;
            const uint8_t src = static_cast<uint8_t>(k + 1);
            const uint8_t dst = (k < 49) ? static_cast<uint8_t>(k + 2) : static_cast<uint8_t>(0);
            bad_prog.push_back(reg_sched::Instruction{reg_sched::Op::Add, src, 0, dst});
            c_vals.push_back(nxt);
            V.push_back(nxt);
            cur = nxt;
        }
        uint64_t acc = 0ULL;
        for (int k = 0; k < 50; ++k) {
            uint64_t tk = c_vals[static_cast<std::size_t>(k)] * 5ULL;
            const uint8_t rk = (k < 49) ? static_cast<uint8_t>(k + 2) : static_cast<uint8_t>(0);
            bad_prog.push_back(reg_sched::Instruction{reg_sched::Op::Mul, rk, 1, rk});
            V.push_back(tk);
            if (k == 0) {
                acc = tk;
            } else {
                uint64_t nacc = acc + tk;
                bad_prog.push_back(reg_sched::Instruction{reg_sched::Op::Add, 2, rk, 2});
                V.push_back(nacc);
                acc = nacc;
            }
        }
        spec.targets = {acc};

        reg_sched::PuzzleSpec spec_wide = spec;
        spec_wide.num_registers = 52;
        auto bad_vr = reg_sched::verify_program(spec_wide, bad_prog);
        CHECK(bad_vr.ok && bad_vr.max_reg_used == 50,
              "Move 19 Stage A setup bad_prog must be valid on 52 regs with max_reg_used == 50 (51 regs)");

        triwalk::PuzzleContext ctx;
        ctx.init(spec);
        triwalk::ClosureScratch sc;
        auto m19 = triwalk::try_move19_soft_cap_rescue(
            ctx, V, &bad_prog, static_cast<int>(bad_prog.size()) + 1, 52, 9104ULL, sc);
        CHECK(m19.rescued_by == 1 && m19.sched.feasible && m19.sched.verified &&
              m19.sched.peak_registers <= 48 &&
              m19.sched.num_instructions == static_cast<int>(bad_prog.size()),
              "Move 19 Stage A must rescue peak=51 -> <=48 with 0 extra ops");
    }

    // 3b. Move 19 Stage B: Cheap-Node Rematerializer rescues irreducible peak=9 -> 8 (+1 op)
    {
        reg_sched::PuzzleSpec spec;
        spec.starting_values = {101ULL, 103ULL, 107ULL, 109ULL, 113ULL, 127ULL};
        spec.value_limit = 1ULL << 50;
        spec.num_registers = 8;

        const uint64_t s0 = 101ULL, s1 = 103ULL, s2 = 107ULL, s3 = 109ULL, s4 = 113ULL, s5 = 127ULL;
        const uint64_t u  = s0 + s1;
        const uint64_t p  = u * s2;
        const uint64_t q1 = p + s3;
        const uint64_t q2 = p + s4;
        const uint64_t q3 = q1 * q2;
        const uint64_t q4 = q3 + s5;
        const uint64_t q5 = q4 + s4;
        const uint64_t q6 = q5 + s3;
        const uint64_t q7 = q6 + s2;
        const uint64_t q8 = q7 + u;
        const uint64_t q9 = q8 * s1;
        const uint64_t T  = q9 * s0;
        spec.targets = {T};

        std::vector<reg_sched::Instruction> base_prog = {
            reg_sched::Instruction{reg_sched::Op::Add, 0, 1, 6},  // u  = s0 + s1
            reg_sched::Instruction{reg_sched::Op::Mul, 6, 2, 7},  // p  = u  * s2
            reg_sched::Instruction{reg_sched::Op::Add, 7, 3, 8},  // q1 = p  + s3 (9th reg!)
            reg_sched::Instruction{reg_sched::Op::Add, 7, 4, 7},  // q2 = p  + s4
            reg_sched::Instruction{reg_sched::Op::Mul, 8, 7, 7},  // q3 = q1 * q2
            reg_sched::Instruction{reg_sched::Op::Add, 7, 5, 7},  // q4 = q3 + s5
            reg_sched::Instruction{reg_sched::Op::Add, 7, 4, 7},  // q5 = q4 + s4
            reg_sched::Instruction{reg_sched::Op::Add, 7, 3, 7},  // q6 = q5 + s3
            reg_sched::Instruction{reg_sched::Op::Add, 7, 2, 7},  // q7 = q6 + s2
            reg_sched::Instruction{reg_sched::Op::Add, 7, 6, 7},  // q8 = q7 + u  (s0,s1 still live!)
            reg_sched::Instruction{reg_sched::Op::Mul, 7, 1, 7},  // q9 = q8 * s1 (no cross-recipe!)
            reg_sched::Instruction{reg_sched::Op::Mul, 7, 0, 7},  // T  = q9 * s0
        };
        std::vector<uint64_t> V = {s0, s1, s2, s3, s4, s5, u, p, q1, q2, q3, q4, q5, q6, q7, q8, q9, T};

        reg_sched::PuzzleSpec spec_wide = spec;
        spec_wide.num_registers = 10;
        auto base_vr = reg_sched::verify_program(spec_wide, base_prog);
        CHECK(base_vr.ok && base_vr.max_reg_used == 8,
              "Move 19 Stage B setup base_prog must be valid on 10 regs with irreducible peak == 9");

        triwalk::PuzzleContext ctx;
        ctx.init(spec);
        triwalk::ClosureScratch sc;
        auto m19 = triwalk::try_move19_soft_cap_rescue(
            ctx, V, &base_prog, static_cast<int>(base_prog.size()) + 2, 10, 9105ULL, sc, 60.0);
        CHECK(m19.rescued_by == 2 && m19.sched.feasible && m19.sched.verified &&
              m19.sched.peak_registers <= 8 &&
              m19.sched.num_instructions == static_cast<int>(base_prog.size()) + 1,
              "Move 19 Stage B must rescue irreducible peak=9 -> 8 via 1-op rematerialization (+1 op)");
    }

    // 4. Dead-Move Pruning Flags (--no-move18, --no-17d, --no-hub-insert, --no-17e, --no-17f, --no-move19)
    {
        triwalk::PuzzleRecord pz;
        pz.id = "synth_v9_pruning_flags";
        pz.family = "independent";
        pz.spec.starting_values = {17ULL, 29ULL, 43ULL, 1009ULL, 100003ULL, 262147ULL};
        const uint64_t H = (262147ULL * 100003ULL + 1009ULL) * 17ULL + 29ULL;
        pz.spec.targets = {
            (1009ULL * 43ULL) * H + 29ULL,
            (1009ULL * 29ULL + 17ULL) * H + 43ULL,
            (1009ULL * 17ULL) * H + 17ULL
        };
        pz.spec.value_limit = 1ULL << 56;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = pz.id;
        pz.verifier_puzzle.registers = 48;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(pz.spec.value_limit);
        for (uint64_t v : pz.spec.starting_values) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : pz.spec.targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

        // 4a. ind+mix pruned profile: --no-move18 --no-17d --no-hub-insert
        triwalk::EngineConfig cfg_pruned;
        cfg_pruned.seconds_per_puzzle = 0.8;
        cfg_pruned.enable_move18 = false;
        cfg_pruned.enable_17d = false;
        cfg_pruned.enable_hub_insert = false;
        cfg_pruned.enable_17e = true;
        cfg_pruned.enable_17f = true;
        cfg_pruned.enable_move19 = true;
        cfg_pruned.seed = 9106ULL;
        auto out_pruned = triwalk::solve_puzzle(pz, nullptr, cfg_pruned, 9106ULL);
        CHECK(out_pruned.stats.valid && out_pruned.verify.valid && out_pruned.verify.peak_live_regs <= 48 &&
              out_pruned.stats.move18_tries == 0 &&
              out_pruned.stats.exact_d2_hits_17d == 0 &&
              out_pruned.stats.hub_insert_tries == 0 &&
              out_pruned.stats.exact_d2_tries > 0,
              "Pruning flags (--no-move18 --no-17d --no-hub-insert) must silence dead moves while keeping Exact-D2 active");

        // 4b. --no-v9 profile: --no-17e --no-17f --no-move19
        triwalk::EngineConfig cfg_nov9;
        cfg_nov9.seconds_per_puzzle = 0.6;
        cfg_nov9.enable_17e = false;
        cfg_nov9.enable_17f = false;
        cfg_nov9.enable_move19 = false;
        cfg_nov9.soft_reg_cap = 50;
        cfg_nov9.seed = 9107ULL;
        auto out_nov9 = triwalk::solve_puzzle(pz, nullptr, cfg_nov9, 9107ULL);
        CHECK(out_nov9.stats.valid && out_nov9.verify.valid &&
              out_nov9.stats.exact_d2_hits_17e == 0 &&
              out_nov9.stats.exact_d2_hits_17f == 0 &&
              out_nov9.stats.soft_cap_rescue_tries == 0,
              "v9 flags (--no-17e --no-17f --no-move19) must silence all v9 upgrades cleanly");
    }
}

static void test_v10_upgrades_gen_memetic_17g_pair_collapse() {
    auto check_dual_verify = [](const std::string& label, uint64_t limit,
                                const std::vector<uint64_t>& pool,
                                const std::vector<uint64_t>& targets,
                                const std::vector<uint64_t>& added,
                                int max_ops) {
        triwalk::PuzzleRecord pz;
        pz.id = label;
        pz.spec.starting_values = pool;
        pz.spec.targets = targets;
        pz.spec.value_limit = limit;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = label;
        pz.verifier_puzzle.registers = 48;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(limit);
        for (uint64_t v : pool) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);
        std::vector<uint64_t> V = pool;
        V.insert(V.end(), added.begin(), added.end());
        triwalk::ClosureScratch sc;
        CHECK(triwalk::quench_value_set(ctx, V, sc, nullptr, false), (label + ": cand V must quench").c_str());
        auto sr = reg_sched::try_schedule_48(pz.spec, V, 0, 10101ULL);
        auto dv = triwalk::strict_verify_program(pz, sr.program);
        CHECK(sr.feasible && dv.valid && dv.peak_live_regs <= 48 && dv.length <= max_ops,
              (label + ": dual verify must pass with <= max_ops and <= 48 regs").c_str());
    };

    // 1. Move 17G (17E-S1): 1-op exact-div scaling b = 17 + 29 = 46 in S1 \ K
    {
        const uint64_t L = 1ULL << 60;
        const std::vector<uint64_t> pool = {17ULL, 29ULL, 43ULL, 1009ULL, 1013ULL, 1048573ULL};
        const uint64_t b = 17ULL + 29ULL;                        // 46 in S1 (not in K!)
        const uint64_t d1 = 1048573ULL * 1013ULL;                // 1,062,204,449 (S1)
        const uint64_t sub = d1 + 43ULL;                         // 1,062,204,492 (D2, divisible by 46!)
        const uint64_t Tp = sub * 1009ULL;                       // 3-op 17C expr, divisible by 46
        CHECK(Tp < L && (Tp % b) == 0ULL, "Move 17E-S1 Tp must be < 2^60 and divisible by b=46");
        const uint64_t T = Tp / b;                               // ~35b target, reachable in 5 ops via / 46

        reg_sched::PuzzleSpec spec;
        spec.starting_values = pool;
        spec.targets = {T};
        spec.value_limit = L;
        spec.num_registers = 48;
        triwalk::PuzzleContext ctx;
        ctx.init(spec);

        triwalk::ExactD2Index ed2;
        const uint64_t sq = triwalk::isqrt_u64(T);
        ed2.build(ctx, pool, std::max<uint64_t>(2ULL, sq >> 6),
                  std::min<uint64_t>(T - 1ULL, sq << 3), 16000, sq, T);

        triwalk::ExactD2V10SearchOptions sopts;
        sopts.max_new_ops = 5;
        sopts.enable_17a = false;
        sopts.enable_17a_div = false;
        sopts.enable_17b = false;
        sopts.enable_17b_rev = false;
        sopts.enable_17c = false;
        sopts.enable_17d = false;
        sopts.enable_17e = false;
        sopts.enable_17f = false;
        sopts.enable_17e_s1 = true;
        sopts.div_17e_s1_count = 32;
        sopts.time_cap_ms = 250.0;

        triwalk::ExactD2V10Telemetry telem;
        triwalk::FastRng rng(10101ULL);
        auto cands = triwalk::search_exact_d2_v8_single(ed2, T, sopts, nullptr, true, nullptr, &telem, &rng);
        CHECK(!cands.empty() && cands[0].cost() <= 5 && cands[0].kind == 10 && telem.hits_17e_s1 > 0,
              "Move 17E-S1 must recover target T = ((d1 + 43) * 1009) / (17 + 29) in <= 5 ops with kind=10");
        if (!cands.empty()) {
            check_dual_verify("synth_v10_17e_s1_5op", L, pool, {T}, cands[0].added, 5);
        }
    }

    // 2. Move 17G (17F-Wide): excl == 4 internal shared hub (rc == 2) collapsed to 3 ops via S1_17f_low
    {
        const uint64_t L = 1ULL << 60;
        const uint64_t m = 53000ULL + 1019ULL;                   // 54,019 (S1 sum in S1_17f_low, below band_lo!)
        const uint64_t q = 1048583000ULL + 1021ULL;              // 1,048,584,021 (S1 sum in S1_17f_high!)
        const uint64_t H = m * q;                                // ~46b internal shared hub (ONLY 3 ops via 17F-Wide)
        const uint64_t base = H - (19ULL + 31ULL + 53ULL + 1019ULL);
        const uint64_t u1 = base + 19ULL;
        const uint64_t u2 = u1 + 31ULL;
        const uint64_t u3 = u2 + 53ULL;
        const uint64_t T1 = H + 19ULL;
        const uint64_t T2 = H + 31ULL;
        const std::vector<uint64_t> starts = {19ULL, 31ULL, 53ULL, 1019ULL, 1021ULL, 53000ULL, 1048583000ULL, base};
        const std::vector<uint64_t> targets = {T1, T2};

        triwalk::PuzzleRecord pz;
        pz.id = "synth_v10_17f_wide_hub";
        pz.spec.starting_values = starts;
        pz.spec.targets = targets;
        pz.spec.value_limit = L;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = pz.id;
        pz.verifier_puzzle.registers = 48;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(L);
        for (uint64_t v : starts) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);
        std::vector<uint64_t> init_V = starts;
        for (uint64_t v : {u1, u2, u3, H, T1, T2}) init_V.push_back(v);

        triwalk::ClosureScratch sc;
        triwalk::ClosureDag dag;
        CHECK(triwalk::run_forward_closure(ctx, init_V, ctx.unique_targets, dag, sc, false),
              "17F-Wide hub DAG must close");
        triwalk::build_dag_children(dag);

        triwalk::ExactD2Index ed2;
        triwalk::ExactD2V10Telemetry telem_on;
        triwalk::FastRng rng_on(10102ULL);
        auto mvs_on = triwalk::find_exact_d2_v8_moves(
            ctx, dag, ed2, nullptr, rng_on, true, false, 8, 4, 250.0, 5, &telem_on,
            false, false, true, true, nullptr);
        bool found_17f_wide = false;
        for (const auto& mv : mvs_on) {
            if (mv.kind == 11 && mv.net_saving() >= 1) {
                found_17f_wide = true;
                auto sr = reg_sched::try_schedule_48(pz.spec, mv.cand_V, 0, 10102ULL);
                auto dv = triwalk::strict_verify_program(pz, sr.program);
                CHECK(sr.feasible && dv.valid && dv.length <= 5,
                      "17F-Wide internal hub move must strictly verify with <= 5 ops");
                break;
            }
        }
        CHECK(found_17f_wide && telem_on.hits_17f_wide > 0,
              "Move 17F-Wide must collapse internal rc>=2 excl==4 hub with kind=11");

        // Verify --no-17g silences 17F-Wide completely
        triwalk::ExactD2V10Telemetry telem_off;
        triwalk::FastRng rng_off(10102ULL);
        (void)triwalk::find_exact_d2_v8_moves(
            ctx, dag, ed2, nullptr, rng_off, true, false, 8, 4, 150.0, 5, &telem_off,
            false, false, true, false, nullptr);
        CHECK(telem_off.hits_17f_wide == 0 && telem_off.hits_17e_s1 == 0,
              "--no-17g must emit zero 17F-Wide and 17E-S1 hits");
    }

    // 3. Move 20: Joint 2-Helper Pair-Collapse (2 -> 1 synthetic compression test!)
    {
        const uint64_t L = 1ULL << 60;
        const uint64_t a = 100003ULL;
        const uint64_t b = 200003ULL;
        const uint64_t c = 300007ULL;
        const uint64_t d = 500021ULL;
        const uint64_t s_cb = c - b;               // 100,004
        const uint64_t s_db = d - b;               // 300,018
        const uint64_t k1 = 1000003ULL;
        const uint64_t k1s = k1 - s_cb;            // 899,999
        const uint64_t k2 = 2000033ULL;
        const uint64_t k2s = k2 - s_db;            // 1,700,015

        const uint64_t w = a + b;                  // 300,006 (hidden 1-op bridge in D1!)
        const uint64_t h1 = a + c;                 // 400,010 (rc == 2 helper)
        const uint64_t h2 = a + d;                 // 600,024 (rc == 2 helper, sibling via parent a)
        const uint64_t T1 = h1 + b;                // 600,013 == w + c
        const uint64_t T2 = h2 + b;                // 800,027 == w + d
        const uint64_t T3 = h1 + k1s;              // 1,300,009 == w + k1
        const uint64_t T4 = h2 + k2s;              // 2,300,039 == w + k2

        const std::vector<uint64_t> starts = {a, b, c, d, s_cb, s_db, k1, k1s, k2, k2s};
        const std::vector<uint64_t> targets = {T1, T2, T3, T4};

        triwalk::PuzzleRecord pz;
        pz.id = "synth_v10_pair_collapse_2to1";
        pz.spec.starting_values = starts;
        pz.spec.targets = targets;
        pz.spec.value_limit = L;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = pz.id;
        pz.verifier_puzzle.registers = 48;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(L);
        for (uint64_t v : starts) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);
        std::vector<uint64_t> V = starts;
        for (uint64_t v : {h1, h2, T1, T2, T3, T4}) V.push_back(v);

        // Confirm single-node quenching CANNOT drop either h1 or h2 (stays at 6 non-start ops!)
        triwalk::ClosureScratch sc;
        CHECK(triwalk::quench_value_set(ctx, V, sc, nullptr, false),
              "Pair-collapse initial V must be reachable");
        CHECK(triwalk::non_start_count(ctx, V) == 6,
              "Single-node quench must NOT collapse coupled pair (h1, h2); expected 6 ops");

        triwalk::ClosureDag dag;
        CHECK(triwalk::run_forward_closure(ctx, V, ctx.unique_targets, dag, sc, false),
              "Pair-collapse DAG must close");
        triwalk::build_dag_children(dag);

        triwalk::ExactD2Index ed2;
        triwalk::FastRng rng(10103ULL);
        triwalk::PairCollapseOptions popts;
        popts.max_pairs = 300;
        popts.max_broken = 6;
        popts.max_returned = 4;
        popts.time_cap_ms = 200.0;
        triwalk::PairCollapseTelemetry ptelem;
        auto mvs = triwalk::find_pair_collapse_moves(ctx, dag, ed2, sc, rng, popts, &ptelem);
        CHECK(!mvs.empty() && ptelem.hits_2to1 >= 1 && mvs[0].net_saving >= 1 && mvs[0].bridge_w == w,
              "Move 20 must collapse (h1, h2) -> w (2->1) with net_saving >= 1");
        if (!mvs.empty()) {
            auto sr = reg_sched::try_schedule_48(pz.spec, mvs[0].cand_V, 0, 10103ULL);
            auto dv = triwalk::strict_verify_program(pz, sr.program);
            CHECK(sr.feasible && dv.valid && dv.peak_live_regs <= 48 && dv.length == 5,
                  "Move 20 2->1 compressed DAG must pass try_schedule_48 + strict_verify_program with 5 ops");
        }
    }

    // 4. Upgrade 1: Generational Memetic Archive + Tabu-Hub Diverger + CLI Toggle Isolation
    {
        const uint64_t L = 1ULL << 60;
        const std::vector<uint64_t> starts = {7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL};
        const uint64_t h1 = 7ULL * 11ULL;          // 77
        const uint64_t h2 = 13ULL * 17ULL;         // 221
        const uint64_t h3 = 19ULL * 23ULL;         // 437
        const std::vector<uint64_t> targets = {
            h1 + 13ULL, h1 + 17ULL, h1 + 19ULL,
            h2 + 7ULL,  h2 + 11ULL, h2 + 23ULL,
            h3 + 7ULL,  h3 + 11ULL, h3 + 13ULL,
            h1 * 23ULL
        };

        triwalk::PuzzleRecord pz;
        pz.id = "synth_v10_gen_memetic_tabu_hub";
        pz.family = "shared";
        pz.spec.starting_values = starts;
        pz.spec.targets = targets;
        pz.spec.value_limit = L;
        pz.spec.num_registers = 48;
        pz.verifier_puzzle.id = pz.id;
        pz.verifier_puzzle.registers = 48;
        pz.verifier_puzzle.value_limit = static_cast<int64_t>(L);
        for (uint64_t v : starts) pz.verifier_puzzle.starting_values.push_back(static_cast<int64_t>(v));
        for (uint64_t v : targets) pz.verifier_puzzle.targets.push_back(static_cast<int64_t>(v));

        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);
        std::vector<uint64_t> init_V = starts;
        for (uint64_t v : {h1, h2, h3}) init_V.push_back(v);
        for (uint64_t t : targets) init_V.push_back(t);

        triwalk::EngineConfig cfg;
        cfg.seconds_per_puzzle = 0.6;
        cfg.enable_gen_memetic = true;
        cfg.enable_17g = true;
        cfg.enable_pair_collapse = true;

        auto th = triwalk::detail::build_tabu_hub_divergent_seed(ctx, init_V, cfg, 10104ULL, 0);
        CHECK(th.ok && !th.tabu_hubs.empty() && th.sched.feasible && th.sched.verified,
              "Tabu-Hub diverger must build a feasible verified divergent seed");
        if (th.ok) {
            auto dv = triwalk::strict_verify_program(pz, th.sched.program);
            CHECK(dv.valid && dv.peak_live_regs <= 48,
                  "Tabu-Hub diverger program must strictly verify");
            // Verify Elite Archive deduplication & 12-cap ordering
            std::vector<triwalk::TracedParent> arch;
            triwalk::ClosureScratch asc;
            CHECK(triwalk::add_to_elite_archive(arch, triwalk::trace_parent_values(ctx, init_V, asc), 12),
                  "Elite archive must accept initial parent");
            CHECK(!triwalk::add_to_elite_archive(arch, triwalk::trace_parent_values(ctx, init_V, asc), 12),
                  "Elite archive must reject duplicate zhash");
            (void)triwalk::add_to_elite_archive(arch, triwalk::trace_parent_program(ctx, th.sched.program), 12);
            CHECK(arch.size() <= 12, "Elite archive must respect cap=12");
        }

        // Verify all 3 v10 toggles cleanly disable their respective counters
        triwalk::EngineConfig cfg_off;
        cfg_off.seconds_per_puzzle = 0.5;
        cfg_off.enable_gen_memetic = false;
        cfg_off.enable_17g = false;
        cfg_off.enable_pair_collapse = false;
        auto sr0 = reg_sched::try_schedule_48(pz.spec, init_V, 0, 10104ULL);
        auto out_off = triwalk::solve_puzzle(pz, &sr0.program, cfg_off, 10104ULL, nullptr);
        CHECK(out_off.stats.valid &&
              out_off.stats.gen_memetic_rounds == 0 &&
              out_off.stats.tabu_hub_tries == 0 &&
              out_off.stats.exact_d2_hits_17e_s1 == 0 &&
              out_off.stats.exact_d2_hits_17f_wide == 0 &&
              out_off.stats.pair_collapse_tries == 0,
              "v10 toggles (--no-gen-memetic --no-17g --no-pair-collapse) must silence all v10 counters");
    }
}
int main() {
    std::cerr << "[1] forward_closure_and_quench\n" << std::flush;
    test_forward_closure_and_quench();
    std::cerr << "[2] descendant_quench_exact_equivalence\n" << std::flush;
    test_descendant_quench_exact_equivalence();
    std::cerr << "[3] mitm_and_ceiling_safe_division\n" << std::flush;
    test_mitm_and_ceiling_safe_division();
    std::cerr << "[4] multi_target_bridge_and_tabu\n" << std::flush;
    test_multi_target_bridge_and_tabu();
    std::cerr << "[5] high_ceiling_and_edge_cases\n" << std::flush;
    test_high_ceiling_and_edge_cases();
    std::cerr << "[6] io_roundtrip_and_real_puzzles\n" << std::flush;
    test_io_roundtrip_and_real_puzzles();
    std::cerr << "[7] rebuilder_beam_acyclicity\n" << std::flush;
    test_rebuilder_beam_acyclicity();
    std::cerr << "[8] v2_d2_mitm_and_ceiling_safety\n" << std::flush;
    test_v2_d2_mitm_and_ceiling_safety();
    std::cerr << "[9] v2_multiscale_cold_seeder\n" << std::flush;
    test_v2_multiscale_cold_seeder();
    std::cerr << "[10] v2_splice_schedule_and_helper_drop\n" << std::flush;
    test_v2_splice_schedule_and_helper_drop();
    std::cerr << "[11] v3_shifted_pollard_rho_and_overlay\n" << std::flush;
    test_v3_shifted_pollard_rho_and_overlay();
    std::cerr << "[12] v3_peak_shedding_and_rr2_integration\n" << std::flush;
    test_v3_peak_shedding_and_rr2_integration();
    std::cerr << "[13] v4_cross_merge_braider\n" << std::flush;
    test_v4_cross_merge_braider();
    std::cerr << "[14] v4_neutral_walk_ils_and_rrk\n" << std::flush;
    test_v4_neutral_walk_ils_and_rrk();
    std::cerr << "[15] v5_hub_insert_and_d2_local\n" << std::flush;
    test_v5_hub_insert_and_d2_local();
    std::cerr << "[16] v5_memetic_crossover_and_backbone_rrk\n" << std::flush;
    test_v5_memetic_crossover_and_backbone_rrk();
    std::cerr << "[17] v6_mitm3_off1xoff1_exactdiv_and_bilinear\n" << std::flush;
    test_v6_mitm3_off1xoff1_exactdiv_and_bilinear();
    std::cerr << "[18] v6_internal_lll_shared_hub\n" << std::flush;
    test_v6_internal_lll_shared_hub();
    std::cerr << "[19] v6_midtree_dominator_rr_and_integration\n" << std::flush;
    test_v6_midtree_dominator_rr_and_integration();
    std::cerr << "[20] v7_exact_d2_bilin_oracle_and_moves\n" << std::flush;
    test_v7_exact_d2_bilin_oracle_and_moves();
    std::cerr << "[21] v8_exact_d2_plus_moves\n" << std::flush;
    test_v8_exact_d2_plus_moves();
    std::cerr << "[22] v9_upgrades_17e_17f_move19_pruning\n" << std::flush;
    test_v9_upgrades_17e_17f_move19_pruning();
    std::cerr << "[23] v10_upgrades_gen_memetic_17g_pair_collapse\n" << std::flush;
    test_v10_upgrades_gen_memetic_17g_pair_collapse();

    std::cout << "test_triwalk_v10: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
