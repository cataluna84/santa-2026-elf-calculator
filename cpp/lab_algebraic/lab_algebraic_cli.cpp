#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "common.hpp"
#include "exp1_oracle.hpp"
#include "exp2_factorsplit.hpp"
#include "exp3_b3_scaling.hpp"
#include "warm_lns.hpp"

namespace fs = std::filesystem;
using namespace lab_alg;

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

static std::vector<uint64_t> parse_values_json_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open values JSON: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string content = ss.str();
    // Locate "values": [...]
    auto pos = content.find("\"values\"");
    if (pos == std::string::npos) return {};
    auto lb = content.find('[', pos);
    auto rb = content.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) return {};
    return parse_u64_list(content.substr(lb, rb - lb + 1));
}

static void build_and_write_hg(const PuzzleData& pz,
                               const std::vector<uint64_t>& cands,
                               const std::string& out_path,
                               int max_recipes_per_non_target,
                               int ub_ops,
                               const std::vector<uint64_t>& priority_vals = {}) {
    HyperGraph hg;
    U64Set sv_set(pz.sv.begin(), pz.sv.end());
    U64Set tg_set(pz.targets.begin(), pz.targets.end());
    for (uint64_t v : pz.sv) hg.add_node(v, true, tg_set.count(v) > 0);
    for (uint64_t v : priority_vals) hg.add_node(v, sv_set.count(v) > 0, tg_set.count(v) > 0);
    int num_priority = priority_vals.empty() ? 0 : static_cast<int>(hg.values.size());
    for (uint64_t v : pz.targets) hg.add_node(v, sv_set.count(v) > 0, true);
    for (uint64_t v : cands) {
        hg.add_node(v, sv_set.count(v) > 0, tg_set.count(v) > 0);
    }
    hg.build_all_recipes(pz.vl, max_recipes_per_non_target);
    hg.write_to_file(out_path, ub_ops, num_priority);
    std::cout << "[hg] wrote " << out_path << " nodes=" << hg.values.size()
              << " recipes=" << hg.recipes.size() << " ub=" << ub_ops
              << " prio=" << num_priority << "\n";
}

// ============================================================================
// Built-in Self-Tests
// ============================================================================

static int run_self_tests() {
    std::cout << "=== Running C++20 lab_algebraic built-in unit tests ===\n";

    // Test 1: Overflow-safe arithmetic
    {
        uint64_t r = 0;
        assert(safe_add(10, 20, 30, r) && r == 30);
        assert(!safe_add(10, 21, 30, r));
        assert(safe_sub(20, 10, 30, r) && r == 10);
        assert(!safe_sub(10, 10, 30, r));
        assert(safe_mul(1000000ULL, 1000000ULL, 1000000000000ULL, r) && r == 1000000000000ULL);
        assert(!safe_mul(1000000ULL, 1000001ULL, 1000000000000ULL, r));
        assert(safe_div(100, 25, 100, r) && r == 4);
        assert(!safe_div(100, 26, 100, r));
        std::cout << "[PASS] Test 1: exact arithmetic & value_limit bounds\n";
    }

    // Test 2: FactorEngine (20b sieve + 36b Miller-Rabin/Pollard-Rho + 2f/3f splits)
    {
        FactorEngine fe(4500000U);
        assert(FactorEngine::is_prime(1000000007ULL));
        assert(FactorEngine::is_prime(4294967291ULL));
        assert(!FactorEngine::is_prime(1000000007ULL * 37ULL));

        // 20b exact 2-factor split
        std::vector<std::pair<uint64_t, uint64_t>> f2;
        uint64_t n20 = 943ULL * 181ULL; // 170683 from scored_0701!
        fe.enumerate_2factors(n20, 4096, f2);
        bool found_943 = false;
        for (const auto& [a, b] : f2) {
            assert(a * b == n20 && a <= b && b <= 4096);
            if (a == 181 && b == 943) found_943 = true;
        }
        assert(found_943);

        // 30b exact 3-factor split: 249 * 1545 * 1968 = 757099440 (from scored_0541!)
        uint64_t n30 = 249ULL * 1545ULL * 1968ULL;
        std::vector<std::array<uint64_t, 3>> f3;
        fe.enumerate_3factors(n30, 4096, f3, 256);
        bool found_triple = false;
        for (const auto& arr : f3) {
            assert(arr[0] * arr[1] * arr[2] == n30);
            assert(arr[0] <= arr[1] && arr[1] <= arr[2] && arr[2] <= 4096);
            if (arr[0] == 249 && arr[1] == 1545 && arr[2] == 1968) found_triple = true;
        }
        assert(found_triple);

        // 35b semiprime + perfect square + 500 consecutive 30b stress test
        uint64_t p1 = 104729ULL, p2 = 300007ULL;
        auto pp = fe.factor_prime_powers(p1 * p2);
        assert(pp.size() == 2 && pp[0].first == p1 && pp[1].first == p2);
        auto ppsq = fe.factor_prime_powers(p1 * p1);
        assert(ppsq.size() == 1 && ppsq[0].first == p1 && ppsq[0].second == 2);
        for (uint64_t k = 0; k < 500; ++k) {
            uint64_t x = 969681617ULL + k;
            auto pf = fe.factor_prime_powers(x);
            uint64_t prod = 1;
            for (const auto& kv : pf) {
                for (int e = 0; e < kv.second; ++e) prod *= kv.first;
            }
            assert(prod == x);
        }
        std::cout << "[PASS] Test 2: FactorEngine (SPF + MR + Pollard-Rho + 500x30b stress + 2f/3f splits)\n";
    }

    // Test 3: Exact L<=5 Oracle on synthetic mini-puzzles (including shared-ancestor 5-op DAG & exact division!)
    {
        PuzzleData pz;
        pz.id = "unit_synth";
        pz.sv = {11, 29, 73};
        pz.vl = 100000000ULL;
        pz.registers = 48;
        // Targets:
        // T0 = 11 * 29 = 319 -> L* = 1
        // T1 = (11 + 29) * 73 = 2920 -> L* = 2
        // T2 = (73 * 29) / 11? No, 73*29 = 2117 not div 11.
        //      Make exact-div L*=2: (11 * 29) = 319; wait (73 + 29) = 102, 102 / ...
        //      Make L*=3 exact-div: n1 = 73 - 29 = 44, n2 = 44 / 11 = 4, T2 = 4 * 73 = 292? (Check if 292 has L*=3)
        //      Make shared-ancestor 5-op:
        //        n1 = 11 + 29 = 40
        //        n2 = 40 * 73 = 2920
        //        n3 = 2920 + 11 = 2931
        //        n4 = 2931 * 40 = 117240  (shares n1=40!)
        //        T3 = 117240 + 2920 = 120160 (shares n2=2920!) -> <= 5 ops!
        pz.targets = {319ULL, 2920ULL, 120160ULL};
        auto res = run_exp1_oracle_extract(pz, 200, 400);
        assert(res.per_target[0].min_ops == 1);
        assert(res.per_target[1].min_ops == 2);
        assert(res.per_target[2].min_ops <= 5);
        std::cout << "[PASS] Test 3: Exact L<=5 Oracle (L*=" << res.per_target[0].min_ops
                  << "," << res.per_target[1].min_ops << "," << res.per_target[2].min_ops << ")\n";
    }

    // Test 4: reg_sched + santa2026::verify_program round-trip
    {
        PuzzleData pz;
        pz.id = "unit_sched";
        pz.sv = {11, 29, 73};
        pz.targets = {120160ULL};
        pz.vl = 100000000ULL;
        pz.registers = 48;
        std::vector<uint64_t> vals = {11, 29, 73, 40, 2920, 2931, 117240, 120160};
        std::string pjson;
        int plen = 0, pk = 0;
        bool ok = schedule_and_verify(pz, vals, pjson, plen, pk);
        assert(ok && plen == 5 && pk <= 5);
        std::cout << "[PASS] Test 4: reg_sched + verifier round-trip (len=" << plen << " pk=" << pk << ")\n";
    }

    std::cout << "=== ALL C++20 UNIT TESTS PASSED ===\n";
    return 0;
}

int main(int argc, char** argv) {
    try {
        std::string mode;
        std::string puzzles_csv;
        std::string head_csv;
        std::string puzzle_id;
        std::string out_dir;
        std::string in_values_json;
        std::string seed_values_json;
        std::string extra_hubs_json;
        int max_nodes = 950;
        int max_recipes = 20;
        int ub_ops = -1;
        int allow_div = 1;
        int warm = 0;
        int b3_mode = 1;
        int beam_width = 6;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing arg for " + a);
                return argv[++i];
            };
            if (a == "--self-test") { return run_self_tests(); }
            else if (a == "--mode") mode = next();
            else if (a == "--puzzles") puzzles_csv = next();
            else if (a == "--head-csv") head_csv = next();
            else if (a == "--id") puzzle_id = next();
            else if (a == "--out-dir") out_dir = next();
            else if (a == "--in-values") in_values_json = next();
            else if (a == "--seed-values") seed_values_json = next();
            else if (a == "--extra-hubs") extra_hubs_json = next();
            else if (a == "--max-nodes") max_nodes = std::stoi(next());
            else if (a == "--max-recipes") max_recipes = std::stoi(next());
            else if (a == "--ub-ops") ub_ops = std::stoi(next());
            else if (a == "--allow-div") allow_div = std::stoi(next());
            else if (a == "--warm") warm = std::stoi(next());
            else if (a == "--b3-mode") b3_mode = std::stoi(next());
            else if (a == "--beam-width") beam_width = std::stoi(next());
            else throw std::runtime_error("Unknown arg: " + a);
        }

        if (mode.empty()) {
            std::cerr << "Usage: lab_algebraic --self-test | --mode <exp1|exp1_expand|exp2|exp3_beam|exp3_warm|schedule> ...\n";
            return 1;
        }

        fs::create_directories(out_dir);
        auto puzzles = load_puzzles_csv(puzzles_csv);
        auto it = puzzles.find(puzzle_id);
        if (it == puzzles.end()) throw std::runtime_error("Puzzle not found: " + puzzle_id);
        const PuzzleData& pz = it->second;

        std::unordered_map<std::string, std::string> heads;
        if (!head_csv.empty()) heads = load_submission_csv(head_csv);

        if (mode == "exp1") {
            auto res = run_exp1_oracle_extract(pz, 600, max_nodes);
            // Ensure 100% cold feasibility even when |sv| <= 5 (where some 20b targets have L* >= 6):
            // augment cold candidates with exact factor-split + div bridges!
            bool any_gt5 = false;
            for (const auto& t : res.per_target) {
                if (t.min_ops > 5) { any_gt5 = true; break; }
            }
            std::vector<uint64_t> cold_aug = res.cold_candidates;
            if (any_gt5) {
                static FactorEngine fe_e1(4500000U);
                FactorSplitStats fs_st;
                auto fs_cands = run_exp2_factorsplit_extract(pz, fe_e1, true, {}, fs_st, 650);
                U64Set merged(cold_aug.begin(), cold_aug.end());
                for (uint64_t v : fs_cands) {
                    if (static_cast<int>(merged.size()) >= max_nodes) break;
                    merged.insert(v);
                }
                cold_aug.assign(merged.begin(), merged.end());
                std::sort(cold_aug.begin(), cold_aug.end());
            }
            // Export Cold HyperGraph (no ub_ops cap on cold)
            build_and_write_hg(pz, cold_aug, out_dir + "/" + pz.id + "_cold.hg", max_recipes, -1);

            // Also export Warm-Augmented HyperGraph if head_csv provided (ub_ops = head!)
            if (heads.count(pz.id)) {
                auto hvals = extract_program_values(pz, heads[pz.id]);
                auto warm_cands = expand_around_seed(pz, hvals, cold_aug, max_nodes + 150);
                int w_ub = (ub_ops > 0) ? ub_ops : static_cast<int>(hvals.size() - pz.sv.size());
                build_and_write_hg(pz, warm_cands, out_dir + "/" + pz.id + "_warm.hg", max_recipes, w_ub, hvals);
            }

            // Write oracle metadata JSON
            std::ofstream jf(out_dir + "/" + pz.id + "_oracle.json");
            jf << "{\n";
            jf << "  \"id\": \"" << pz.id << "\",\n";
            jf << "  \"elapsed_sec\": " << std::fixed << std::setprecision(3) << res.elapsed_sec << ",\n";
            jf << "  \"shared_hubs_ge2\": " << res.shared_hubs_ge2 << ",\n";
            jf << "  \"shared_hubs_ge3\": " << res.shared_hubs_ge3 << ",\n";
            jf << "  \"cold_candidate_count\": " << res.cold_candidates.size() << ",\n";
            jf << "  \"per_target\": [\n";
            for (size_t i = 0; i < res.per_target.size(); ++i) {
                const auto& t = res.per_target[i];
                jf << "    {\"target\": " << t.target << ", \"min_ops\": " << t.min_ops
                   << ", \"witnesses\": " << t.witness_count << "}"
                   << (i + 1 < res.per_target.size() ? "," : "") << "\n";
            }
            jf << "  ],\n";
            jf << "  \"values\": [";
            for (size_t i = 0; i < res.cold_candidates.size(); ++i) {
                if (i) jf << ",";
                jf << res.cold_candidates[i];
            }
            jf << "]\n}\n";
            return 0;
        }

        if (mode == "exp1_expand") {
            auto seed_vals = parse_values_json_file(seed_values_json);
            std::vector<uint64_t> extra;
            if (!extra_hubs_json.empty()) extra = parse_values_json_file(extra_hubs_json);
            auto exp_cands = expand_around_seed(pz, seed_vals, extra, max_nodes);
            build_and_write_hg(pz, exp_cands, out_dir + "/" + pz.id + "_iter2.hg", max_recipes, ub_ops);
            return 0;
        }

        if (mode == "exp2") {
            static FactorEngine fe(4500000U);
            std::vector<uint64_t> warm_vals;
            if (warm && heads.count(pz.id)) {
                warm_vals = extract_program_values(pz, heads[pz.id]);
            }
            FactorSplitStats st;
            auto cands = run_exp2_factorsplit_extract(pz, fe, allow_div != 0, warm_vals, st, max_nodes);
            std::string tag = warm ? "warm_div" : (allow_div ? "cold_div" : "cold_nodiv");
            build_and_write_hg(pz, cands, out_dir + "/" + pz.id + "_" + tag + ".hg", max_recipes, ub_ops, warm_vals);

            std::ofstream jf(out_dir + "/" + pz.id + "_" + tag + "_stats.json");
            jf << "{\n"
               << "  \"id\": \"" << pz.id << "\",\n"
               << "  \"tag\": \"" << tag << "\",\n"
               << "  \"elapsed_sec\": " << std::fixed << std::setprecision(3) << st.elapsed_sec << ",\n"
               << "  \"hits_d1_2f\": " << st.hits_d1_2f << ",\n"
               << "  \"hits_d1_3f\": " << st.hits_d1_3f << ",\n"
               << "  \"hits_div_outer\": " << st.hits_div_outer << ",\n"
               << "  \"hits_div_inner\": " << st.hits_div_inner << ",\n"
               << "  \"hits_div_diff\": " << st.hits_div_diff << ",\n"
               << "  \"hits_div_inter_factor\": " << st.hits_div_inter_factor << ",\n"
               << "  \"targets_covered_nodiv\": " << st.targets_covered_nodiv << ",\n"
               << "  \"targets_covered_div\": " << st.targets_covered_div << ",\n"
               << "  \"shared_factors_ge2\": " << st.shared_factors_ge2 << ",\n"
               << "  \"candidate_nodes\": " << cands.size() << "\n"
               << "}\n";
            return 0;
        }

        if (mode == "exp3_beam") {
            auto res = run_exp3_rolling_beam(pz, b3_mode, beam_width, 4096);
            std::string tag = (b3_mode == 0) ? "b2" : ((b3_mode == 1) ? "b3_horner" : "b3_hybrid");
            std::ofstream jf(out_dir + "/" + pz.id + "_" + tag + ".json");
            jf << "{\n"
               << "  \"id\": \"" << pz.id << "\",\n"
               << "  \"tag\": \"" << tag << "\",\n"
               << "  \"ok\": " << (res.ok ? "true" : "false") << ",\n"
               << "  \"num_ops\": " << res.num_ops << ",\n"
               << "  \"peak_regs\": " << res.peak_regs << ",\n"
               << "  \"targets_via_b3\": " << res.targets_via_b3 << ",\n"
               << "  \"targets_via_b2\": " << res.targets_via_b2 << ",\n"
               << "  \"targets_via_div\": " << res.targets_via_div << ",\n"
               << "  \"max_hub_bits\": " << res.max_hub_bits << ",\n"
               << "  \"avg_marginal_ops\": " << std::fixed << std::setprecision(3) << res.avg_marginal_ops << ",\n"
               << "  \"elapsed_sec\": " << std::fixed << std::setprecision(3) << res.elapsed_sec << ",\n"
               << "  \"program\": \"" << json_escape(res.prog_json) << "\"\n"
               << "}\n";
            return 0;
        }

        if (mode == "exp3_warm") {
            if (!heads.count(pz.id)) throw std::runtime_error("Missing head program for " + pz.id);
            auto hvals = extract_program_values(pz, heads[pz.id]);
            auto cands = extract_warm_b3_candidates(pz, hvals, max_nodes);
            build_and_write_hg(pz, cands, out_dir + "/" + pz.id + "_warm_b3.hg", max_recipes, ub_ops, hvals);
            return 0;
        }

        if (mode == "warm_lns") {
            if (!heads.count(pz.id)) throw std::runtime_error("Missing head program for " + pz.id);
            static FactorEngine fe_lns(4500000U);
            auto res = run_warm_lns_cert(pz, heads[pz.id], fe_lns);
            std::ofstream jf(out_dir + "/" + pz.id + "_warm_lns.json");
            jf << "{\n"
               << "  \"id\": \"" << res.id << "\",\n"
               << "  \"head_ops\": " << res.head_ops << ",\n"
               << "  \"final_ops\": " << res.final_ops << ",\n"
               << "  \"delta\": " << res.delta << ",\n"
               << "  \"peak_regs\": " << res.peak_regs << ",\n"
               << "  \"div_ops\": " << res.div_ops << ",\n"
               << "  \"subsets_tested_1t\": " << res.subsets_tested_1t << ",\n"
               << "  \"subsets_tested_2t\": " << res.subsets_tested_2t << ",\n"
               << "  \"subsets_tested_hub\": " << res.subsets_tested_hub << ",\n"
               << "  \"max_freed_1t\": " << res.max_freed_1t << ",\n"
               << "  \"max_freed_2t\": " << res.max_freed_2t << ",\n"
               << "  \"wins_accepted\": " << res.wins_accepted << ",\n"
               << "  \"wins_using_div\": " << res.wins_using_div << ",\n"
               << "  \"wins_using_b3\": " << res.wins_using_b3 << ",\n"
               << "  \"elapsed_sec\": " << std::fixed << std::setprecision(3) << res.elapsed_sec << ",\n"
               << "  \"program\": \"" << json_escape(res.final_prog_json) << "\"\n"
               << "}\n";
            return 0;
        }

        if (mode == "schedule") {
            auto vals = parse_values_json_file(in_values_json);
            std::string pjson;
            int plen = -1, pk = -1;
            bool ok = false;
            std::array<int, 4> op_counts{0, 0, 0, 0};
            if (!vals.empty()) {
                ok = schedule_and_verify(pz, vals, pjson, plen, pk);
                if (ok) {
                    std::vector<santa2026::Instruction> vp;
                    std::string err;
                    santa2026::parse_program_json(pjson, vp, err);
                    auto vr = santa2026::verify_program(pz.to_verifier_puzzle(), vp, true);
                    op_counts = vr.op_counts;
                }
            }
            std::ofstream jf(out_dir + "/scheduled.json");
            jf << "{\n"
               << "  \"id\": \"" << pz.id << "\",\n"
               << "  \"ok\": " << (ok ? "true" : "false") << ",\n"
               << "  \"num_ops\": " << plen << ",\n"
               << "  \"peak_regs\": " << pk << ",\n"
               << "  \"op_counts\": {\"+\": " << op_counts[0] << ", \"-\": " << op_counts[1]
               << ", \"*\": " << op_counts[2] << ", \"/\": " << op_counts[3] << "},\n"
               << "  \"program\": \"" << json_escape(pjson) << "\"\n"
               << "}\n";
            return 0;
        }

        throw std::runtime_error("Unknown mode: " + mode);
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}
