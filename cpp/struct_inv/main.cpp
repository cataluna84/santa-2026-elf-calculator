// Clean-Room Exact Generator-Inversion & Structural Compiler CLI (cpp/struct_inv/).
// Supports:
//   --mode cold         : Pure from-scratch structural compilation (M1 shared + M2 mult + M3 mixed)
//   --mode warm_inject  : Warm-Hub-Inject on top of --init CSV (strict wins + bounded basin-escape)

#include "common.hpp"
#include "dag_builder.hpp"
#include "module_mixed.hpp"
#include "module_mult.hpp"
#include "module_shared.hpp"
#include "nt.hpp"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using namespace struct_inv;

struct PuzzleReport {
    std::string id;
    std::string mode;
    int n_targets = 0;
    bool valid = false;
    int ops = 0;
    int peak = 0;
    int div_ops = 0;
    int target_reuses = 0;
    std::string winning_strategy;

    int m1_ops = -1;
    int m2_ops = -1;
    int m3_ops = -1;
    SharedTelemetry stel;
    MultTelemetry mtel;
    MixedTelemetry mxtel;
    WarmInjectTelemetry wtel;
    double elapsed_ms = 0.0;
};

std::vector<std::string> parse_ids_arg(const std::string& arg) {
    std::vector<std::string> ids;
    std::ifstream ifs(arg);
    if (ifs) {
        std::string line;
        while (std::getline(ifs, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
                line.pop_back();
            }
            if (!line.empty()) ids.push_back(line);
        }
        return ids;
    }
    std::stringstream ss(arg);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) ids.push_back(tok);
    }
    return ids;
}

void write_report_json(const std::string& path, const std::vector<PuzzleReport>& reps) {
    std::ofstream ofs(path);
    if (!ofs) throw std::runtime_error("Cannot write JSON report: " + path);
    ofs << "{\n  \"puzzles\": [\n";
    for (std::size_t i = 0; i < reps.size(); ++i) {
        const auto& r = reps[i];
        ofs << "    {\n";
        ofs << "      \"id\": \"" << json_escape(r.id) << "\",\n";
        ofs << "      \"mode\": \"" << json_escape(r.mode) << "\",\n";
        ofs << "      \"n_targets\": " << r.n_targets << ",\n";
        ofs << "      \"valid\": " << (r.valid ? "true" : "false") << ",\n";
        ofs << "      \"ops\": " << r.ops << ",\n";
        ofs << "      \"peak_regs\": " << r.peak << ",\n";
        ofs << "      \"div_ops\": " << r.div_ops << ",\n";
        ofs << "      \"target_reuses\": " << r.target_reuses << ",\n";
        ofs << "      \"winning_strategy\": \"" << json_escape(r.winning_strategy) << "\",\n";
        ofs << "      \"m1_ops\": " << r.m1_ops << ",\n";
        ofs << "      \"m2_ops\": " << r.m2_ops << ",\n";
        ofs << "      \"m3_ops\": " << r.m3_ops << ",\n";
        ofs << "      \"atoms\": [";
        for (std::size_t k = 0; k < r.stel.atoms.size(); ++k) {
            if (k > 0) ofs << ", ";
            ofs << r.stel.atoms[k];
        }
        ofs << "],\n";
        ofs << "      \"mdl_hubs_found\": " << r.stel.mdl_hubs_found << ",\n";
        ofs << "      \"prefix_hits\": " << r.stel.prefix_hits << ",\n";
        ofs << "      \"monomials_used\": " << r.stel.monomials_used << ",\n";
        ofs << "      \"m1_exact_div\": " << r.stel.exact_div_edges << ",\n";
        ofs << "      \"m1_t2t_edges\": " << r.stel.target_to_target_edges << ",\n";
        ofs << "      \"exact_smooth_targets\": " << r.mtel.exact_smooth_targets << ",\n";
        ofs << "      \"shifted_smooth_targets\": " << r.mtel.shifted_smooth_targets << ",\n";
        ofs << "      \"jvasc_contractions\": " << r.mtel.jvasc_contractions << ",\n";
        ofs << "      \"m2_exact_div\": " << r.mtel.exact_div_edges << ",\n";
        ofs << "      \"basis_primes\": " << r.mtel.basis_primes << ",\n";
        ofs << "      \"mixed_partitioned\": " << (r.mxtel.partitioned ? "true" : "false") << ",\n";
        ofs << "      \"s_out_count\": " << r.mxtel.s_out_count << ",\n";
        ofs << "      \"c_dom_count\": " << r.mxtel.c_dom_count << ",\n";
        ofs << "      \"s_out_ops\": " << r.mxtel.s_out_ops << ",\n";
        ofs << "      \"best_radix\": " << r.mxtel.best_radix << ",\n";
        ofs << "      \"warm_init_ops\": " << r.wtel.init_ops << ",\n";
        ofs << "      \"warm_out_ops\": " << r.wtel.out_ops << ",\n";
        ofs << "      \"warm_strict_saved\": " << r.wtel.strict_saved << ",\n";
        ofs << "      \"warm_missing_hubs\": " << r.wtel.missing_hubs_found << ",\n";
        ofs << "      \"warm_injected_hubs\": " << r.wtel.injected_hubs << ",\n";
        ofs << "      \"warm_targets_rewired\": " << r.wtel.targets_rewired << ",\n";
        ofs << "      \"warm_basin_escape\": " << (r.wtel.basin_escape_used ? "true" : "false") << ",\n";
        ofs << "      \"warm_mode_detail\": \"" << json_escape(r.wtel.mode_detail) << "\",\n";
        ofs << "      \"elapsed_ms\": " << std::fixed << std::setprecision(2) << r.elapsed_ms << "\n";
        ofs << "    }" << (i + 1 < reps.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv;
    std::string ids_arg;
    std::string mode = "cold";
    std::string init_csv;
    std::string out_csv;
    std::string out_json;
    int threads = 1;
    int inject_slack = 6;
    uint64_t seed = 20260722ULL;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (a == "--puzzles") puzzles_csv = need(a);
        else if (a == "--ids") ids_arg = need(a);
        else if (a == "--mode") mode = need(a);
        else if (a == "--init") init_csv = need(a);
        else if (a == "--out-csv") out_csv = need(a);
        else if (a == "--out-json") out_json = need(a);
        else if (a == "--threads") threads = std::max(1, std::stoi(need(a)));
        else if (a == "--inject-slack") inject_slack = std::max(0, std::stoi(need(a)));
        else if (a == "--seed") seed = std::stoull(need(a));
        else if (a == "--help" || a == "-h") {
            std::cerr << "Usage: " << argv[0]
                      << " --puzzles <csv> [--ids <file|list>] --mode <cold|warm_inject>"
                      << " [--init <csv>] --out-csv <csv> [--out-json <json>]"
                      << " [--threads N] [--inject-slack K] [--seed S]\n";
            return 0;
        }
    }

    if (puzzles_csv.empty() || out_csv.empty()) {
        std::cerr << "Required: --puzzles <csv> and --out-csv <csv>\n";
        return 2;
    }
    if (mode != "cold" && mode != "warm_inject") {
        std::cerr << "Invalid --mode (must be 'cold' or 'warm_inject'): " << mode << "\n";
        return 2;
    }
    if (mode == "warm_inject" && init_csv.empty()) {
        std::cerr << "--mode warm_inject requires --init <csv>\n";
        return 2;
    }

    auto all_puzzles = load_puzzles_csv(puzzles_csv);
    std::vector<PuzzleData> puzzles;
    if (!ids_arg.empty()) {
        auto id_list = parse_ids_arg(ids_arg);
        std::unordered_map<std::string, std::size_t> by_id;
        for (std::size_t i = 0; i < all_puzzles.size(); ++i) by_id[all_puzzles[i].id] = i;
        for (const auto& id : id_list) {
            auto it = by_id.find(id);
            if (it != by_id.end()) puzzles.push_back(all_puzzles[it->second]);
        }
    } else {
        puzzles = std::move(all_puzzles);
    }

    std::unordered_map<std::string, std::vector<santa2026::Instruction>> init_progs;
    if (!init_csv.empty()) {
        init_progs = load_programs_csv(init_csv);
    }

    const int nP = static_cast<int>(puzzles.size());
    std::vector<std::pair<std::string, std::vector<santa2026::Instruction>>> out_rows(
        static_cast<std::size_t>(nP));
    std::vector<PuzzleReport> reports(static_cast<std::size_t>(nP));

    int invalid_count = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(+ : invalid_count)
#endif
    for (int idx = 0; idx < nP; ++idx) {
        auto t0 = std::chrono::steady_clock::now();
        const auto& pz = puzzles[static_cast<std::size_t>(idx)];
        PuzzleReport rep;
        rep.id = pz.id;
        rep.mode = mode;
        rep.n_targets = static_cast<int>(pz.targets.size());

        CompileOutcome best;
        uint64_t pseed = seed + static_cast<uint64_t>(idx) * 1009ULL;

        if (mode == "cold") {
            auto mp = partition_mixed_targets(pz.targets);
            CompileOutcome c1 = compile_shared_cold(pz, pseed, rep.stel);
            if (c1.valid) rep.m1_ops = c1.ops;

            CompileOutcome c2 = compile_mult_cold(pz, pseed + 37ULL, rep.mtel);
            if (c2.valid) rep.m2_ops = c2.ops;

            best = is_better(c1, c2) ? c1 : c2;

            if (mp.is_mixed) {
                CompileOutcome c3 = compile_mixed_cold(pz, pseed + 73ULL, rep.mxtel);
                if (c3.valid) {
                    rep.m3_ops = c3.ops;
                    if (is_better(c3, best)) best = c3;
                }
            }

            // Absolute safety fallback: if all modules failed scheduling (should never happen),
            // compile with guaranteed radix-256 Horner
            if (!best.valid) {
                ValueDag vd;
                vd.init(pz);
                best = synthesize_cdom_on_base(pz, vd, pz.targets, 32, "fallback_radix32");
            }
        } else {
            auto it = init_progs.find(pz.id);
            if (it == init_progs.end()) {
                best = CompileOutcome{};
            } else {
                best = warm_hub_inject(pz, it->second, inject_slack, pseed, rep.wtel);
            }
        }

        auto t1 = std::chrono::steady_clock::now();
        rep.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (!best.valid) {
            invalid_count += 1;
        } else {
            rep.valid = true;
            rep.ops = best.ops;
            rep.peak = best.peak_regs;
            rep.div_ops = best.div_ops;
            rep.target_reuses = best.target_reuses;
            rep.winning_strategy = best.strategy;
            out_rows[static_cast<std::size_t>(idx)] = {pz.id, best.program};
        }
        reports[static_cast<std::size_t>(idx)] = std::move(rep);
    }

    int total_ops = 0;
    for (const auto& r : reports) {
        total_ops += r.ops;
        std::cout << "[" << r.mode << "] " << r.id
                  << " valid=" << (r.valid ? 1 : 0)
                  << " ops=" << r.ops
                  << " peak=" << r.peak
                  << " div=" << r.div_ops
                  << " strat=" << r.winning_strategy;
        if (mode == "cold") {
            std::cout << " (M1=" << r.m1_ops << " M2=" << r.m2_ops << " M3=" << r.m3_ops
                      << " atoms=" << r.stel.atoms.size()
                      << " pref=" << r.stel.prefix_hits
                      << " jvasc=" << r.mtel.jvasc_contractions << ")";
        } else {
            std::cout << " (init=" << r.wtel.init_ops
                      << " delta=" << (r.wtel.out_ops - r.wtel.init_ops)
                      << " miss=" << r.wtel.missing_hubs_found
                      << " inj=" << r.wtel.injected_hubs
                      << " detail=" << r.wtel.mode_detail << ")";
        }
        std::cout << " " << std::fixed << std::setprecision(1) << r.elapsed_ms << "ms\n";
    }
    std::cout << "SUMMARY mode=" << mode << " puzzles=" << nP
              << " valid=" << (nP - invalid_count) << "/" << nP
              << " total_ops=" << total_ops << "\n";

    if (invalid_count > 0) {
        std::cerr << "ERROR: " << invalid_count << " puzzles failed verification!\n";
        return 1;
    }

    write_programs_csv(out_csv, out_rows);
    if (!out_json.empty()) write_report_json(out_json, reports);
    return 0;
}
