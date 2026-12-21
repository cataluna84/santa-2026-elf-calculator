#include "collapse_engine.hpp"
#include "exact_verify.hpp"
#include "io.hpp"
#include "types.hpp"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace d3wc;

namespace {

std::vector<std::string> split_csv_arg(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(tok);
    }
    return out;
}

void write_results_json(const std::string& path, const std::vector<CollapseResult>& results) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("Cannot open out-json: " + path);
    f << std::fixed << std::setprecision(2);
    f << "{\n  \"results\": [\n";
    for (std::size_t idx = 0; idx < results.size(); ++idx) {
        const auto& r = results[idx];
        double avg_d3 = (r.d3_tables_built > 0)
            ? (static_cast<double>(r.sum_d3_size) / static_cast<double>(r.d3_tables_built))
            : 0.0;
        f << "    {\n";
        f << "      \"id\": \"" << r.puzzle_id << "\",\n";
        f << "      \"valid\": " << (r.valid ? "true" : "false") << ",\n";
        f << "      \"init_ops\": " << r.init_ops << ",\n";
        f << "      \"final_ops\": " << r.final_ops << ",\n";
        f << "      \"delta_ops\": " << r.delta_ops << ",\n";
        f << "      \"init_peak_live\": " << r.init_peak_live << ",\n";
        f << "      \"final_peak_live\": " << r.final_peak_live << ",\n";
        f << "      \"delta_peak_live\": " << r.delta_peak_live << ",\n";
        f << "      \"cones_attempted\": " << r.cones_attempted << ",\n";
        f << "      \"passes_completed\": " << r.passes_completed << ",\n";
        f << "      \"tables_built\": " << r.tables_built << ",\n";
        f << "      \"d3_tables_built\": " << r.d3_tables_built << ",\n";
        f << "      \"avg_d3_size\": " << avg_d3 << ",\n";
        f << "      \"max_d3_size\": " << r.max_d3_size << ",\n";
        f << "      \"strict_alg_hits\": " << r.strict_alg_hits << ",\n";
        f << "      \"cones_with_strict_hit\": " << r.cones_with_strict_hit << ",\n";
        f << "      \"accepted_op_wins\": " << r.accepted_op_wins << ",\n";
        f << "      \"accepted_peak_ties\": " << r.accepted_peak_ties << ",\n";
        f << "      \"reg_rejects_total\": " << r.reg_rejects_total << ",\n";
        f << "      \"reg_reject_cones\": " << r.reg_reject_cones << ",\n";
        f << "      \"target_wins\": " << r.target_wins << ",\n";
        f << "      \"hub_wins\": " << r.hub_wins << ",\n";
        f << "      \"cascade_wins\": " << r.cascade_wins << ",\n";
        f << "      \"skeleton_wins\": " << r.skeleton_wins << ",\n";
        f << "      \"local_wins\": " << r.local_wins << ",\n";
        f << "      \"diverse_wins\": " << r.diverse_wins << ",\n";
        f << "      \"sched_tier_counts\": [" << r.sched_tier_counts[1] << "," << r.sched_tier_counts[2] << "," << r.sched_tier_counts[3] << "],\n";
        f << "      \"timing_ms\": {\"table_build_ms\": " << r.table_build_ms
          << ", \"search_ms\": " << r.search_ms
          << ", \"sched_ms\": " << r.sched_ms
          << ", \"total_ms\": " << r.total_ms << "},\n";

        // init_cone_hist
        f << "      \"init_cone_hist\": {";
        bool first = true;
        for (const auto& [sz, hb] : r.init_cone_hist) {
            if (!first) f << ", ";
            first = false;
            f << "\"" << sz << "\": {\"all\": " << hb.all << ", \"target\": " << hb.target << ", \"hub\": " << hb.hub << "}";
        }
        f << "},\n";

        // per_cone_size
        f << "      \"per_cone_size\": {";
        first = true;
        for (const auto& [sz, cs] : r.per_cone_size) {
            if (!first) f << ", ";
            first = false;
            f << "\"" << sz << "\": {\"attempted\": " << cs.attempted
              << ", \"alg_hits\": " << cs.alg_hits
              << ", \"accepted_wins\": " << cs.accepted_wins
              << ", \"ops_saved\": " << cs.ops_saved
              << ", \"reg_rejects\": " << cs.reg_rejects << "}";
        }
        f << "},\n";

        // per_template (non-zero entries only)
        f << "      \"per_template\": {";
        first = true;
        for (int ti = 0; ti < static_cast<int>(TemplateKind::Count); ++ti) {
            const auto& ts = r.per_template[static_cast<std::size_t>(ti)];
            if (ts.alg_hits == 0 && ts.accepted_wins == 0 && ts.accepted_ties == 0 && ts.reg_rejects == 0) continue;
            if (!first) f << ", ";
            first = false;
            f << "\"" << template_name(static_cast<TemplateKind>(ti)) << "\": {"
              << "\"alg_hits\": " << ts.alg_hits
              << ", \"accepted_wins\": " << ts.accepted_wins
              << ", \"accepted_ties\": " << ts.accepted_ties
              << ", \"ops_saved\": " << ts.ops_saved
              << ", \"reg_rejects\": " << ts.reg_rejects << "}";
        }
        f << "}\n";
        f << "    }" << (idx + 1 < results.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_path;
    std::string init_path;
    std::string ids_arg;
    std::string out_csv;
    std::string out_json;
    CollapseConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
            return argv[++i];
        };
        if (a == "--puzzles") puzzles_path = need(a);
        else if (a == "--init") init_path = need(a);
        else if (a == "--ids") ids_arg = need(a);
        else if (a == "--out-csv") out_csv = need(a);
        else if (a == "--out-json") out_json = need(a);
        else if (a == "--max-bank") cfg.max_bank = std::stoi(need(a));
        else if (a == "--min-cone") cfg.min_cone = std::stoi(need(a));
        else if (a == "--max-d3") cfg.max_d3 = static_cast<std::size_t>(std::stoull(need(a)));
        else if (a == "--seconds-per-puzzle") cfg.seconds_per_puzzle = std::stod(need(a));
        else if (a == "--threads") cfg.num_threads = std::stoi(need(a));
        else if (a == "--seed") cfg.seed = std::stoull(need(a));
        else if (a == "--no-skeleton") cfg.enable_skeleton_pass = false;
        else if (a == "--no-diverse") cfg.enable_diverse_pass = false;
        else if (a == "--no-tie-break") cfg.enable_tie_break = false;
        else {
            std::cerr << "Unknown arg: " << a << "\n";
            return 2;
        }
    }

    if (puzzles_path.empty() || init_path.empty()) {
        std::cerr << "Usage: d3_warm_collapse --puzzles <puzzles.csv> --init <init.csv> "
                     "[--ids id1,id2,...] [--out-csv out.csv] [--out-json stats.json]\n";
        return 2;
    }

    auto all_puzzles = load_puzzles_csv(puzzles_path);
    auto init_progs = load_programs_csv(init_path);

    std::unordered_map<std::string, const Puzzle*> pmap;
    for (const auto& p : all_puzzles) pmap[p.id] = &p;

    std::vector<std::string> run_ids;
    if (!ids_arg.empty()) {
        run_ids = split_csv_arg(ids_arg);
    } else {
        for (const auto& p : all_puzzles) {
            if (init_progs.count(p.id)) run_ids.push_back(p.id);
        }
    }

    std::vector<CollapseResult> results;
    std::vector<std::pair<std::string, std::vector<Instruction>>> csv_rows;
    results.reserve(run_ids.size());
    csv_rows.reserve(run_ids.size());

    int tot_init = 0;
    int tot_final = 0;
    int tot_reg_rej = 0;
    int tot_strict_hits = 0;

    for (const auto& pid : run_ids) {
        auto pit = pmap.find(pid);
        auto iit = init_progs.find(pid);
        if (pit == pmap.end() || iit == init_progs.end()) {
            std::cerr << "Missing puzzle or init program for " << pid << "\n";
            return 1;
        }
        CollapseResult r = run_warm_collapse(*pit->second, iit->second, cfg);
        tot_init += r.init_ops;
        tot_final += r.final_ops;
        tot_reg_rej += r.reg_rejects_total;
        tot_strict_hits += r.strict_alg_hits;

        std::cout << "[" << pid << "] "
                  << r.init_ops << " -> " << r.final_ops << " (" << (r.delta_ops <= 0 ? "" : "+") << r.delta_ops << " ops) "
                  << "pk=" << r.init_peak_live << "->" << r.final_peak_live
                  << " wins=" << r.accepted_op_wins << "(T=" << r.target_wins << ",H=" << r.hub_wins << ",cas=" << r.cascade_wins << ")"
                  << " ties=" << r.accepted_peak_ties
                  << " hits=" << r.strict_alg_hits << " reg_rej=" << r.reg_rejects_total
                  << " tbls=" << r.d3_tables_built << " maxD3=" << r.max_d3_size
                  << " dt=" << std::fixed << std::setprecision(1) << (r.total_ms / 1000.0) << "s"
                  << " valid=" << (r.valid ? 1 : 0) << "\n" << std::flush;

        csv_rows.emplace_back(pid, r.program);
        results.push_back(std::move(r));
    }

    if (!out_csv.empty()) write_submission_csv(out_csv, csv_rows);
    if (!out_json.empty()) write_results_json(out_json, results);

    std::cout << "[TOTAL] n=" << results.size()
              << " init=" << tot_init << " final=" << tot_final
              << " delta=" << (tot_final - tot_init)
              << " strict_hits=" << tot_strict_hits
              << " reg_rej=" << tot_reg_rej << "\n" << std::flush;
    return 0;
}
