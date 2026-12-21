// Clean-room CLI for cpp/dag_sa_lns:
// Non-Monotone Whole-DAG Simulated Annealing + Multi-Target Cone Ruin-and-Recreate LNS.

#include "dag.hpp"
#include "io.hpp"
#include "moves.hpp"
#include "sa_engine.hpp"
#include "scheduler.hpp"
#include "synth.hpp"
#include "types.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace dag_sa;

namespace {

std::vector<std::string> split_csv_arg(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == ',' || c == ' ' || c == '\n' || c == '\t') {
            if (!cur.empty()) {
                out.push_back(cur);
                cur.clear();
            }
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

void write_stats_json(const std::string& path, const std::vector<RunResult>& results) {
    std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << "{\n  \"results\": [\n";
    static constexpr const char* kMoveNames[4] = {
        "M1_hub_swap", "M2_cluster_rr", "M3_spec_insert", "M4_chain_div"
    };
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        out << "    {\n";
        out << "      \"puzzle_id\": \"" << json_escape(r.puzzle_id) << "\",\n";
        out << "      \"mode\": \"" << json_escape(r.mode_name) << "\",\n";
        out << "      \"valid\": " << (r.best_verified.valid ? "true" : "false") << ",\n";
        out << "      \"init_ops\": " << r.init_ops << ",\n";
        out << "      \"init_peak\": " << r.init_peak << ",\n";
        out << "      \"init_shared_ops\": " << r.init_shared_ops << ",\n";
        out << "      \"best_ops\": " << r.best_ops << ",\n";
        out << "      \"best_peak\": " << r.best_peak << ",\n";
        out << "      \"best_shared_ops\": " << r.best_shared_ops << ",\n";
        out << "      \"delta_ops\": " << (r.best_ops - r.init_ops) << ",\n";
        out << "      \"elapsed_sec\": " << std::fixed << std::setprecision(2) << r.elapsed_sec << ",\n";
        out << "      \"total_steps\": " << r.total_steps << ",\n";
        out << "      \"steps_per_sec\": " << std::fixed << std::setprecision(1)
            << (r.elapsed_sec > 0.0 ? static_cast<double>(r.total_steps) / r.elapsed_sec : 0.0) << ",\n";
        out << "      \"total_accepted\": " << r.total_accepted << ",\n";
        out << "      \"total_uphill\": " << r.total_uphill << ",\n";
        out << "      \"uphill_cascades\": " << r.uphill_cascades << ",\n";
        out << "      \"soft_cap_excursions\": " << r.soft_cap_excursions << ",\n";
        out << "      \"tier2_rescues\": " << r.tier2_rescues << ",\n";
        out << "      \"reheats\": " << r.reheats << ",\n";
        out << "      \"moves\": {\n";
        for (int m = 0; m < 4; ++m) {
            const auto& ms = r.move_stats[static_cast<std::size_t>(m)];
            out << "        \"" << kMoveNames[m] << "\": {"
                << "\"proposals\": " << ms.proposals
                << ", \"valid_cands\": " << ms.valid_cands
                << ", \"accepted\": " << ms.accepted
                << ", \"accepted_uphill\": " << ms.accepted_uphill
                << ", \"best_improvements\": " << ms.best_improvements
                << ", \"ops_saved_at_best\": " << ms.ops_saved_at_best
                << "}" << (m + 1 < 4 ? "," : "") << "\n";
        }
        out << "      }\n";
        out << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv;
    std::string init_csv;
    std::string ids_arg;
    std::string mode = "sa";  // sa | monotone | cold_sa
    std::string out_csv;
    std::string out_json;
    double seconds_per_puzzle = 180.0;
    int threads = 4;
    uint64_t base_seed = 2201ULL;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--puzzles") puzzles_csv = need(a);
        else if (a == "--init") init_csv = need(a);
        else if (a == "--ids") ids_arg = need(a);
        else if (a == "--mode") mode = need(a);
        else if (a == "--seconds-per-puzzle") seconds_per_puzzle = std::stod(need(a));
        else if (a == "--threads") threads = std::stoi(need(a));
        else if (a == "--seed") base_seed = std::stoull(need(a));
        else if (a == "--out-csv") out_csv = need(a);
        else if (a == "--out-json") out_json = need(a);
        else {
            std::cerr << "Unknown arg: " << a << "\n";
            return 2;
        }
    }

    if (puzzles_csv.empty() || ids_arg.empty() || out_csv.empty()) {
        std::cerr << "Usage: dag_sa_lns --puzzles <puzzles.csv> [--init <init.csv>] "
                     "--ids <id1,id2,...> --mode <sa|monotone|cold_sa> "
                     "--seconds-per-puzzle <sec> --threads <N> --seed <S> "
                     "--out-csv <out.csv> [--out-json <stats.json>]\n";
        return 2;
    }

    auto puzzles = load_puzzles_csv(puzzles_csv);
    if (puzzles.empty()) {
        std::cerr << "Failed to load puzzles from " << puzzles_csv << "\n";
        return 1;
    }
    std::unordered_map<std::string, std::string> init_map;
    if (!init_csv.empty()) {
        init_map = load_programs_csv(init_csv);
    }

    auto ids = split_csv_arg(ids_arg);
    std::unordered_map<std::string, std::string> out_progs;
    std::vector<RunResult> results;
    results.reserve(ids.size());

    int total_init = 0;
    int total_best = 0;

    for (std::size_t idx = 0; idx < ids.size(); ++idx) {
        const std::string& pid = ids[idx];
        auto pit = puzzles.find(pid);
        if (pit == puzzles.end()) {
            std::cerr << "Puzzle ID not found: " << pid << "\n";
            return 1;
        }

        SaConfig cfg;
        cfg.seconds = seconds_per_puzzle;
        cfg.threads = threads;
        cfg.seed = base_seed + static_cast<uint64_t>(idx) * 1009ULL;
        if (mode == "monotone") {
            cfg.monotone = true;
            cfg.cold_start = false;
        } else if (mode == "cold_sa") {
            cfg.monotone = false;
            cfg.cold_start = true;
        } else if (mode == "sa") {
            cfg.monotone = false;
            cfg.cold_start = false;
        } else {
            std::cerr << "Unknown mode: " << mode << "\n";
            return 2;
        }

        std::string init_js;
        if (!cfg.cold_start) {
            auto iit = init_map.find(pid);
            if (iit == init_map.end()) {
                std::cerr << "Missing init program for " << pid << "\n";
                return 1;
            }
            init_js = iit->second;
        }

        RunResult r = run_dag_sa_lns(pit->second, init_js, cfg);
        if (!r.best_verified.valid) {
            std::cerr << "FAILED to produce valid program for " << pid
                      << ": " << r.best_verified.error << "\n";
            return 1;
        }

        out_progs[pid] = r.best_verified.canonical_json;
        total_init += r.init_ops;
        total_best += r.best_ops;

        std::cout << "[" << mode << "] " << pid
                  << " init=" << r.init_ops << "(pk" << r.init_peak << ",sh=" << r.init_shared_ops << ")"
                  << " -> best=" << r.best_ops << "(pk" << r.best_peak << ",sh=" << r.best_shared_ops << ")"
                  << " delta=" << (r.best_ops - r.init_ops)
                  << " steps=" << r.total_steps
                  << " (" << std::fixed << std::setprecision(0)
                  << (r.elapsed_sec > 0.0 ? static_cast<double>(r.total_steps) / r.elapsed_sec : 0.0) << "/s)"
                  << " acc=" << r.total_accepted
                  << " uphill=" << r.total_uphill
                  << " casc=" << r.uphill_cascades
                  << " soft=" << r.soft_cap_excursions
                  << " t2=" << r.tier2_rescues
                  << " M1..4=[" << r.move_stats[0].ops_saved_at_best << ","
                  << r.move_stats[1].ops_saved_at_best << ","
                  << r.move_stats[2].ops_saved_at_best << ","
                  << r.move_stats[3].ops_saved_at_best << "]"
                  << " dt=" << std::fixed << std::setprecision(1) << r.elapsed_sec << "s\n"
                  << std::flush;

        results.push_back(std::move(r));
        // Checkpoint CSV after every puzzle
        write_programs_csv(out_csv, ids, out_progs);
        if (!out_json.empty()) write_stats_json(out_json, results);
    }

    std::cout << "[" << mode << " TOTAL] puzzles=" << ids.size()
              << " init=" << total_init << " best=" << total_best
              << " delta=" << (total_best - total_init) << "\n"
              << std::flush;
    return 0;
}
