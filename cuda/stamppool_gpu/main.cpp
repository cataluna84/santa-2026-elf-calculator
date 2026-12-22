#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "common.hpp"
#include "gpu_pool.cuh"
#include "solver.hpp"

using namespace stamppool;

namespace {

std::vector<std::string> split_csv_ids(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(tok);
    }
    return out;
}

void write_stats_json(const std::string& path, const std::vector<PuzzleSolveStats>& stats) {
    std::ofstream ofs(path);
    ofs << "{\n  \"puzzles\": [\n";
    for (std::size_t i = 0; i < stats.size(); ++i) {
        const auto& s = stats[i];
        ofs << "    {\n";
        ofs << "      \"id\": \"" << s.puzzle_id << "\",\n";
        ofs << "      \"valid\": " << (s.valid ? "true" : "false") << ",\n";
        ofs << "      \"ops\": " << s.best_ops << ",\n";
        ofs << "      \"peak_live_regs\": " << s.peak_live_regs << ",\n";
        ofs << "      \"stamp_basis_ops\": " << s.stamp_basis_ops << ",\n";
        ofs << "      \"pruned_ops\": " << s.pruned_ops << ",\n";
        ofs << "      \"d1_half_init\": " << s.d1_half_init << ",\n";
        ofs << "      \"d1_half_peak\": " << s.d1_half_peak << ",\n";
        ofs << "      \"d2_half_init\": " << s.d2_half_init << ",\n";
        ofs << "      \"d2_half_peak\": " << s.d2_half_peak << ",\n";
        ofs << "      \"harvested_2t\": " << s.harvested_2t << ",\n";
        ofs << "      \"harvested_3t\": " << s.harvested_3t << ",\n";
        ofs << "      \"harvested_4t_plus\": " << s.harvested_4t_plus << ",\n";
        ofs << "      \"accepted_1t_direct\": " << s.accepted_1t_direct << ",\n";
        ofs << "      \"accepted_2t_hubs\": " << s.accepted_2t_hubs << ",\n";
        ofs << "      \"accepted_3t_hubs\": " << s.accepted_3t_hubs << ",\n";
        ofs << "      \"accepted_4t_plus_hubs\": " << s.accepted_4t_plus_hubs << ",\n";
        ofs << "      \"fallback_targets\": " << s.fallback_targets << ",\n";
        ofs << "      \"restarts_completed\": " << s.restarts_completed << ",\n";
        ofs << "      \"best_restart_idx\": " << s.best_restart_idx << ",\n";
        ofs << "      \"best_basis_half_ops\": " << s.best_basis_half_ops << ",\n";
        ofs << "      \"best_band_shift\": " << s.best_band_shift << ",\n";
        ofs << std::fixed << std::setprecision(4);
        ofs << "      \"first_half_ops_per_t\": " << s.first_half_ops_per_t << ",\n";
        ofs << "      \"second_half_ops_per_t\": " << s.second_half_ops_per_t << ",\n";
        ofs << "      \"first_half_bits_per_op\": " << s.first_half_bits_per_op << ",\n";
        ofs << "      \"second_half_bits_per_op\": " << s.second_half_bits_per_op << ",\n";
        ofs << "      \"total_bits_per_op\": " << s.total_bits_per_op << ",\n";
        ofs << "      \"elapsed_sec\": " << s.elapsed_sec << "\n";
        ofs << "    }" << (i + 1 < stats.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv;
    std::string ids_arg;
    std::string out_csv;
    std::string stats_json;
    int gpu_id = 0;
    SolverOptions opts{};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--puzzles") puzzles_csv = need("--puzzles");
        else if (a == "--ids") ids_arg = need("--ids");
        else if (a == "--gpu") gpu_id = std::stoi(need("--gpu"));
        else if (a == "--time-sec") opts.time_budget_sec = std::stod(need("--time-sec"));
        else if (a == "--seed") opts.seed = std::stoull(need("--seed"));
        else if (a == "--max-regs") opts.max_regs = std::stoi(need("--max-regs"));
        else if (a == "--max-m") opts.max_m = std::stoi(need("--max-m"));
        else if (a == "--max-restarts") opts.max_restarts = std::stoi(need("--max-restarts"));
        else if (a == "--out-csv") out_csv = need("--out-csv");
        else if (a == "--stats-json") stats_json = need("--stats-json");
        else if (a == "--quiet") opts.verbose = false;
        else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 2;
        }
    }

    if (puzzles_csv.empty() || ids_arg.empty() || out_csv.empty()) {
        std::cerr << "Usage: stamppool_gpu --puzzles <csv> --ids <id1,id2,...> --out-csv <csv> "
                  << "[--stats-json <json>] [--gpu 0] [--time-sec 120] [--max-regs 47] [--seed N]\n";
        return 2;
    }

    auto puzzles = load_puzzles_csv(puzzles_csv);
    auto ids = split_csv_ids(ids_arg);

    GpuPoolEngine gpu(gpu_id);

    std::vector<std::pair<std::string, std::vector<Instruction>>> sol_rows;
    std::vector<PuzzleSolveStats> all_stats;

    for (const auto& pid : ids) {
        auto it = puzzles.find(pid);
        if (it == puzzles.end()) {
            std::cerr << "[ERROR] Puzzle ID not found: " << pid << "\n";
            return 1;
        }
        const Puzzle& puz = it->second;
        SolveOutput so = solve_puzzle_stamppool(puz, gpu, opts);
        VerifyResult vr = verify_program(puz, so.best_program);
        if (!vr.valid) {
            std::cerr << "[FATAL] Invalid program for " << pid << ": " << vr.error << "\n";
            return 1;
        }
        std::printf(
            "[DONE GPU %d] %s: ops=%d pk=%d restarts=%d time=%.1fs\n",
            gpu_id, pid.c_str(), vr.length, vr.peak_live_regs,
            so.stats.restarts_completed, so.stats.elapsed_sec);
        std::fflush(stdout);

        sol_rows.push_back({pid, std::move(so.best_program)});
        all_stats.push_back(std::move(so.stats));

        // Checkpoint after each puzzle
        write_solutions_csv(out_csv, sol_rows);
        if (!stats_json.empty()) {
            write_stats_json(stats_json, all_stats);
        }
    }

    return 0;
}
