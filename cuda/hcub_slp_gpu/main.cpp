#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "common.hpp"
#include "gpu_hcub.cuh"
#include "hcub_solver.hpp"

using namespace hcub_slp;

namespace {

void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "Usage: %s --puzzles <puzzles.csv> --init-csv <head.csv> --ids <id1,id2,...> "
        "--gpu <0|1> --time-sec <sec> --out-csv <out.csv> [--stats-json <stats.json>] "
        "[--seed <u64>] [--beam-width <int>] [--no-reg-relief]\n", argv0);
}

void write_stats_json(const std::string& path, const std::vector<PuzzleTelemetry>& all_stats) {
    namespace fs = std::filesystem;
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write stats JSON: " + path);
    out << "{\n  \"puzzles\": [\n";
    for (size_t i = 0; i < all_stats.size(); ++i) {
        const auto& s = all_stats[i];
        out << "    {\n";
        out << "      \"id\": \"" << s.id << "\",\n";
        out << "      \"bits\": " << s.bits << ",\n";
        out << "      \"num_targets\": " << s.num_targets << ",\n";
        out << "      \"head_ops\": " << s.head_ops << ",\n";
        out << "      \"head_peak\": " << s.head_peak << ",\n";
        out << "      \"head_peak_steps\": " << s.head_peak_steps << ",\n";
        out << "      \"final_ops\": " << s.final_ops << ",\n";
        out << "      \"final_peak\": " << s.final_peak << ",\n";
        out << "      \"final_peak_steps\": " << s.final_peak_steps << ",\n";
        out << "      \"delta_ops\": " << s.delta_ops << ",\n";
        out << "      \"delta_peak\": " << s.delta_peak << ",\n";
        out << "      \"clusters_tried\": " << s.clusters_tried << ",\n";
        out << "      \"rounds_completed\": " << s.rounds_completed << ",\n";
        out << "      \"accepted_by_k\": {\"1\": " << s.accepted_by_k[1]
            << ", \"2\": " << s.accepted_by_k[2]
            << ", \"3\": " << s.accepted_by_k[3]
            << ", \"4\": " << s.accepted_by_k[4]
            << ", \"5\": " << s.accepted_by_k[5]
            << ", \"6\": " << s.accepted_by_k[6]
            << ", \"8\": " << s.accepted_by_k[8] << "},\n";
        out << "      \"tried_by_k\": {\"1\": " << s.tried_by_k[1]
            << ", \"2\": " << s.tried_by_k[2]
            << ", \"3\": " << s.tried_by_k[3]
            << ", \"4\": " << s.tried_by_k[4]
            << ", \"5\": " << s.tried_by_k[5]
            << ", \"6\": " << s.tried_by_k[6]
            << ", \"8\": " << s.tried_by_k[8] << "},\n";
        out << "      \"hcub_bridge_hits\": " << s.hcub_bridge_hits << ",\n";
        out << "      \"single_target_hits\": " << s.single_target_hits << ",\n";
        out << "      \"op_reducing_found\": " << s.op_reducing_found << ",\n";
        out << "      \"reg_sched_accepted\": " << s.reg_sched_accepted << ",\n";
        out << "      \"reg_sched_rejected\": " << s.reg_sched_rejected << ",\n";
        out << "      \"reg_relief_accepted\": " << s.reg_relief_accepted << ",\n";
        out << "      \"init_compact_peak_drop\": " << s.init_compact_peak_drop << ",\n";
        out << "      \"wall_sec\": " << s.wall_sec << "\n";
        out << "    }" << (i + 1 < all_stats.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv;
    std::string init_csv;
    std::string ids_spec;
    std::string out_csv;
    std::string stats_json;
    int gpu_id = 0;
    SolverConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--puzzles") puzzles_csv = need("--puzzles");
        else if (a == "--init-csv") init_csv = need("--init-csv");
        else if (a == "--ids") ids_spec = need("--ids");
        else if (a == "--gpu") gpu_id = std::stoi(need("--gpu"));
        else if (a == "--time-sec") cfg.time_budget_sec = std::stod(need("--time-sec"));
        else if (a == "--out-csv") out_csv = need("--out-csv");
        else if (a == "--stats-json") stats_json = need("--stats-json");
        else if (a == "--seed") cfg.seed = std::stoull(need("--seed"));
        else if (a == "--beam-width") cfg.beam_width = std::stoi(need("--beam-width"));
        else if (a == "--no-reg-relief") cfg.enable_reg_relief = false;
        else if (a == "--quiet") cfg.verbose = false;
        else {
            print_usage(argv[0]);
            return 2;
        }
    }

    if (puzzles_csv.empty() || init_csv.empty() || ids_spec.empty() || out_csv.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    try {
        auto puzzles = io::load_puzzles_csv(puzzles_csv);
        auto init_progs = io::load_programs_csv(init_csv);
        auto ordered_ids = io::split_ids(ids_spec);

        GpuHcubEngine gpu(gpu_id);
        std::unordered_map<std::string, std::vector<Instruction>> out_progs;
        std::vector<PuzzleTelemetry> all_stats;
        all_stats.reserve(ordered_ids.size());

        std::printf("[hcub_slp_gpu] GPU=%d puzzles=%zu time_sec=%.1f beam=%d\n",
                    gpu_id, ordered_ids.size(), cfg.time_budget_sec, cfg.beam_width);
        std::fflush(stdout);

        for (size_t idx = 0; idx < ordered_ids.size(); ++idx) {
            const std::string& pid = ordered_ids[idx];
            auto pit = puzzles.find(pid);
            auto iit = init_progs.find(pid);
            if (pit == puzzles.end()) throw std::runtime_error("Unknown puzzle id: " + pid);
            if (iit == init_progs.end()) throw std::runtime_error("Missing init program for: " + pid);

            SolverConfig pcfg = cfg;
            pcfg.seed = cfg.seed + static_cast<uint64_t>(idx) * 100003ULL;
            auto res = solve_puzzle_warm(pit->second, iit->second, gpu, pcfg);

            std::printf("[SUMMARY] %s: %d (pk%d) -> %d (pk%d) | dOps=%+d dPk=%+d | cl=%d | "
                        "opRed=%d acc=%d rej=%d rel=%d | bridge=%d single=%d | %.1fs\n",
                        pid.c_str(), res.stats.head_ops, res.stats.head_peak,
                        res.stats.final_ops, res.stats.final_peak,
                        res.stats.delta_ops, res.stats.delta_peak,
                        res.stats.clusters_tried,
                        res.stats.op_reducing_found, res.stats.reg_sched_accepted,
                        res.stats.reg_sched_rejected, res.stats.reg_relief_accepted,
                        res.stats.hcub_bridge_hits, res.stats.single_target_hits,
                        res.stats.wall_sec);
            std::fflush(stdout);

            out_progs[pid] = std::move(res.best_program);
            all_stats.push_back(std::move(res.stats));

            // Incremental checkpoint after each puzzle
            io::write_submission_csv(out_csv, ordered_ids, out_progs);
            if (!stats_json.empty()) write_stats_json(stats_json, all_stats);
        }

        std::printf("[hcub_slp_gpu] GPU=%d DONE (%zu puzzles).\n", gpu_id, ordered_ids.size());
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[FATAL] %s\n", ex.what());
        return 1;
    }
}
