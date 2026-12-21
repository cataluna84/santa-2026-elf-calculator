#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "common.hpp"
#include "dag_solver.hpp"
#include "gpu_engine.cuh"
#include "verifier.hpp"

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') out.append("\\n");
        else if (c == '\r') out.append("\\r");
        else out.push_back(c);
    }
    return out;
}

void write_stats_json(
    const std::string& path,
    const std::vector<beam_mitm::SolveReport>& reports) {
    namespace fs = std::filesystem;
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write stats JSON: " + path);

    out << "{\n  \"puzzles\": [\n";
    for (size_t i = 0; i < reports.size(); ++i) {
        const auto& r = reports[i];
        out << "    {\n";
        out << "      \"id\": \"" << json_escape(r.puzzle_id) << "\",\n";
        out << "      \"mode\": \"" << json_escape(r.mode) << "\",\n";
        out << "      \"valid\": " << (r.valid ? "true" : "false") << ",\n";
        out << "      \"init_ops\": " << r.init_ops << ",\n";
        out << "      \"cold_raw_ops\": " << r.cold_raw_ops << ",\n";
        out << "      \"cold_raw_peak\": " << r.cold_raw_peak << ",\n";
        out << "      \"final_ops\": " << r.final_ops << ",\n";
        out << "      \"delta_ops\": " << (r.final_ops - r.init_ops) << ",\n";
        out << "      \"init_peak\": " << r.init_peak << ",\n";
        out << "      \"final_peak\": " << r.final_peak << ",\n";
        out << "      \"rounds_completed\": " << r.rounds_completed << ",\n";
        out << "      \"peak_decompress_wins\": " << r.peak_decompress_wins << ",\n";
        out << "      \"strict_cands_found\": " << r.strict_cands_found << ",\n";
        out << "      \"strict_sched_rejected\": " << r.strict_sched_rejected << ",\n";
        out << "      \"elapsed_sec\": " << std::fixed << std::setprecision(3) << r.elapsed_sec << ",\n";
        out << "      \"engine\": {\n";
        out << "        \"bloom_builds\": " << r.engine_stats.bloom_builds << ",\n";
        out << "        \"bloom_build_ms\": " << std::setprecision(2) << r.engine_stats.bloom_build_ms << ",\n";
        out << "        \"beam_calls\": " << r.engine_stats.beam_calls << ",\n";
        out << "        \"beam_ms\": " << r.engine_stats.beam_ms << ",\n";
        out << "        \"beam_raw_hits\": " << r.engine_stats.beam_raw_hits << ",\n";
        out << "        \"beam_verified_hits\": " << r.engine_stats.beam_verified_hits << ",\n";
        out << "        \"stream_calls\": " << r.engine_stats.stream_calls << ",\n";
        out << "        \"stream_ms\": " << r.engine_stats.stream_ms << ",\n";
        out << "        \"stream_raw_hits\": " << r.engine_stats.stream_raw_hits << ",\n";
        out << "        \"stream_verified_hits\": " << r.engine_stats.stream_verified_hits << "\n";
        out << "      },\n";
        out << "      \"attribution\": {";
        size_t ai = 0;
        for (const auto& kv : r.attribution) {
            if (ai++ > 0) out << ", ";
            out << "\"" << json_escape(kv.first) << "\": {\"wins\": " << kv.second.wins
                << ", \"ops_saved\": " << kv.second.ops_saved << "}";
        }
        out << "},\n";
        out << "      \"error\": \"" << json_escape(r.error) << "\"\n";
        out << "    }" << (i + 1 < reports.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
}

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0 << " [options]\n"
              << "  --puzzles <path>        Path to puzzles.csv\n"
              << "  --ids <id1,id2,...>     Comma-separated puzzle IDs\n"
              << "  --init-csv <path>       Warm-start CSV (id,program)\n"
              << "  --mode <warm|cold>      Solver mode (default: warm)\n"
              << "  --time-sec <double>     Time budget per puzzle in seconds (default: 120)\n"
              << "  --bloom-mb <int>        Blocked Bloom VRAM in MiB (default: 7680)\n"
              << "  --beam-width <int>      Beam width W (default: 65536)\n"
              << "  --expand-width <int>    Expand width W_exp (default: 32768)\n"
              << "  --range-radius <int>    Module 3 D2*K+-D2 range radius (default: 64)\n"
              << "  --gpu <int>             CUDA device index (default: 0)\n"
              << "  --seed <uint64>         RNG seed (default: 20260023)\n"
              << "  --out-csv <path>        Output submission CSV\n"
              << "  --stats-json <path>     Output per-puzzle stats JSON\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_path;
    std::string ids_spec;
    std::string init_csv;
    std::string mode = "warm";
    std::string out_csv;
    std::string stats_json;
    double time_sec = 120.0;
    int bloom_mb = 7680;
    int beam_width = 65536;
    int expand_width = 32768;
    int range_radius = 64;
    int gpu_id = 0;
    uint64_t seed = 20260023ULL;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
            return argv[++i];
        };
        if (arg == "--puzzles") puzzles_path = need_val("--puzzles");
        else if (arg == "--ids") ids_spec = need_val("--ids");
        else if (arg == "--init-csv") init_csv = need_val("--init-csv");
        else if (arg == "--mode") mode = need_val("--mode");
        else if (arg == "--time-sec") time_sec = std::stod(need_val("--time-sec"));
        else if (arg == "--bloom-mb") bloom_mb = std::stoi(need_val("--bloom-mb"));
        else if (arg == "--beam-width") beam_width = std::stoi(need_val("--beam-width"));
        else if (arg == "--expand-width") expand_width = std::stoi(need_val("--expand-width"));
        else if (arg == "--range-radius") range_radius = std::stoi(need_val("--range-radius"));
        else if (arg == "--gpu") gpu_id = std::stoi(need_val("--gpu"));
        else if (arg == "--seed") seed = std::stoull(need_val("--seed"));
        else if (arg == "--out-csv") out_csv = need_val("--out-csv");
        else if (arg == "--stats-json") stats_json = need_val("--stats-json");
        else if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (puzzles_path.empty() || ids_spec.empty() || out_csv.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    auto puzzles = beam_mitm::io::load_puzzles_csv(puzzles_path);
    auto init_progs = init_csv.empty()
                    ? std::unordered_map<std::string, std::vector<santa2026::Instruction>>{}
                    : beam_mitm::io::load_programs_csv(init_csv);
    auto ids = beam_mitm::io::split_ids(ids_spec);

    beam_mitm::GpuBeamMitmEngine engine(gpu_id, bloom_mb);
    std::cout << "[beam_mitm_gpu] GPU=" << gpu_id
              << " mode=" << mode
              << " bloom_mb=" << bloom_mb
              << " (" << engine.bloom_blocks() << " 128b blocks)"
              << " W=" << beam_width << "/" << expand_width
              << " n_puzzles=" << ids.size() << std::endl;

    std::unordered_map<std::string, std::vector<santa2026::Instruction>> out_progs;
    std::vector<beam_mitm::SolveReport> reports;
    reports.reserve(ids.size());

    int total_init = 0;
    int total_final = 0;

    for (size_t idx = 0; idx < ids.size(); ++idx) {
        const std::string& pid = ids[idx];
        auto pit = puzzles.find(pid);
        if (pit == puzzles.end()) {
            std::cerr << "[ERROR] Unknown puzzle id: " << pid << std::endl;
            return 3;
        }
        const santa2026::Puzzle& p = pit->second;

        beam_mitm::SolverConfig cfg;
        cfg.time_budget_sec = time_sec;
        cfg.beam_width = beam_width;
        cfg.expand_width = expand_width;
        cfg.stream_range_radius = range_radius;
        cfg.seed = seed + idx * 1009ULL;

        beam_mitm::SolveReport rep;
        if (mode == "warm") {
            auto iit = init_progs.find(pid);
            if (iit == init_progs.end()) {
                std::cerr << "[ERROR] Missing init program for warm puzzle: " << pid << std::endl;
                return 4;
            }
            rep = beam_mitm::solve_warm(p, iit->second, engine, cfg);
        } else if (mode == "cold") {
            rep = beam_mitm::solve_cold(p, engine, cfg);
        } else {
            std::cerr << "[ERROR] Unsupported mode: " << mode << std::endl;
            return 5;
        }

        if (!rep.valid) {
            std::cerr << "[ERROR] Puzzle " << pid << " failed: " << rep.error << std::endl;
            return 6;
        }

        // Final hard verification gate before writing
        auto vr = santa2026::verify_program(p, rep.best_program, true);
        if (!vr.valid) {
            std::cerr << "[ERROR] Final verify failed for " << pid << ": " << vr.error << std::endl;
            return 7;
        }

        out_progs[pid] = rep.best_program;
        total_init += rep.init_ops;
        total_final += rep.final_ops;

        std::cout << "[GPU " << gpu_id << "][" << (idx + 1) << "/" << ids.size() << "] "
                  << pid << " (" << mode << "): "
                  << rep.init_ops << " -> " << rep.final_ops
                  << " (delta=" << (rep.final_ops - rep.init_ops) << ")"
                  << " pk=" << rep.init_peak << "->" << rep.final_peak
                  << " t=" << std::fixed << std::setprecision(1) << rep.elapsed_sec << "s"
                  << " rounds=" << rep.rounds_completed
                  << " hits(b=" << rep.engine_stats.beam_verified_hits
                  << ",s=" << rep.engine_stats.stream_verified_hits << ")"
                  << " strict(f=" << rep.strict_cands_found
                  << ",rej=" << rep.strict_sched_rejected << ")";
        if (mode == "cold") {
            std::cout << " cold_raw=" << rep.cold_raw_ops << "(pk=" << rep.cold_raw_peak << ")";
        }
        if (!rep.attribution.empty()) {
            std::cout << " attr={";
            bool first = true;
            for (const auto& kv : rep.attribution) {
                if (!first) std::cout << ",";
                first = false;
                std::cout << kv.first << ":" << kv.second.wins << "(-" << kv.second.ops_saved << ")";
            }
            std::cout << "}";
        }
        std::cout << std::endl;

        reports.push_back(std::move(rep));
        // Checkpoint outputs after every puzzle
        beam_mitm::io::write_submission_csv(out_csv, ids, out_progs);
        if (!stats_json.empty()) write_stats_json(stats_json, reports);
    }

    std::cout << "[DONE GPU " << gpu_id << "] total " << total_init << " -> " << total_final
              << " (delta=" << (total_final - total_init) << ")" << std::endl;
    return 0;
}
