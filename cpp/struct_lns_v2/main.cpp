// Clean-room C++20 Struct-LNS v2 CLI (OpenMP-parallel, zero external dependencies).

#include "engine.hpp"
#include "io.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static void print_usage(const char* argv0) {
    std::cerr
        << "Usage: " << argv0 << " [options]\n"
        << "Required:\n"
        << "  --puzzles <csv>               Puzzle CSV path (e.g. data/puzzles.csv)\n"
        << "  --init <csv>                  Warm initial programs CSV (id,program)\n"
        << "Optional:\n"
        << "  --hints-json <json>           Pre-extracted structural hints JSON\n"
        << "  --ids <path|list>             Filter IDs via JSON, text file, or comma list\n"
        << "  --out-csv <csv>               Output CSV (id,program)\n"
        << "  --out-stats <json>            Output per-puzzle & per-module telemetry JSON\n"
        << "  --seconds-per-puzzle <float>  Time budget per puzzle in seconds (default: 25.0)\n"
        << "  --threads <N>                 OpenMP threads (default: 1)\n"
        << "  --seed <uint64>               Base RNG seed (default: 42)\n"
        << "  --no-m1                       Disable Module 1 (Warm Hub/Monomial/Prefix Splicer)\n"
        << "  --no-m2                       Disable Module 2 (Warm-Seeded JVASC + Ratio + Core)\n"
        << "  --no-m3                       Disable Module 3 (Local Sub-DAG Window Rewriter)\n"
        << "  --quiet                       Suppress per-puzzle progress lines\n";
}

int main(int argc, char** argv) {
    std::string puzzles_path;
    std::string init_path;
    std::string hints_path;
    std::string ids_arg;
    std::string out_csv;
    std::string out_stats;
    int threads = 1;
    bool quiet = false;
    struct_lns::EngineConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const std::string& f) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << f << "\n";
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (arg == "--puzzles") puzzles_path = need(arg);
        else if (arg == "--init") init_path = need(arg);
        else if (arg == "--hints-json") hints_path = need(arg);
        else if (arg == "--ids") ids_arg = need(arg);
        else if (arg == "--out-csv") out_csv = need(arg);
        else if (arg == "--out-stats") out_stats = need(arg);
        else if (arg == "--seconds-per-puzzle") cfg.seconds_per_puzzle = std::stod(need(arg));
        else if (arg == "--threads") threads = std::max(1, std::stoi(need(arg)));
        else if (arg == "--seed") cfg.seed = std::stoull(need(arg));
        else if (arg == "--no-m1") cfg.enable_m1_hub = false;
        else if (arg == "--no-m2") cfg.enable_m2_jvasc = false;
        else if (arg == "--no-m3") cfg.enable_m3_window = false;
        else if (arg == "--quiet") quiet = true;
        else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (puzzles_path.empty() || init_path.empty()) {
        std::cerr << "Error: --puzzles and --init are required.\n";
        print_usage(argv[0]);
        return 2;
    }

    auto t_start = struct_lns::Clock::now();
    auto all_puzzles = struct_lns::load_puzzles_csv(puzzles_path);
    auto init_progs = struct_lns::load_programs_csv(init_path);
    auto hints_map = struct_lns::load_hints_json(hints_path);

    std::unordered_map<std::string, size_t> id_to_idx;
    for (size_t i = 0; i < all_puzzles.size(); ++i) id_to_idx[all_puzzles[i].id] = i;

    std::vector<struct_lns::PuzzleRecord> selected;
    if (!ids_arg.empty()) {
        auto wanted = struct_lns::load_id_filter(ids_arg);
        for (const auto& pid : wanted) {
            auto it = id_to_idx.find(pid);
            if (it != id_to_idx.end()) selected.push_back(all_puzzles[it->second]);
        }
    } else {
        selected = std::move(all_puzzles);
    }

    const size_t N = selected.size();
    std::vector<struct_lns::PuzzleRunResult> results(N);
    std::atomic<size_t> done_cnt{0};

#ifdef _OPENMP
    omp_set_num_threads(threads);
#else
    (void)threads;
#endif

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t idx = 0; idx < N; ++idx) {
        const auto& pz = selected[idx];
        auto it_init = init_progs.find(pz.id);
        if (it_init == init_progs.end()) {
            results[idx].id = pz.id;
            results[idx].error = "Missing initial program for " + pz.id;
            continue;
        }
        const struct_lns::PuzzleHints* hp = nullptr;
        auto it_h = hints_map.find(pz.id);
        if (it_h != hints_map.end()) hp = &it_h->second;

        struct_lns::EngineConfig pcfg = cfg;
        pcfg.seed = cfg.seed ^ (static_cast<struct_lns::u64>(idx + 1) * 0x9e3779b97f4a7c15ULL);
        results[idx] = struct_lns::solve_puzzle_struct_lns_v2(pz, it_init->second, hp, pcfg);

        size_t cur_done = ++done_cnt;
        if (!quiet) {
            #pragma omp critical
            {
                const auto& r = results[idx];
                std::cout << "[" << std::setw(3) << cur_done << "/" << N << "] " << r.id
                          << " init=" << r.init_ops << " -> final=" << r.final_ops
                          << " (delta=" << std::showpos << r.delta_ops << std::noshowpos
                          << ", pk=" << r.init_peak << "->" << r.final_peak
                          << ", m1=-" << (r.m1_stats.ops_saved + r.m1_stats.prefix_ops_saved)
                          << ", m2=-" << (r.m2_stats.smooth_ops_saved + r.m2_stats.ratio_ops_saved + r.m2_stats.core_ops_saved)
                          << ", m3=-" << r.m3_stats.ops_saved
                          << ", t=" << std::fixed << std::setprecision(2) << r.elapsed_sec << "s)"
                          << (r.valid ? "" : (" INVALID: " + r.error)) << "\n"
                          << std::flush;
            }
        }
    }

    int total_init = 0, total_final = 0, valid_cnt = 0, improved_cnt = 0;
    int sum_m1_hub = 0, sum_m1_mono = 0, sum_m1_pre = 0;
    int sum_m2_smooth = 0, sum_m2_ratio = 0, sum_m2_core = 0;
    int sum_m3_win = 0;

    std::vector<std::string> ordered_ids;
    std::unordered_map<std::string, std::vector<reg_sched::Instruction>> out_map;
    for (const auto& r : results) {
        ordered_ids.push_back(r.id);
        if (r.valid) {
            ++valid_cnt;
            total_init += r.init_ops;
            total_final += r.final_ops;
            if (r.final_ops < r.init_ops) ++improved_cnt;
            sum_m1_hub += (r.m1_stats.ops_saved - r.m1_stats.monomial_ops_saved);
            sum_m1_mono += r.m1_stats.monomial_ops_saved;
            sum_m1_pre += r.m1_stats.prefix_ops_saved;
            sum_m2_smooth += r.m2_stats.smooth_ops_saved;
            sum_m2_ratio += r.m2_stats.ratio_ops_saved;
            sum_m2_core += r.m2_stats.core_ops_saved;
            sum_m3_win += r.m3_stats.ops_saved;
            out_map[r.id] = r.program;
        }
    }

    if (!out_csv.empty()) {
        struct_lns::write_programs_csv(out_csv, ordered_ids, out_map);
    }

    double wall = struct_lns::elapsed_sec(t_start);
    if (!out_stats.empty()) {
        std::filesystem::path sp(out_stats);
        if (sp.has_parent_path()) std::filesystem::create_directories(sp.parent_path());
        std::ofstream ofs(out_stats);
        ofs << "{\n"
            << "  \"n_puzzles\": " << N << ",\n"
            << "  \"valid_count\": " << valid_cnt << ",\n"
            << "  \"improved_count\": " << improved_cnt << ",\n"
            << "  \"total_init_ops\": " << total_init << ",\n"
            << "  \"total_final_ops\": " << total_final << ",\n"
            << "  \"total_delta_ops\": " << (total_final - total_init) << ",\n"
            << "  \"wall_sec\": " << std::fixed << std::setprecision(2) << wall << ",\n"
            << "  \"module_attribution\": {\n"
            << "    \"m1_hub_ops_saved\": " << sum_m1_hub << ",\n"
            << "    \"m1_monomial_ops_saved\": " << sum_m1_mono << ",\n"
            << "    \"m1_prefix_ops_saved\": " << sum_m1_pre << ",\n"
            << "    \"m2_smooth_jvasc_ops_saved\": " << sum_m2_smooth << ",\n"
            << "    \"m2_ratio_ops_saved\": " << sum_m2_ratio << ",\n"
            << "    \"m2_smooth_core_ops_saved\": " << sum_m2_core << ",\n"
            << "    \"m3_window_ops_saved\": " << sum_m3_win << "\n"
            << "  },\n"
            << "  \"puzzles\": [\n";
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            ofs << "    {\"id\":\"" << r.id << "\",\"valid\":" << (r.valid ? "true" : "false")
                << ",\"init_ops\":" << r.init_ops << ",\"final_ops\":" << r.final_ops
                << ",\"delta_ops\":" << r.delta_ops
                << ",\"init_peak\":" << r.init_peak << ",\"final_peak\":" << r.final_peak
                << ",\"m1_hub_saved\":" << (r.m1_stats.ops_saved - r.m1_stats.monomial_ops_saved)
                << ",\"m1_mono_saved\":" << r.m1_stats.monomial_ops_saved
                << ",\"m1_prefix_saved\":" << r.m1_stats.prefix_ops_saved
                << ",\"m2_smooth_saved\":" << r.m2_stats.smooth_ops_saved
                << ",\"m2_ratio_saved\":" << r.m2_stats.ratio_ops_saved
                << ",\"m2_core_saved\":" << r.m2_stats.core_ops_saved
                << ",\"m3_window_saved\":" << r.m3_stats.ops_saved
                << ",\"elapsed_sec\":" << std::fixed << std::setprecision(2) << r.elapsed_sec
                << "}" << (i + 1 < results.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
    }

    std::cout << "SUMMARY: valid=" << valid_cnt << "/" << N
              << " improved=" << improved_cnt
              << " ops=" << total_init << "->" << total_final
              << " (delta=" << (total_final - total_init) << ")"
              << " [M1_hub=-" << sum_m1_hub << " M1_mono=-" << sum_m1_mono
              << " M1_pre=-" << sum_m1_pre
              << " M2_jvasc=-" << sum_m2_smooth << " M2_ratio=-" << sum_m2_ratio
              << " M2_core=-" << sum_m2_core
              << " M3_win=-" << sum_m3_win << "] wall="
              << std::fixed << std::setprecision(2) << wall << "s\n";

    return (valid_cnt == static_cast<int>(N)) ? 0 : 1;
}
