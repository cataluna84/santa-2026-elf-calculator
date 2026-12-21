#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "io_utils.hpp"
#include "synth_engine.hpp"

namespace {

void print_usage(const char* prog) {
    std::cout
        << "Santa 2026 Clean-Room CUDA GPU-Synth v2 (Scale-Matched Bilinear Residue Oracle + Evolutionary Bank Search)\n"
        << "Usage: " << prog << " [options]\n"
        << "  --puzzles <csv>             Path to puzzles CSV (default: data/puzzles.csv)\n"
        << "  --practice-puzzles <csv>    Optional second CSV (e.g. data/practice_puzzles.csv)\n"
        << "  --ids <file|json|list>      Puzzle IDs (JSON, text file, or comma list)\n"
        << "  --out-dir <dir>             Output directory for per-puzzle <id>.json files\n"
        << "  --out-csv <csv>             Output submission CSV (id,program)\n"
        << "  --emit-elites-dir <dir>     Optional output directory for elite_0.csv .. elite_{k-1}.csv\n"
        << "  --top-k <int>               Number of distinct compacted elites to retain (default: 1)\n"
        << "  --bench-json <json>         Output detailed benchmark JSON summary\n"
        << "  --seconds-per-puzzle <f>    Time budget per puzzle in seconds (default: 30.0)\n"
        << "  --bloom-mb <int>            128-bit Blocked Bloom VRAM in MiB (default: 2048; supports 2048/4096/6144)\n"
        << "  --max-d2 <int>              Max exact D2 table entries (default: 786432)\n"
        << "  --min-bank <int>            Override min bank size (default: auto)\n"
        << "  --max-bank <int>            Override max bank size (default: auto)\n"
        << "  --gpu <int>                 CUDA device id (default: 0)\n"
        << "  --seed <uint64>             Base RNG seed (default: 42)\n"
        << "  --no-p3a                    Disable P3a (bank-divisor shifted quotient peel)\n"
        << "  --no-p3b                    Disable P3b (exact division peel)\n"
        << "  --no-p3c                    Disable P3c (D3_sample +/- D3_Bloom)\n"
        << "  --no-bilin-peel             Disable 1-step B-peel inside bilinear residue oracle\n"
        << "  --verbose                   Print per-improvement logs\n"
        << "  --help                      Show this message\n";
}

void write_bench_json(
    const std::string& path,
    const gpu_synth_v2::SynthConfig& cfg,
    const std::string& device_name,
    int bloom_mb,
    const std::vector<gpu_synth_v2::PuzzleResult>& results) {
    namespace fs = std::filesystem;
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write bench JSON: " + path);

    int total_ops = 0, total_targets = 0, valid_count = 0, total_banks = 0, total_rollouts = 0;
    double total_sec = 0.0;
    for (const auto& r : results) {
        if (r.valid) ++valid_count;
        total_ops += r.length;
        total_targets += r.n_targets;
        total_banks += r.banks_evaluated;
        total_rollouts += r.rollouts_completed;
        total_sec += r.elapsed_sec;
    }

    out << "{\n";
    out << "  \"engine\": \"gpu_synth_v2\",\n";
    out << "  \"device\": \"" << device_name << "\",\n";
    out << "  \"bloom_mb\": " << bloom_mb << ",\n";
    out << "  \"seconds_per_puzzle\": " << cfg.seconds_per_puzzle << ",\n";
    out << "  \"top_k\": " << cfg.top_k << ",\n";
    out << "  \"summary\": {\n";
    out << "    \"puzzles\": " << results.size() << ",\n";
    out << "    \"valid\": " << valid_count << ",\n";
    out << "    \"total_ops\": " << total_ops << ",\n";
    out << "    \"total_targets\": " << total_targets << ",\n";
    out << "    \"ops_per_target\": " << (total_targets > 0 ? (static_cast<double>(total_ops) / total_targets) : 0.0) << ",\n";
    out << "    \"total_banks\": " << total_banks << ",\n";
    out << "    \"total_rollouts\": " << total_rollouts << ",\n";
    out << "    \"total_sec\": " << total_sec << ",\n";
    out << "    \"avg_banks_per_sec\": " << (total_sec > 0.0 ? (total_banks / total_sec) : 0.0) << "\n";
    out << "  },\n";
    out << "  \"puzzles\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        out << "    {"
            << "\"id\":\"" << r.id << "\","
            << "\"valid\":" << (r.valid ? "true" : "false") << ","
            << "\"length\":" << r.length << ","
            << "\"n_targets\":" << r.n_targets << ","
            << "\"ops_per_target\":" << (r.n_targets > 0 ? (static_cast<double>(r.length) / r.n_targets) : 0.0) << ","
            << "\"target_bits\":" << r.target_bits << ","
            << "\"peak_live_regs\":" << r.peak_live_regs << ","
            << "\"bank_size\":" << r.best_bank_size << ","
            << "\"used_bank_ops\":" << r.best_used_bank_ops << ","
            << "\"bank_family\":" << r.best_bank_family << ","
            << "\"sharing_saved\":" << r.best_sharing_saved << ","
            << "\"fallback_targets\":" << r.best_fallback_targets << ","
            << "\"t2t_bilin_targets\":" << r.best_t2t_bilin_targets << ","
            << "\"banks_evaluated\":" << r.banks_evaluated << ","
            << "\"rollouts\":" << r.rollouts_completed << ","
            << "\"banks_per_sec\":" << r.banks_per_sec << ","
            << "\"avg_gpu_ms\":" << r.avg_gpu_ms << ","
            << "\"avg_clear_ms\":" << r.avg_clear_ms << ","
            << "\"avg_build_ms\":" << r.avg_build_ms << ","
            << "\"avg_probe_ms\":" << r.avg_probe_ms << ","
            << "\"avg_resolve_ms\":" << r.avg_resolve_ms << ","
            << "\"last_n_d1\":" << r.last_n_d1 << ","
            << "\"last_n_d2\":" << r.last_n_d2 << ","
            << "\"last_n_div_d2\":" << r.last_n_div_d2 << ","
            << "\"fp_rejected\":" << r.total_fp_rejected << ","
            << "\"bilin_raw_hits\":" << r.total_bilin_raw_hits << ","
            << "\"src_counts\":[";
        for (int s = 0; s < gpu_synth_v2::kNumProbeSources; ++s) {
            out << r.best_src_counts[static_cast<size_t>(s)] << (s + 1 < gpu_synth_v2::kNumProbeSources ? "," : "");
        }
        out << "],\"elite_lengths\":[";
        for (size_t k = 0; k < r.elite_lengths.size(); ++k) {
            out << r.elite_lengths[k] << (k + 1 < r.elite_lengths.size() ? "," : "");
        }
        out << "],\"elite_peaks\":[";
        for (size_t k = 0; k < r.elite_peaks.size(); ++k) {
            out << r.elite_peaks[k] << (k + 1 < r.elite_peaks.size() ? "," : "");
        }
        out << "],"
            << "\"elapsed_sec\":" << r.elapsed_sec
            << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv = "data/puzzles.csv";
    std::string practice_csv;
    std::string ids_spec;
    std::string out_dir;
    std::string out_csv;
    std::string emit_elites_dir;
    std::string bench_json;
    gpu_synth_v2::SynthConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--puzzles") puzzles_csv = need_val("--puzzles");
        else if (a == "--practice-puzzles") practice_csv = need_val("--practice-puzzles");
        else if (a == "--ids") ids_spec = need_val("--ids");
        else if (a == "--out-dir") out_dir = need_val("--out-dir");
        else if (a == "--out-csv") out_csv = need_val("--out-csv");
        else if (a == "--emit-elites-dir") emit_elites_dir = need_val("--emit-elites-dir");
        else if (a == "--top-k") cfg.top_k = std::max(1, std::stoi(need_val("--top-k")));
        else if (a == "--bench-json") bench_json = need_val("--bench-json");
        else if (a == "--seconds-per-puzzle") cfg.seconds_per_puzzle = std::stod(need_val("--seconds-per-puzzle"));
        else if (a == "--bloom-mb") cfg.bloom_mb = std::stoi(need_val("--bloom-mb"));
        else if (a == "--max-d2") cfg.max_d2 = std::stoi(need_val("--max-d2"));
        else if (a == "--min-bank") cfg.min_bank = std::stoi(need_val("--min-bank"));
        else if (a == "--max-bank") cfg.max_bank = std::stoi(need_val("--max-bank"));
        else if (a == "--gpu") cfg.gpu_id = std::stoi(need_val("--gpu"));
        else if (a == "--seed") cfg.seed = std::stoull(need_val("--seed"));
        else if (a == "--no-p3a") cfg.enable_p3a = false;
        else if (a == "--no-p3b") cfg.enable_p3b = false;
        else if (a == "--no-p3c") cfg.enable_p3c = false;
        else if (a == "--no-bilin-peel") cfg.enable_bilin_peel = false;
        else if (a == "--verbose") cfg.verbose = true;
        else {
            std::cerr << "Unknown option: " << a << "\n";
            return 2;
        }
    }

    auto puzzles = gpu_synth_v2::io::load_puzzles_csv(puzzles_csv);
    if (!practice_csv.empty()) {
        auto p2 = gpu_synth_v2::io::load_puzzles_csv(practice_csv);
        for (auto& kv : p2) puzzles[kv.first] = std::move(kv.second);
    }

    std::vector<std::string> ids;
    if (!ids_spec.empty()) {
        ids = gpu_synth_v2::io::parse_ids_spec(ids_spec);
    } else {
        ids.reserve(puzzles.size());
        for (const auto& kv : puzzles) ids.push_back(kv.first);
        std::sort(ids.begin(), ids.end());
    }

    gpu_synth_v2::SynthEngine engine(cfg);
    std::fprintf(stderr,
                 "[gpu_synth_v2] GPU=%s bloom=%d MiB puzzles=%zu budget=%.1fs/p\n",
                 engine.device_name().c_str(), engine.bloom_mb(), ids.size(), cfg.seconds_per_puzzle);

    std::vector<gpu_synth_v2::PuzzleResult> results;
    std::unordered_map<std::string, std::vector<santa2026::Instruction>> prog_map;
    std::vector<std::unordered_map<std::string, std::vector<santa2026::Instruction>>> elite_prog_maps(
        static_cast<size_t>(std::max(1, cfg.top_k)));
    std::vector<std::string> valid_ids;

    int total_ops = 0, total_targets = 0;
    for (size_t idx = 0; idx < ids.size(); ++idx) {
        const std::string& id = ids[idx];
        auto it = puzzles.find(id);
        if (it == puzzles.end()) {
            std::fprintf(stderr, "[gpu_synth_v2] WARNING: puzzle %s not found, skipping\n", id.c_str());
            continue;
        }
        auto r = engine.solve_puzzle(it->second);
        std::fprintf(stderr,
                     "[%2zu/%zu] %-12s %s len=%3d (%.2f/t) bits=%2d B=%2d(f%d) pk=%2d share=%2d fb=%d evals=%3d(%.1f/s %.1fms) bilin=%2d t2t=%2d(b=%2d) p0=%d p1=%d pw=%d p3=%d %.1fs\n",
                     idx + 1, ids.size(), r.id.c_str(), r.valid ? "OK" : "FAIL",
                     r.length, r.n_targets > 0 ? static_cast<double>(r.length) / r.n_targets : 0.0,
                     r.target_bits, r.best_bank_size, r.best_bank_family, r.peak_live_regs,
                     r.best_sharing_saved, r.best_fallback_targets,
                     r.banks_evaluated, r.banks_per_sec, r.avg_gpu_ms,
                     r.best_src_counts[gpu_synth_v2::SRC_BILIN_RES],
                     r.best_src_counts[gpu_synth_v2::SRC_T2T_ANCHOR], r.best_t2t_bilin_targets,
                     r.best_src_counts[gpu_synth_v2::SRC_P0],
                     r.best_src_counts[gpu_synth_v2::SRC_P1],
                     r.best_src_counts[gpu_synth_v2::SRC_P2_WIDE],
                     r.best_src_counts[gpu_synth_v2::SRC_P3A] + r.best_src_counts[gpu_synth_v2::SRC_P3B] + r.best_src_counts[gpu_synth_v2::SRC_P3C],
                     r.elapsed_sec);

        if (r.valid) {
            total_ops += r.length;
            total_targets += r.n_targets;
            if (!out_dir.empty()) {
                gpu_synth_v2::io::write_program_json_file(out_dir, r.id, r.program);
            }
            prog_map[r.id] = r.program;
            for (size_t k = 0; k < elite_prog_maps.size(); ++k) {
                if (k < r.elite_programs.size()) {
                    elite_prog_maps[k][r.id] = r.elite_programs[k];
                } else if (!r.elite_programs.empty()) {
                    elite_prog_maps[k][r.id] = r.elite_programs[0];
                } else {
                    elite_prog_maps[k][r.id] = r.program;
                }
            }
            valid_ids.push_back(r.id);
        }
        results.push_back(std::move(r));
    }

    if (!out_csv.empty()) {
        gpu_synth_v2::io::write_submission_csv(out_csv, valid_ids, prog_map);
    }
    if (!emit_elites_dir.empty()) {
        namespace fs = std::filesystem;
        fs::create_directories(emit_elites_dir);
        for (size_t k = 0; k < elite_prog_maps.size(); ++k) {
            fs::path ep = fs::path(emit_elites_dir) / ("elite_" + std::to_string(k) + ".csv");
            gpu_synth_v2::io::write_submission_csv(ep.string(), valid_ids, elite_prog_maps[k]);
        }
    }
    if (!bench_json.empty()) {
        write_bench_json(bench_json, cfg, engine.device_name(), engine.bloom_mb(), results);
    }

    std::fprintf(stderr,
                 "[gpu_synth_v2] DONE: valid=%zu/%zu total_ops=%d total_targets=%d (%.3f/t)\n",
                 valid_ids.size(), results.size(), total_ops, total_targets,
                 total_targets > 0 ? static_cast<double>(total_ops) / total_targets : 0.0);
    return (valid_ids.size() == results.size()) ? 0 : 1;
}
