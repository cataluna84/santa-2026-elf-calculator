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
#include "rolling_engine.hpp"

namespace {

void print_usage(const char* prog) {
    std::cout
        << "Santa 2026 Clean-Room CUDA Rolling-Pool Hyper-MITM v4 (6 GiB Bloom + 7-op D3+/-D3 + 8-op D4+/-D3 + Warm-Prefix)\n"
        << "Usage: " << prog << " [options]\n"
        << "  --puzzles <csv>             Path to puzzles CSV (default: data/puzzles.csv)\n"
        << "  --practice-puzzles <csv>    Optional second CSV (e.g. data/practice_puzzles.csv)\n"
        << "  --ids <file|json|list>      Puzzle IDs (JSON, text file, or comma list)\n"
        << "  --init-csv <csv>            Optional warm-start submission CSV for warm-prefix resynthesis\n"
        << "  --warm-fraction <f>         Time fraction for warm-prefix rollouts when --init-csv given (default: 0.45)\n"
        << "  --out-dir <dir>             Output directory for per-puzzle <id>.json files\n"
        << "  --out-csv <csv>             Output submission CSV (best cold_or_warm)\n"
        << "  --out-cold-csv <csv>        Optional pure-cold submission CSV\n"
        << "  --bench-json <json>         Output detailed benchmark JSON summary\n"
        << "  --seconds-per-puzzle <f>    Time budget per puzzle in seconds (default: 60.0)\n"
        << "  --bloom-mb <int>            128-bit Blocked Bloom VRAM in MiB (default: 6144)\n"
        << "  --max-d2 <int>              Max exact D2 table entries (default: 786432)\n"
        << "  --stream-d3-cap-ms <f>      Per-step ms cap for 7-op streaming D3+/-D3 (default: 900.0)\n"
        << "  --stream-d4-cap-ms <f>      Per-step ms cap for 8-op streaming D4+/-D3 (default: 1100.0)\n"
        << "  --gpu <int>                 CUDA device id (default: 0)\n"
        << "  --seed <uint64>             Base RNG seed (default: 42)\n"
        << "  --no-d3-chain               Disable D3_chain (D2 op P), keep D3_tree only\n"
        << "  --no-p5-peel                Disable 1-step P-peel inside bilinear residue oracle\n"
        << "  --no-stream-d3              Disable 7-op streaming D3+/-D3 & D3*D3\n"
        << "  --no-stream-d4              Disable 8-op streaming D4+/-D3\n"
        << "  --no-delta                  Disable virtual closest-pool delta queries |T_u - p_near|\n"
        << "  --no-compact                Disable post-search reg_sched peak compaction\n"
        << "  --verbose                   Print per-improvement logs\n"
        << "  --help                      Show this message\n";
}

void write_bench_json(
    const std::string& path,
    const rolling_synth_v4::EngineConfig& cfg,
    const std::string& device_name,
    int bloom_mb,
    const std::vector<rolling_synth_v4::PuzzleResult>& results) {
    namespace fs = std::filesystem;
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write bench JSON: " + path);

    int total_ops = 0, total_cold_ops = 0, total_targets = 0, valid_count = 0, cold_valid_count = 0;
    int total_rollouts = 0, total_steps = 0;
    uint64_t tot_sd3_val = 0, tot_sd3_fp = 0, tot_sd4_val = 0, tot_sd4_fp = 0;
    int64_t total_bits = 0;
    double total_sec = 0.0;
    for (const auto& r : results) {
        if (r.valid) ++valid_count;
        if (r.cold_valid) { ++cold_valid_count; total_cold_ops += r.cold_length; }
        total_ops += r.length;
        total_targets += r.n_targets;
        total_bits += r.sum_target_bits;
        total_rollouts += r.rollouts_completed;
        total_steps += r.total_gpu_steps;
        tot_sd3_val += r.total_stream_d3_valid;
        tot_sd3_fp += r.total_stream_d3_fp;
        tot_sd4_val += r.total_stream_d4_valid;
        tot_sd4_fp += r.total_stream_d4_fp;
        total_sec += r.elapsed_sec;
    }

    out << "{\n";
    out << "  \"engine\": \"rolling_synth_v4\",\n";
    out << "  \"device\": \"" << device_name << "\",\n";
    out << "  \"bloom_mb\": " << bloom_mb << ",\n";
    out << "  \"seconds_per_puzzle\": " << cfg.seconds_per_puzzle << ",\n";
    out << "  \"summary\": {\n";
    out << "    \"puzzles\": " << results.size() << ",\n";
    out << "    \"valid\": " << valid_count << ",\n";
    out << "    \"cold_valid\": " << cold_valid_count << ",\n";
    out << "    \"total_ops\": " << total_ops << ",\n";
    out << "    \"total_cold_ops\": " << total_cold_ops << ",\n";
    out << "    \"total_targets\": " << total_targets << ",\n";
    out << "    \"ops_per_target\": " << (total_targets > 0 ? (static_cast<double>(total_ops) / total_targets) : 0.0) << ",\n";
    out << "    \"cold_ops_per_target\": " << (total_targets > 0 ? (static_cast<double>(total_cold_ops) / total_targets) : 0.0) << ",\n";
    out << "    \"bits_per_op\": " << (total_ops > 0 ? (static_cast<double>(total_bits) / total_ops) : 0.0) << ",\n";
    out << "    \"total_rollouts\": " << total_rollouts << ",\n";
    out << "    \"total_gpu_steps\": " << total_steps << ",\n";
    out << "    \"total_stream_d3_valid\": " << tot_sd3_val << ",\n";
    out << "    \"total_stream_d3_fp\": " << tot_sd3_fp << ",\n";
    out << "    \"total_stream_d4_valid\": " << tot_sd4_val << ",\n";
    out << "    \"total_stream_d4_fp\": " << tot_sd4_fp << ",\n";
    out << "    \"total_sec\": " << total_sec << "\n";
    out << "  },\n";
    out << "  \"puzzles\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        out << "    {"
            << "\"id\":\"" << r.id << "\","
            << "\"valid\":" << (r.valid ? "true" : "false") << ","
            << "\"length\":" << r.length << ","
            << "\"cold_valid\":" << (r.cold_valid ? "true" : "false") << ","
            << "\"cold_length\":" << r.cold_length << ","
            << "\"cold_peak_live_regs\":" << r.cold_peak_live_regs << ","
            << "\"cold_fallback_targets\":" << r.cold_fallback_targets << ","
            << "\"cold_rollouts\":" << r.cold_rollouts_completed << ","
            << "\"warm_valid\":" << (r.warm_valid ? "true" : "false") << ","
            << "\"warm_length\":" << r.warm_length << ","
            << "\"warm_peak_live_regs\":" << r.warm_peak_live_regs << ","
            << "\"warm_rollouts\":" << r.warm_rollouts_completed << ","
            << "\"warm_checkpoints_tried\":" << r.warm_checkpoints_tried << ","
            << "\"init_length\":" << r.init_length << ","
            << "\"best_from_warm\":" << (r.best_from_warm ? "true" : "false") << ","
            << "\"best_warm_prefix_len\":" << r.best_warm_prefix_len << ","
            << "\"n_targets\":" << r.n_targets << ","
            << "\"ops_per_target\":" << (r.n_targets > 0 ? (static_cast<double>(r.length) / r.n_targets) : 0.0) << ","
            << "\"target_bits\":" << r.target_bits << ","
            << "\"bits_per_op\":" << r.bits_per_op << ","
            << "\"peak_live_regs\":" << r.peak_live_regs << ","
            << "\"p_cap\":" << r.best_p_cap << ","
            << "\"profile\":" << r.best_profile << ","
            << "\"boot_style\":" << r.best_boot_style << ","
            << "\"fallback_targets\":" << r.best_fallback_targets << ","
            << "\"rollouts_completed\":" << r.rollouts_completed << ","
            << "\"rollouts_aborted\":" << r.rollouts_aborted << ","
            << "\"total_gpu_steps\":" << r.total_gpu_steps << ","
            << "\"avg_step_ms\":" << r.avg_step_ms << ","
            << "\"avg_clear_ms\":" << r.avg_clear_ms << ","
            << "\"avg_build_ms\":" << r.avg_build_ms << ","
            << "\"avg_probe_ms\":" << r.avg_probe_ms << ","
            << "\"avg_stream_d3_ms\":" << r.avg_stream_d3_ms << ","
            << "\"avg_stream_d4_ms\":" << r.avg_stream_d4_ms << ","
            << "\"avg_resolve_ms\":" << r.avg_resolve_ms << ","
            << "\"peak_n_d1\":" << r.peak_n_d1 << ","
            << "\"peak_n_d2\":" << r.peak_n_d2 << ","
            << "\"peak_n_d3_buf\":" << r.peak_n_d3_buf << ","
            << "\"fp_rejected\":" << r.total_fp_rejected << ","
            << "\"stream_d3_valid\":" << r.total_stream_d3_valid << ","
            << "\"stream_d3_fp\":" << r.total_stream_d3_fp << ","
            << "\"stream_d4_valid\":" << r.total_stream_d4_valid << ","
            << "\"stream_d4_fp\":" << r.total_stream_d4_fp << ","
            << "\"src_counts\":[";
        for (int s = 0; s < rolling_synth_v4::kNumProbeSources; ++s) {
            out << r.best_src_counts[static_cast<size_t>(s)]
                << (s + 1 < rolling_synth_v4::kNumProbeSources ? "," : "");
        }
        out << "],\"cold_src_counts\":[";
        for (int s = 0; s < rolling_synth_v4::kNumProbeSources; ++s) {
            out << r.cold_src_counts[static_cast<size_t>(s)]
                << (s + 1 < rolling_synth_v4::kNumProbeSources ? "," : "");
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
    std::string init_csv;
    std::string out_dir;
    std::string out_csv;
    std::string out_cold_csv;
    std::string bench_json;
    rolling_synth_v4::EngineConfig cfg;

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
        else if (a == "--init-csv") init_csv = need_val("--init-csv");
        else if (a == "--warm-fraction") cfg.warm_fraction = std::stod(need_val("--warm-fraction"));
        else if (a == "--out-dir") out_dir = need_val("--out-dir");
        else if (a == "--out-csv") out_csv = need_val("--out-csv");
        else if (a == "--out-cold-csv") out_cold_csv = need_val("--out-cold-csv");
        else if (a == "--bench-json") bench_json = need_val("--bench-json");
        else if (a == "--seconds-per-puzzle") cfg.seconds_per_puzzle = std::stod(need_val("--seconds-per-puzzle"));
        else if (a == "--bloom-mb") cfg.bloom_mb = std::stoi(need_val("--bloom-mb"));
        else if (a == "--max-d2") cfg.max_d2 = std::stoi(need_val("--max-d2"));
        else if (a == "--stream-d3-cap-ms") cfg.stream_d3_cap_ms = std::stod(need_val("--stream-d3-cap-ms"));
        else if (a == "--stream-d4-cap-ms") cfg.stream_d4_cap_ms = std::stod(need_val("--stream-d4-cap-ms"));
        else if (a == "--gpu") cfg.gpu_id = std::stoi(need_val("--gpu"));
        else if (a == "--seed") cfg.seed = std::stoull(need_val("--seed"));
        else if (a == "--no-d3-chain") cfg.enable_d3_chain = false;
        else if (a == "--no-p5-peel") cfg.enable_p5_peel = false;
        else if (a == "--no-stream-d3") cfg.enable_stream_d3 = false;
        else if (a == "--no-stream-d4") cfg.enable_stream_d4 = false;
        else if (a == "--no-delta") cfg.enable_delta = false;
        else if (a == "--no-compact") cfg.enable_compact = false;
        else if (a == "--verbose") cfg.verbose = true;
        else {
            std::cerr << "Unknown option: " << a << "\n";
            return 2;
        }
    }

    auto puzzles = rolling_synth_v4::io::load_puzzles_csv(puzzles_csv);
    if (!practice_csv.empty()) {
        auto p2 = rolling_synth_v4::io::load_puzzles_csv(practice_csv);
        for (auto& kv : p2) puzzles[kv.first] = std::move(kv.second);
    }

    std::unordered_map<std::string, std::vector<santa2026::Instruction>> init_progs;
    if (!init_csv.empty()) {
        init_progs = rolling_synth_v4::io::load_submission_csv(init_csv);
    }

    std::vector<std::string> ids;
    if (!ids_spec.empty()) {
        ids = rolling_synth_v4::io::parse_ids_spec(ids_spec);
    } else {
        ids.reserve(puzzles.size());
        for (const auto& kv : puzzles) ids.push_back(kv.first);
        std::sort(ids.begin(), ids.end());
    }

    rolling_synth_v4::RollingSynthEngine engine(cfg);
    std::fprintf(stderr,
                 "[rolling_synth_v4] GPU=%s bloom=%d MiB puzzles=%zu budget=%.1fs/p init_csv=%s\n",
                 engine.device_name().c_str(), engine.bloom_mb(), ids.size(), cfg.seconds_per_puzzle,
                 init_csv.empty() ? "none" : init_csv.c_str());

    std::vector<rolling_synth_v4::PuzzleResult> results;
    std::unordered_map<std::string, std::vector<santa2026::Instruction>> prog_map;
    std::unordered_map<std::string, std::vector<santa2026::Instruction>> cold_prog_map;
    std::vector<std::string> valid_ids;
    std::vector<std::string> cold_valid_ids;

    int total_ops = 0, total_cold_ops = 0, total_targets = 0;
    int64_t total_bits = 0;
    for (size_t idx = 0; idx < ids.size(); ++idx) {
        const std::string& id = ids[idx];
        auto it = puzzles.find(id);
        if (it == puzzles.end()) {
            std::fprintf(stderr, "[rolling_synth_v4] WARNING: puzzle %s not found, skipping\n", id.c_str());
            continue;
        }
        const std::vector<santa2026::Instruction>* ip = nullptr;
        auto iit = init_progs.find(id);
        if (iit != init_progs.end()) ip = &iit->second;

        auto r = engine.solve_puzzle(it->second, ip);
        const int p5_sum = r.best_src_counts[rolling_synth_v4::SRC_P5_BILIN_P] +
                           r.best_src_counts[rolling_synth_v4::SRC_P5_BILIN_D1] +
                           r.best_src_counts[rolling_synth_v4::SRC_P5_BILIN_D2];
        const int p03_sum = r.best_src_counts[rolling_synth_v4::SRC_P0] +
                            r.best_src_counts[rolling_synth_v4::SRC_P1] +
                            r.best_src_counts[rolling_synth_v4::SRC_P2] +
                            r.best_src_counts[rolling_synth_v4::SRC_P3];
        std::fprintf(stderr,
                     "[%2zu/%zu] %-12s %s len=%3d(cold=%3d warm=%3d init=%3d) %.2f/t bits=%2d pk=%2d fb=%d "
                     "roll=%2d(c=%d w=%d +%d) step=%.0fms(sd3=%.0f sd4=%.0f) "
                     "p03=%d p4=%d sd3=%d sd4=%d p5=%d del=%d %.1fs\n",
                     idx + 1, ids.size(), r.id.c_str(), r.valid ? "OK" : "FAIL",
                     r.length, r.cold_length, r.warm_length, r.init_length,
                     r.n_targets > 0 ? static_cast<double>(r.length) / r.n_targets : 0.0,
                     r.target_bits, r.peak_live_regs, r.best_fallback_targets,
                     r.rollouts_completed, r.cold_rollouts_completed, r.warm_rollouts_completed,
                     r.rollouts_aborted, r.avg_step_ms, r.avg_stream_d3_ms, r.avg_stream_d4_ms,
                     p03_sum, r.best_src_counts[rolling_synth_v4::SRC_P4_DIRECT],
                     r.best_src_counts[rolling_synth_v4::SRC_P4_STREAM_D3],
                     r.best_src_counts[rolling_synth_v4::SRC_P4_STREAM_D4],
                     p5_sum, r.best_src_counts[rolling_synth_v4::SRC_DELTA], r.elapsed_sec);

        if (r.valid) {
            total_ops += r.length;
            total_targets += r.n_targets;
            total_bits += r.sum_target_bits;
            if (!out_dir.empty()) {
                rolling_synth_v4::io::write_program_json_file(out_dir, r.id, r.program);
            }
            prog_map[r.id] = r.program;
            valid_ids.push_back(r.id);
        }
        if (r.cold_valid) {
            total_cold_ops += r.cold_length;
            cold_prog_map[r.id] = r.cold_program;
            cold_valid_ids.push_back(r.id);
        }
        results.push_back(std::move(r));
    }

    if (!out_csv.empty()) {
        rolling_synth_v4::io::write_submission_csv(out_csv, valid_ids, prog_map);
    }
    if (!out_cold_csv.empty()) {
        rolling_synth_v4::io::write_submission_csv(out_cold_csv, cold_valid_ids, cold_prog_map);
    }
    if (!bench_json.empty()) {
        write_bench_json(bench_json, cfg, engine.device_name(), engine.bloom_mb(), results);
    }

    std::fprintf(stderr,
                 "[rolling_synth_v4] DONE: valid=%zu/%zu total_ops=%d cold_ops=%d total_targets=%d (%.3f/t, %.3f b/op)\n",
                 valid_ids.size(), results.size(), total_ops, total_cold_ops, total_targets,
                 total_targets > 0 ? static_cast<double>(total_ops) / total_targets : 0.0,
                 total_ops > 0 ? static_cast<double>(total_bits) / total_ops : 0.0);
    return (valid_ids.size() == results.size()) ? 0 : 1;
}
