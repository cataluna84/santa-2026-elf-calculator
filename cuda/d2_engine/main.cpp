#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "gpu_d2_oracle.cuh"
#include "io_utils.hpp"
#include "lateral_solver.hpp"
#include "verifier.hpp"

using namespace d2_engine;

namespace {

void print_usage(const char* prog) {
    std::cerr
        << "Santa 2026 Clean-Room CUDA Depth-2/Depth-3 Bloom Lateral Rebuild Engine\n"
        << "Usage: " << prog << " [options]\n"
        << "  --puzzles <csv>             Path to puzzles CSV (e.g. data/puzzles.csv)\n"
        << "  --practice-puzzles <csv>    Optional second CSV (e.g. data/practice_puzzles.csv)\n"
        << "  --init <csv|dir|json>       Optional initial seed programs (CSV, dir of <id>.json, or JSON map)\n"
        << "  --out-dir <dir>             Output directory for per-puzzle <id>.json files\n"
        << "  --out-csv <csv>             Output submission CSV (id,program)\n"
        << "  --bench-json <json>         Optional detailed benchmark summary JSON\n"
        << "  --ids <file|dev40|list>     Puzzle IDs (dev40.json, shard_spec.json, file, or comma list)\n"
        << "  --shard-spec <json>         Kaggle shard_spec.json (auto-reads puzzle_ids & puzzles_csv)\n"
        << "  --seconds-per-puzzle <f>    Time budget per puzzle in seconds (default: 5.0)\n"
        << "  --bloom-mb <int>            GPU Bloom filter VRAM in MiB per GPU (default: 2048, auto-clamped)\n"
        << "  --gpu <id>                  Single CUDA GPU device ID (default: 0)\n"
        << "  --gpus <count>              Number of GPUs to run in parallel (default: 1; use 2 on Kaggle 2x T4)\n"
        << "  --seed <int>                Random seed (default: 42)\n"
        << "  --no-d3-lite                Disable D3-lite (S1-nudged D2+-D2 and D2*S1+-D2)\n"
        << "  --no-lateral                Disable equal-cost lateral walk (strict improvements only)\n"
        << "  --no-6c                     Disable 6C shifted/exact-div D2+-D2\n"
        << "  --s1s1-window <int>         Max half-window for 6A S1*S1+-D2 (default: 64)\n"
        << "  --max-d2-pairs <u64>        Adaptive cap on |S1_d2|*|K| (default: 20000000)\n"
        << "  --no-batch-sweep            Disable Batch-4 opening sweep\n"
        << "  --no-rem-mitm               Disable Tier 7/8/9 small-remainder MITM\n"
        << "  --no-quot-split             Disable ceiling-safe Quotient-Split & Exact-Div 6A\n"
        << "  --no-d2-quot-nudge          Disable GPU D2-Quotient-Nudge (d1*d2+-r)\n"
        << "  --no-joint-hub              Disable GPU 2-target Joint Hub oracle\n"
        << "  --no-cone-destroy           Disable shared-helper & 2-target cone destroy\n"
        << "  --no-windowed-k             Disable v6 liveness-windowed K_local/K_tail rescue\n"
        << "  --no-remat-rescue           Disable v6 bounded Belady rematerialization rescue\n"
        << "  --no-shifted-factor         Disable v6 overlapped GPU shifted Pollard-Rho factor probe\n"
        << "  --verbose                   Print detailed per-puzzle progress\n";
}

const char* form_name(int f) {
    switch (f) {
        case FORM_3_D2_K:        return "3A_D2_K";
        case FORM_3_S1_S1:       return "3B_S1_S1";
        case FORM_4_D2_S1:       return "4A_D2_S1";
        case FORM_4_D2_K_K:      return "4B_D2_K_K";
        case FORM_4_S1_S1_K:     return "4C_S1_S1_K";
        case FORM_5_D2_S1_K:     return "5A_D2_S1_K";
        case FORM_5_D2_D2:       return "5B_D2_D2";
        case FORM_5_D2_D2_MUL:   return "5C_D2_MUL";
        case FORM_6_S1_S1_D2:    return "6A_S1S1_D2";
        case FORM_6_D2_K_D2:     return "6B_D2K_D2";
        case FORM_6_GOAL_D2_D2:  return "6C_GOAL_D2D2";
        case FORM_6_GOAL_D2_MUL: return "6D_GOAL_MUL";
        case FORM_D3_D2_S1_D2:   return "D3_D2S1_D2";
        case FORM_7_REM_MITM:    return "7_REM_MITM";
        case FORM_7_QUOT_SPLIT:  return "7_QUOT_SPLIT";
        case FORM_JOINT_HUB:     return "JOINT_HUB";
        case FORM_7_D2_QUOT_NUDGE: return "7_D2_QNUDGE";
        default:                 return "OTHER";
    }
}

std::string extract_json_string_field(const std::string& text, const std::string& key) {
    std::string needle = "\"" + key + "\"";
    size_t k = text.find(needle);
    if (k == std::string::npos) return "";
    size_t colon = text.find(':', k + needle.size());
    if (colon == std::string::npos) return "";
    size_t q1 = text.find('"', colon + 1);
    if (q1 == std::string::npos) return "";
    size_t q2 = text.find('"', q1 + 1);
    if (q2 == std::string::npos) return "";
    return text.substr(q1 + 1, q2 - q1 - 1);
}

void write_bench_json(
    const std::string& path,
    const GpuDeviceInfo& dev,
    const GpuOracleConfig& ocfg,
    const SolverOptions& sopts,
    const std::vector<PuzzleSolveReport>& reports,
    double wall_sec) {
    namespace fs = std::filesystem;
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write bench JSON: " + path);

    long long tot_init = 0, tot_comp = 0, tot_final = 0, tot_targets = 0;
    int tot_builds = 0, tot_queries = 0, tot_strict = 0, tot_lat = 0, tot_quench = 0;
    int tot_cone = 0, tot_joint = 0, tot_remat = 0, tot_wink = 0, tot_sfactor = 0;
    double tot_build_ms = 0.0, tot_query_ms = 0.0, tot_sched_ms = 0.0;
    double tot_q3_ms = 0.0, tot_q4_ms = 0.0, tot_q5_ms = 0.0, tot_q6a_ms = 0.0, tot_q6b_ms = 0.0, tot_q6c_ms = 0.0, tot_q6d_ms = 0.0, tot_qd3_ms = 0.0, tot_qnudge_ms = 0.0, tot_qsplit_ms = 0.0, tot_joint_ms = 0.0, tot_rem_ms = 0.0, tot_wit_ms = 0.0, tot_s1_ms = 0.0, tot_factor_ms = 0.0, tot_quench_ms = 0.0;
    uint64_t tot_d2_ins = 0, tot_raw = 0, tot_ver = 0, tot_div_probed = 0, tot_rec_fail = 0;
    int all_verified = 1;
    int hits_ops[16] = {0}, wins_ops[16] = {0};
    int hits_form[kMaxHitForms] = {0}, wins_form[kMaxHitForms] = {0};

    for (const auto& r : reports) {
        tot_init += r.init_len;
        tot_comp += r.after_compact_len;
        tot_final += r.final_len;
        tot_targets += r.n_targets;
        tot_builds += r.gpu_d2_builds;
        tot_queries += r.gpu_target_queries;
        tot_strict += r.accepted_strict_moves;
        tot_lat += r.accepted_lateral_moves;
        tot_quench += r.accepted_quench_drops;
        tot_cone += r.accepted_cone_moves;
        tot_joint += r.accepted_joint_moves;
        tot_remat += r.accepted_remat_rescues;
        tot_wink += r.accepted_windowed_k_wins;
        tot_sfactor += r.accepted_shifted_factor_wins;
        tot_build_ms += r.total_build_ms;
        tot_query_ms += r.total_query_ms;
        tot_sched_ms += r.total_sched_ms;
        tot_q3_ms += r.total_q3_ms; tot_q4_ms += r.total_q4_ms; tot_q5_ms += r.total_q5_ms;
        tot_q6a_ms += r.total_q6a_ms; tot_q6b_ms += r.total_q6b_ms; tot_q6c_ms += r.total_q6c_ms;
        tot_q6d_ms += r.total_q6d_ms;
        tot_qd3_ms += r.total_qd3_ms; tot_qnudge_ms += r.total_qnudge_ms;
        tot_qsplit_ms += r.total_quot_split_ms; tot_joint_ms += r.total_joint_ms;
        tot_rem_ms += r.total_rem_mitm_ms; tot_wit_ms += r.total_witness_ms;
        tot_s1_ms += r.total_cpu_s1_ms; tot_factor_ms += r.total_factor_ms; tot_quench_ms += r.total_quench_ms;
        tot_d2_ins += r.total_d2_inserted;
        tot_raw += r.total_raw_bloom_hits;
        tot_ver += r.total_verified_hits;
        tot_div_probed += r.total_div_pairs_probed;
        tot_rec_fail += r.reconstruct_failures;
        if (!r.verified_ok) all_verified = 0;
        for (int c = 0; c < 16; ++c) {
            hits_ops[c] += r.hits_by_ops[c];
            wins_ops[c] += r.wins_by_ops[c];
        }
        for (int f = 0; f < kMaxHitForms; ++f) {
            hits_form[f] += r.hits_by_form[f];
            wins_form[f] += r.wins_by_form[f];
        }
    }

    out << std::fixed << std::setprecision(4);
    out << "{\n";
    out << "  \"gpu\": {\n";
    out << "    \"name\": \"" << dev.name << "\",\n";
    out << "    \"sm_count\": " << dev.sm_count << ",\n";
    out << "    \"cc\": \"" << dev.cc_major << "." << dev.cc_minor << "\",\n";
    out << "    \"bloom_mb\": " << ocfg.bloom_mb << "\n";
    out << "  },\n";
    out << "  \"config\": {\n";
    out << "    \"seconds_per_puzzle\": " << sopts.seconds_per_puzzle << ",\n";
    out << "    \"max_d2_pairs\": " << ocfg.max_d2_pairs << ",\n";
    out << "    \"enable_d3_lite\": " << (ocfg.enable_d3_lite ? "true" : "false") << ",\n";
    out << "    \"enable_lateral_walk\": " << (sopts.enable_lateral_walk ? "true" : "false") << ",\n";
    out << "    \"enable_windowed_k\": " << (sopts.enable_windowed_k ? "true" : "false") << ",\n";
    out << "    \"enable_remat_rescue\": " << (sopts.enable_remat_rescue ? "true" : "false") << ",\n";
    out << "    \"enable_shifted_factor\": " << (sopts.enable_shifted_factor ? "true" : "false") << ",\n";
    out << "    \"seed\": " << sopts.seed << "\n";
    out << "  },\n";
    out << "  \"summary\": {\n";
    out << "    \"puzzles\": " << reports.size() << ",\n";
    out << "    \"all_verified\": " << (all_verified ? "true" : "false") << ",\n";
    out << "    \"total_targets\": " << tot_targets << ",\n";
    out << "    \"total_init_ops\": " << tot_init << ",\n";
    out << "    \"total_after_compact_ops\": " << tot_comp << ",\n";
    out << "    \"total_final_ops\": " << tot_final << ",\n";
    out << "    \"delta_vs_init\": " << (tot_final - tot_init) << ",\n";
    out << "    \"delta_vs_compact\": " << (tot_final - tot_comp) << ",\n";
    out << "    \"ops_per_target_init\": " << (tot_targets > 0 ? (double)tot_init / tot_targets : 0.0) << ",\n";
    out << "    \"ops_per_target_final\": " << (tot_targets > 0 ? (double)tot_final / tot_targets : 0.0) << ",\n";
    out << "    \"wall_sec\": " << wall_sec << ",\n";
    out << "    \"gpu_d2_builds\": " << tot_builds << ",\n";
    out << "    \"gpu_target_queries\": " << tot_queries << ",\n";
    out << "    \"mean_build_ms\": " << (tot_builds > 0 ? tot_build_ms / tot_builds : 0.0) << ",\n";
    out << "    \"mean_query_ms\": " << (tot_queries > 0 ? tot_query_ms / tot_queries : 0.0) << ",\n";
    out << "    \"timing_breakdown_ms\": {"
        << "\"build\":" << tot_build_ms
        << ",\"query_total\":" << tot_query_ms
        << ",\"q3\":" << tot_q3_ms
        << ",\"q4\":" << tot_q4_ms
        << ",\"q5\":" << tot_q5_ms
        << ",\"q6a\":" << tot_q6a_ms
        << ",\"q6b\":" << tot_q6b_ms
        << ",\"q6c\":" << tot_q6c_ms
        << ",\"q6d\":" << tot_q6d_ms
        << ",\"qd3\":" << tot_qd3_ms
        << ",\"qnudge\":" << tot_qnudge_ms
        << ",\"quot_split\":" << tot_qsplit_ms
        << ",\"joint\":" << tot_joint_ms
        << ",\"rem_mitm\":" << tot_rem_ms
        << ",\"witness\":" << tot_wit_ms
        << ",\"cpu_s1\":" << tot_s1_ms
        << ",\"factor_cpu\":" << tot_factor_ms
        << ",\"quench\":" << tot_quench_ms
        << ",\"sched\":" << tot_sched_ms
        << "},\n";
    out << "    \"total_d2_inserted\": " << tot_d2_ins << ",\n";
    out << "    \"total_raw_bloom_hits\": " << tot_raw << ",\n";
    out << "    \"total_verified_hits\": " << tot_ver << ",\n";
    out << "    \"total_div_pairs_probed\": " << tot_div_probed << ",\n";
    out << "    \"reconstruct_failures\": " << tot_rec_fail << ",\n";
    out << "    \"accepted_strict_moves\": " << tot_strict << ",\n";
    out << "    \"accepted_lateral_moves\": " << tot_lat << ",\n";
    out << "    \"accepted_quench_drops\": " << tot_quench << ",\n";
    out << "    \"accepted_cone_moves\": " << tot_cone << ",\n";
    out << "    \"accepted_joint_moves\": " << tot_joint << ",\n";
    out << "    \"accepted_remat_rescues\": " << tot_remat << ",\n";
    out << "    \"accepted_windowed_k_wins\": " << tot_wink << ",\n";
    out << "    \"accepted_shifted_factor_wins\": " << tot_sfactor << ",\n";
    out << "    \"hits_by_ops\": [";
    for (int c = 0; c < 16; ++c) out << (c ? "," : "") << hits_ops[c];
    out << "],\n";
    out << "    \"wins_by_ops\": [";
    for (int c = 0; c < 16; ++c) out << (c ? "," : "") << wins_ops[c];
    out << "],\n";
    out << "    \"wins_by_form\": {";
    bool first_f = true;
    for (int f = 1; f <= 17; ++f) {
        if (!first_f) out << ",";
        first_f = false;
        out << "\"" << form_name(f) << "\":" << wins_form[f];
    }
    out << "},\n";
    out << "    \"hits_by_form\": {";
    first_f = true;
    for (int f = 1; f <= 17; ++f) {
        if (!first_f) out << ",";
        first_f = false;
        out << "\"" << form_name(f) << "\":" << hits_form[f];
    }
    out << "}\n";
    out << "  },\n";
    out << "  \"puzzles\": [\n";
    for (size_t i = 0; i < reports.size(); ++i) {
        const auto& r = reports[i];
        out << "    {\"id\":\"" << r.id << "\""
            << ",\"targets\":" << r.n_targets
            << ",\"max_bits\":" << r.max_target_bits
            << ",\"ceil_ratio\":" << r.ceiling_ratio
            << ",\"init_len\":" << r.init_len
            << ",\"compact_len\":" << r.after_compact_len
            << ",\"final_len\":" << r.final_len
            << ",\"delta\":" << (r.final_len - r.init_len)
            << ",\"peak_regs\":" << r.final_peak_regs
            << ",\"verified\":" << (r.verified_ok ? "true" : "false")
            << ",\"builds\":" << r.gpu_d2_builds
            << ",\"queries\":" << r.gpu_target_queries
            << ",\"mean_build_ms\":" << (r.gpu_d2_builds > 0 ? r.total_build_ms / r.gpu_d2_builds : 0.0)
            << ",\"mean_query_ms\":" << (r.gpu_target_queries > 0 ? r.total_query_ms / r.gpu_target_queries : 0.0)
            << ",\"strict_moves\":" << r.accepted_strict_moves
            << ",\"lateral_moves\":" << r.accepted_lateral_moves
            << ",\"quench_drops\":" << r.accepted_quench_drops
            << ",\"remat_rescues\":" << r.accepted_remat_rescues
            << ",\"windowed_k_wins\":" << r.accepted_windowed_k_wins
            << ",\"shifted_factor_wins\":" << r.accepted_shifted_factor_wins
            << ",\"div_pairs_probed\":" << r.total_div_pairs_probed
            << ",\"elapsed_sec\":" << r.elapsed_sec
            << "}" << (i + 1 < reports.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv;
    std::string practice_csv;
    std::string init_path;
    std::string out_dir;
    std::string out_csv;
    std::string bench_json;
    std::string ids_arg;
    std::string shard_spec;

    GpuOracleConfig ocfg;
    SolverOptions sopts;
    int num_gpus = 1;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--puzzles") puzzles_csv = need_val(arg);
        else if (arg == "--practice-puzzles") practice_csv = need_val(arg);
        else if (arg == "--init") init_path = need_val(arg);
        else if (arg == "--out-dir") out_dir = need_val(arg);
        else if (arg == "--out-csv") out_csv = need_val(arg);
        else if (arg == "--bench-json") bench_json = need_val(arg);
        else if (arg == "--ids") ids_arg = need_val(arg);
        else if (arg == "--shard-spec") shard_spec = need_val(arg);
        else if (arg == "--seconds-per-puzzle") sopts.seconds_per_puzzle = std::stod(need_val(arg));
        else if (arg == "--bloom-mb") ocfg.bloom_mb = std::stoi(need_val(arg));
        else if (arg == "--gpu") ocfg.gpu_id = std::stoi(need_val(arg));
        else if (arg == "--gpus") num_gpus = std::max(1, std::stoi(need_val(arg)));
        else if (arg == "--seed") sopts.seed = std::stoull(need_val(arg));
        else if (arg == "--s1s1-window") ocfg.s1s1_window = std::stoi(need_val(arg));
        else if (arg == "--max-d2-pairs") ocfg.max_d2_pairs = std::stoull(need_val(arg));
        else if (arg == "--no-batch-sweep") sopts.enable_batch_sweep = false;
        else if (arg == "--no-rem-mitm") ocfg.enable_rem_mitm = false;
        else if (arg == "--no-quot-split") ocfg.enable_quot_split = false;
        else if (arg == "--no-d2-quot-nudge") ocfg.enable_d2_quot_nudge = false;
        else if (arg == "--no-joint-hub") ocfg.enable_joint_hub = false;
        else if (arg == "--no-cone-destroy") { sopts.enable_cone_destroy = false; sopts.enable_shared_helper_cone = false; }
        else if (arg == "--no-windowed-k") sopts.enable_windowed_k = false;
        else if (arg == "--no-remat-rescue") sopts.enable_remat_rescue = false;
        else if (arg == "--no-shifted-factor") sopts.enable_shifted_factor = false;
        else if (arg == "--no-d3-lite") ocfg.enable_d3_lite = false;
        else if (arg == "--no-lateral") sopts.enable_lateral_walk = false;
        else if (arg == "--no-6c") ocfg.enable_6c = false;
        else if (arg == "--verbose") sopts.verbose = true;
        else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!shard_spec.empty()) {
        std::string txt = io::read_file_all(shard_spec);
        if (puzzles_csv.empty()) puzzles_csv = extract_json_string_field(txt, "puzzles_csv");
        if (practice_csv.empty()) practice_csv = extract_json_string_field(txt, "practice_csv");
        if (ids_arg.empty()) ids_arg = shard_spec;
    }

    if (puzzles_csv.empty() && practice_csv.empty()) {
        std::cerr << "Error: --puzzles (or --shard-spec) is required.\n";
        print_usage(argv[0]);
        return 2;
    }

    std::unordered_map<std::string, santa2026::Puzzle> puzzles;
    if (!puzzles_csv.empty()) {
        auto m = io::load_puzzles_csv(puzzles_csv);
        for (auto& kv : m) puzzles[kv.first] = std::move(kv.second);
    }
    if (!practice_csv.empty()) {
        auto m = io::load_puzzles_csv(practice_csv);
        for (auto& kv : m) puzzles[kv.first] = std::move(kv.second);
    }

    std::vector<std::string> target_ids;
    if (!ids_arg.empty()) {
        auto raw_ids = io::parse_ids_spec(ids_arg);
        for (const auto& id : raw_ids) {
            if (puzzles.count(id)) target_ids.push_back(id);
        }
    } else {
        target_ids.reserve(puzzles.size());
        for (const auto& kv : puzzles) target_ids.push_back(kv.first);
        std::sort(target_ids.begin(), target_ids.end());
    }

    if (target_ids.empty()) {
        std::cerr << "No matching puzzle IDs found!\n";
        return 1;
    }

    auto init_progs = io::load_init_programs(init_path);

    auto t_wall0 = std::chrono::steady_clock::now();
    std::vector<PuzzleSolveReport> reports(target_ids.size());
    std::mutex print_mtx;
    std::atomic<size_t> next_idx{0};
    GpuDeviceInfo primary_dev{};

    auto worker_fn = [&](int worker_rank) {
        GpuOracleConfig local_cfg = ocfg;
        if (num_gpus > 1) {
            local_cfg.gpu_id = worker_rank;
        }
        GpuD2Oracle oracle(local_cfg);
        if (worker_rank == 0) {
            primary_dev = oracle.device_info();
            std::lock_guard<std::mutex> lk(print_mtx);
            std::cout << "[CUDA D2/D3] GPU " << primary_dev.device_id << ": " << primary_dev.name
                      << " (sm_" << primary_dev.cc_major << primary_dev.cc_minor
                      << ", " << primary_dev.sm_count << " SMs, "
                      << (primary_dev.free_vram_bytes >> 20) << "/" << (primary_dev.total_vram_bytes >> 20)
                      << " MiB free, bloom=" << oracle.config().bloom_mb << " MiB"
                      << ", gpus=" << num_gpus << ")\n" << std::flush;
        }

        while (true) {
            size_t idx = next_idx.fetch_add(1);
            if (idx >= target_ids.size()) break;
            const std::string& pid = target_ids[idx];
            const auto& puz = puzzles.at(pid);

            std::vector<santa2026::Instruction> seed_prog;
            auto it = init_progs.find(pid);
            if (it != init_progs.end()) seed_prog = it->second;

            SolverOptions local_opts = sopts;
            local_opts.seed = sopts.seed ^ sm64(static_cast<uint64_t>(idx + 1));

            auto rep = solve_puzzle_d2_lateral(puz, seed_prog, oracle, local_opts);

            if (!out_dir.empty() && rep.verified_ok) {
                io::write_program_json_file(out_dir, pid, rep.best_program);
            }

            {
                std::lock_guard<std::mutex> lk(print_mtx);
                std::cout << "[" << (idx + 1) << "/" << target_ids.size() << "] "
                          << std::left << std::setw(14) << pid
                          << " bits=" << std::setw(2) << rep.max_target_bits
                          << " ceil=" << std::fixed << std::setprecision(3) << rep.ceiling_ratio
                          << " len: " << rep.init_len << " -> " << rep.after_compact_len
                          << " -> " << rep.final_len
                          << " (delta=" << (rep.final_len - rep.init_len)
                          << ", " << std::setprecision(2)
                          << (double)rep.final_len / std::max(1, rep.n_targets) << " ops/T"
                          << ", peak=" << rep.final_peak_regs << ")"
                          << " builds=" << rep.gpu_d2_builds
                          << " (" << std::setprecision(1)
                          << (rep.gpu_d2_builds > 0 ? rep.total_build_ms / rep.gpu_d2_builds : 0.0)
                          << "ms b / "
                          << (rep.gpu_target_queries > 0 ? rep.total_query_ms / rep.gpu_target_queries : 0.0)
                          << "ms q)"
                          << " wins=" << rep.accepted_strict_moves
                          << " cone=" << rep.accepted_cone_moves
                          << " jnt=" << rep.accepted_joint_moves
                          << " remat=" << rep.accepted_remat_rescues
                          << " wk=" << rep.accepted_windowed_k_wins
                          << " sf=" << rep.accepted_shifted_factor_wins
                          << " lat=" << rep.accepted_lateral_moves
                          << " qdrop=" << rep.accepted_quench_drops
                          << " ok=" << (rep.verified_ok ? "YES" : "NO")
                          << "\n" << std::flush;
            }
            reports[idx] = std::move(rep);
        }
    };

    if (num_gpus == 1) {
        worker_fn(0);
    } else {
        std::vector<std::thread> threads;
        for (int g = 0; g < num_gpus; ++g) {
            threads.emplace_back(worker_fn, g);
        }
        for (auto& th : threads) th.join();
    }

    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();

    // Final independent verification + CSV export
    std::unordered_map<std::string, std::vector<santa2026::Instruction>> final_progs;
    long long tot_init = 0, tot_comp = 0, tot_final = 0, tot_targets = 0;
    int valid_cnt = 0;
    for (const auto& r : reports) {
        tot_init += r.init_len;
        tot_comp += r.after_compact_len;
        tot_final += r.final_len;
        tot_targets += r.n_targets;
        auto vr = santa2026::verify_program(puzzles.at(r.id), r.best_program, false);
        if (vr.valid && r.verified_ok) {
            ++valid_cnt;
            final_progs[r.id] = r.best_program;
        }
    }

    if (!out_csv.empty()) {
        io::write_submission_csv(out_csv, target_ids, final_progs);
    }
    if (!bench_json.empty()) {
        write_bench_json(bench_json, primary_dev, ocfg, sopts, reports, wall_sec);
    }

    std::cout << "\n=== SUMMARY (" << target_ids.size() << " puzzles, wall="
              << std::fixed << std::setprecision(2) << wall_sec << "s) ===\n"
              << "Verified: " << valid_cnt << "/" << target_ids.size() << "\n"
              << "Total ops: " << tot_init << " -> " << tot_comp << " (compact) -> " << tot_final
              << " (delta=" << (tot_final - tot_init) << ", vs compact=" << (tot_final - tot_comp) << ")\n"
              << "Ops/target: " << std::setprecision(3)
              << (tot_targets > 0 ? (double)tot_init / tot_targets : 0.0)
              << " -> " << (tot_targets > 0 ? (double)tot_final / tot_targets : 0.0) << "\n";

    return (valid_cnt == static_cast<int>(target_ids.size())) ? 0 : 1;
}
