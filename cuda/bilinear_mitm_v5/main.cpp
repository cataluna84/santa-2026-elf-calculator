#include <algorithm>
#include <atomic>
#include <chrono>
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

#include "bilinear_oracle.cuh"
#include "bilinear_solver.hpp"
#include "io_csv.hpp"
#include "verifier.hpp"

using namespace bilinear_mitm;

namespace {

void print_usage(const char* prog) {
    std::cerr
        << "Santa 2026 Clean-Room GPU Bilinear-MITM Engine v5 (Dense-K5 + Exact-Div K5 Dual + Full-DAG GPU Pass C3 + Soft-Reg-Cap)\n"
        << "Usage: " << prog << " [options]\n"
        << "  --puzzles <csv>             Path to puzzles CSV (default: data/puzzles.csv)\n"
        << "  --practice-puzzles <csv>    Optional second CSV (e.g. data/practice_puzzles.csv)\n"
        << "  --warm-start <csv|dir>      Warm-start programs CSV or dir of <id>.json (alias: --init)\n"
        << "  --out-dir <dir>             Output directory for per-puzzle <id>.json files\n"
        << "  --out-csv <csv>             Output submission CSV (id,program)\n"
        << "  --bench-json <json>         Output detailed benchmark summary JSON\n"
        << "  --ids <file|json|list>      Puzzle IDs (dev40.json, shard_spec.json, file, or comma list)\n"
        << "  --shard-spec <json>         Kaggle shard_spec.json\n"
        << "  --seconds-per-puzzle <f>    Time budget per puzzle in seconds (default: 35.0)\n"
        << "  --cold-restarts <int>       Cold-Start scale-engineered bank restarts (default: 3)\n"
        << "  --warm-only                 Disable Cold-Start restarts (Mode 1 only)\n"
        << "  --cold-only                 Disable Warm-Start lateral (Mode 2 only)\n"
        << "  --bloom-mb <int>            128-bit Blocked Bloom VRAM in MiB per GPU (default: 9216)\n"
        << "  --max-le2 <int>             Max sorted_le2 entries (default: 1048576)\n"
        << "  --knn <int>                 Nearest B neighbors per A in D2 (default: 16)\n"
        << "  --pollard-ms <f>            Sync Pollard-Rho time cap in ms per target (default: 6.0)\n"
        << "  --no-d3-bloom               Disable D3/D2 Bloom filter (le2 only)\n"
        << "  --no-d3-chain               Disable D3_chain (D2 op K), keep D3_tree (D1 op D1) only\n"
        << "  --no-k5                     Disable Kernel 5 (Scale-matched D2-multiplier probing)\n"
        << "  --k5-samples <int>          Dense-K5 core streamed D2 probes (default: 12582912)\n"
        << "  --k5-wing-samples <int>     Dense-K5 wing streamed D2 probes (default: 2097152)\n"
        << "  --no-dense-k5               Revert K5 samples to v4 defaults (524288 core + 262144 wing)\n"
        << "  --enable-ediv-k5            Enable Upgrade 2: Exact-Div K5 Dual T' = T * k (default: ON)\n"
        << "  --no-ediv-k5                Disable Upgrade 2: Exact-Div K5 Dual\n"
        << "  --ediv-k5-k <int>           Max backbone multipliers k in Exact-Div K5 Dual (default: 8)\n"
        << "  --ediv-k5-samples <int>     Streamed D2 probes per k in Exact-Div K5 Dual (default: 1048576)\n"
        << "  --enable-pass-c3            Enable Upgrade 3: Full-DAG GPU Pass C3 (default: ON)\n"
        << "  --no-pass-c3                Disable Upgrade 3: Full-DAG GPU Pass C3\n"
        << "  --c3-samples <int>          Streamed D2 probes per target in GPU Pass C3 (default: 1572864)\n"
        << "  --c3-max-targets <int>      Max targets in GPU Pass C3 (default: 24)\n"
        << "  --no-k6                     Disable Kernel 6 (Shifted Pollard-Rho divisor pairs)\n"
        << "  --k7-mode <off|fast|full>   Kernel 7 mode (default: fast = small-K<=64 only, off on |K|>64)\n"
        << "  --no-k7                     Alias for --k7-mode off\n"
        << "  --no-k8                     Disable Kernel 8 ((D3 * D2) +- D1)\n"
        << "  --no-k9                     Disable Kernel 9 ((D2 +- D2) * D1 +- D1)\n"
        << "  --no-k10                    Disable Kernel 10 (Exact-Div Target Scaling T' = T * b)\n"
        << "  --no-windowed-d3            Disable Upgrade 1 multi-window <=60 D3 sweeps\n"
        << "  --lean                      BM v4-Lean preset (--no-windowed-d3 --no-k8 --no-k9 --no-k10; Soft-Reg-Cap ON)\n"
        << "  --d3-window-cap <int>       Compact D3 window cap in [40..64] (default: 56)\n"
        << "  --no-soft-reg-cap           Disable Upgrade 4 Soft-Reg-Cap (<=54) re-scheduler\n"
        << "  --soft-reg-cap <int>        Soft register cap for candidate DAG re-scheduling (default: 54)\n"
        << "  --soft-beam-width <int>     Beam width for topological min-live re-scheduler (default: 12)\n"
        << "  --no-async-pollard          Disable 1-thread overlapped CPU Pollard-Rho during build_bank\n"
        << "  --no-backbone-pass          Disable Pass E1/E2 (Internal shared-backbone GPU re-synthesis)\n"
        << "  --no-joint                  Disable Pass C1 (Fanout-2..4 shared-cluster re-synthesis)\n"
        << "  --no-c2                     Disable Pass C2 (Disjoint-pair/triple shared-hub discovery)\n"
        << "  --no-peak-decomp            Disable Peak-48 decompression lateral tie-breaking\n"
        << "  --no-lateral                Disable equal-cost lateral walk\n"
        << "  --no-remat                  Disable Belady rematerialization rescue\n"
        << "  --gpu <id>                  Single CUDA GPU device ID (default: 0)\n"
        << "  --gpus <count>              Number of GPUs in parallel (default: 1; use 2 on Kaggle 2x T4)\n"
        << "  --seed <int>                Random seed (default: 42)\n"
        << "  --verbose                   Print detailed per-puzzle progress\n";
}

const char* kernel_name(int k) {
    switch (k) {
        case KERN_DIRECT:          return "K0_Direct_Add";
        case KERN_BILINEAR:        return "K1_Bilinear_AB_C";
        case KERN_SCALED_SHIFTED:  return "K2_Scaled_Shifted";
        case KERN_CONJUGATE_U:     return "K3_Conjugate_U";
        case KERN_EXACT_DIV:       return "K4_ExactDiv_QC_D";
        case KERN_D2_MULT:         return "K5_D2_Mult";
        case KERN_POLLARD_RHO:     return "K6_Pollard_Rho";
        case KERN_D2_ADD_D2:       return "K7_D2_Add_D2";
        case KERN_D3_D2_D1:        return "K8_D3_D2_D1";
        case KERN_D2_ADD_D2_D1:    return "K9_D2AddD2_D1";
        case KERN_EXACT_DIV_SCALE: return "K10_ExactDiv_Tb";
        default:                   return "OTHER";
    }
}

const char* window_kind_name(int w) {
    switch (w) {
        case WIN_FULL: return "W_full";
        case WIN_CORE: return "W_core";
        case WIN_LIVE: return "W_live";
        case WIN_BAND: return "W_band";
        case WIN_TAIL: return "W_tail";
        case WIN_E1E2: return "W_e1e2";
        default:       return "W_other";
    }
}

std::string extract_json_string(const std::string& text, const std::string& key) {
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
    const OracleConfig& ocfg,
    const SolverOptions& sopts,
    int num_gpus,
    const std::vector<PuzzleReport>& reports,
    double wall_sec) {
    namespace fs = std::filesystem;
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write bench JSON: " + path);

    long long tot_init = 0, tot_final = 0, tot_targets = 0;
    int tot_builds = 0, tot_d3_builds = 0, tot_d2_builds = 0, tot_queries = 0;
    int tot_warm_strict = 0, tot_warm_lat = 0, tot_warm_joint = 0, tot_pass_c2 = 0;
    int tot_e1_wins = 0, tot_e1_d3_wins = 0, tot_e2_wins = 0, tot_e2_d3_wins = 0;
    int tot_e1_queries = 0, tot_e2_queries = 0;
    int tot_peak_decomps = 0, tot_remat = 0;
    int tot_cold_runs = 0, tot_cold_rem = 0, tot_cold_horner = 0, tot_shared_d1 = 0;
    int wins_mode_warm = 0, wins_mode_cold = 0, wins_mode_init = 0;
    int pk48_init = 0, pk48_final = 0;
    double tot_build_ms = 0.0, tot_query_ms = 0.0;
    double tot_k0 = 0.0, tot_k1 = 0.0, tot_k2 = 0.0, tot_k3 = 0.0, tot_k4 = 0.0;
    double tot_k5 = 0.0, tot_ediv_k5_ms = 0.0, tot_k6 = 0.0, tot_k7 = 0.0;
    double tot_k8 = 0.0, tot_k9 = 0.0, tot_k10 = 0.0, tot_c3_ms = 0.0, tot_cpu_ver = 0.0;
    uint64_t tot_d3_cands = 0, tot_d3_fp = 0, tot_ver_hits = 0;
    uint64_t tot_pollard_factors = 0, tot_pollard_pairs = 0;
    uint64_t tot_k9_peels = 0, tot_k10_goals = 0;
    uint64_t tot_k5_stream_hits = 0, tot_ediv_k5_goals = 0, tot_ediv_k5_hits = 0;
    int tot_k5_stream_wins = 0, tot_k5_stream_ops = 0;
    int tot_ediv_k5_wins = 0, tot_ediv_k5_ops = 0;
    int tot_c3_runs = 0, tot_c3_att = 0, tot_c3_wins = 0, tot_c3_ops = 0;
    uint64_t tot_c3_tuples = 0, tot_c3_hubs_2t = 0, tot_c3_hubs_3t = 0;
    int wins_k[kNumKernels] = {0}, ops_k[kNumKernels] = {0}, hits_k[kNumKernels] = {0};
    int wins_rsrc[kNumReportedRsrc] = {0}, wins_ops[16] = {0};
    int tot_win_d3_builds = 0, tot_win_d3_wins = 0, tot_win_d3_ops = 0;
    int wins_by_win[kNumWindowKinds] = {0};
    int tot_d3_bloom_wins = 0, tot_d3_bloom_ops = 0;
    int tot_ediv_wins = 0, tot_ediv_ops = 0;
    int tot_soft_att = 0, tot_soft_wins = 0, tot_soft_ops = 0;
    int tot_soft_topo = 0, tot_soft_remat = 0, tot_soft_regsched = 0, tot_soft_decomps = 0;
    bool all_ok = true;

    for (const auto& r : reports) {
        tot_init += r.init_len;
        tot_final += r.final_len;
        tot_targets += r.n_targets;
        tot_builds += r.gpu_bank_builds;
        tot_d3_builds += r.d3_bank_builds;
        tot_d2_builds += r.d2_bank_builds;
        tot_queries += r.gpu_target_queries;
        tot_build_ms += r.total_build_ms;
        tot_query_ms += r.total_query_ms;
        tot_k0 += r.total_k0_ms;
        tot_k1 += r.total_k1_ms;
        tot_k2 += r.total_k2_ms;
        tot_k3 += r.total_k3_ms;
        tot_k4 += r.total_k4_ms;
        tot_k5 += r.total_k5_ms;
        tot_ediv_k5_ms += r.total_ediv_k5_ms;
        tot_k6 += r.total_k6_ms;
        tot_k7 += r.total_k7_ms;
        tot_k8 += r.total_k8_ms;
        tot_k9 += r.total_k9_ms;
        tot_k10 += r.total_k10_ms;
        tot_c3_ms += r.total_c3_ms;
        tot_cpu_ver += r.total_cpu_verify_ms;
        tot_k5_stream_hits += r.k5_stream_hits;
        tot_k5_stream_wins += r.k5_stream_wins;
        tot_k5_stream_ops += r.k5_stream_ops_saved;
        tot_ediv_k5_goals += r.ediv_k5_goals;
        tot_ediv_k5_hits += r.ediv_k5_hits;
        tot_ediv_k5_wins += r.ediv_k5_wins;
        tot_ediv_k5_ops += r.ediv_k5_ops_saved;
        tot_c3_runs += r.c3_runs;
        tot_c3_tuples += r.c3_tuples_collected;
        tot_c3_hubs_2t += r.c3_collided_hubs_2t;
        tot_c3_hubs_3t += r.c3_collided_hubs_3t;
        tot_c3_att += r.c3_splices_attempted;
        tot_c3_wins += r.c3_wins;
        tot_c3_ops += r.c3_ops_saved;
        tot_d3_cands += r.total_d3_bloom_cands;
        tot_d3_fp += r.total_d3_false_pos;
        tot_ver_hits += r.total_verified_hits;
        tot_pollard_factors += r.total_pollard_factors;
        tot_pollard_pairs += r.total_pollard_pairs;
        tot_k9_peels += r.total_k9_peels_found;
        tot_k10_goals += r.total_k10_div_goals;
        tot_warm_strict += r.warm_strict_wins;
        tot_warm_lat += r.warm_lateral_moves;
        tot_warm_joint += r.warm_joint_wins;
        tot_pass_c2 += r.warm_pass_c2_wins;
        tot_e1_wins += r.warm_e1_wins;
        tot_e1_d3_wins += r.warm_e1_d3_wins;
        tot_e2_wins += r.warm_e2_wins;
        tot_e2_d3_wins += r.warm_e2_d3_wins;
        tot_e1_queries += r.warm_e1_queries;
        tot_e2_queries += r.warm_e2_queries;
        tot_peak_decomps += r.warm_peak_decomps;
        tot_remat += r.warm_remat_rescues;
        tot_cold_runs += r.cold_restarts_run;
        tot_cold_rem += r.cold_targets_via_rem_mitm;
        tot_cold_horner += r.cold_targets_via_horner;
        tot_shared_d1 += r.shared_d1_wins;
        tot_win_d3_builds += r.windowed_d3_builds;
        tot_win_d3_wins += r.windowed_d3_wins;
        tot_win_d3_ops += r.windowed_d3_ops_saved;
        for (int w = 0; w < kNumWindowKinds; ++w) wins_by_win[w] += r.windowed_d3_wins_by_kind[w];
        tot_d3_bloom_wins += r.d3_bloom_wins;
        tot_d3_bloom_ops += r.d3_bloom_ops_saved;
        tot_ediv_wins += r.exact_div_scale_wins;
        tot_ediv_ops += r.exact_div_scale_ops_saved;
        tot_soft_att += r.soft_reg_cap_attempts;
        tot_soft_wins += r.soft_reg_cap_wins;
        tot_soft_ops += r.soft_reg_cap_ops_saved;
        tot_soft_topo += r.soft_reg_cap_topo_wins;
        tot_soft_remat += r.soft_reg_cap_remat_wins;
        tot_soft_regsched += r.soft_reg_cap_regsched_wins;
        tot_soft_decomps += r.soft_reg_cap_decomps;
        if (r.init_peak_regs >= 48) ++pk48_init;
        if (r.final_peak_regs >= 48) ++pk48_final;
        if (r.winning_mode == "warm") ++wins_mode_warm;
        else if (r.winning_mode == "cold" || r.winning_mode == "cold+warm") ++wins_mode_cold;
        else ++wins_mode_init;
        if (!r.verified_ok) all_ok = false;
        for (int k = 0; k < kNumKernels; ++k) {
            wins_k[k] += r.wins_by_kernel[k];
            ops_k[k] += r.ops_saved_by_kernel[k];
            hits_k[k] += r.hits_by_kernel[k];
        }
        for (int s = 0; s < kNumReportedRsrc; ++s) wins_rsrc[s] += r.wins_by_rsrc[s];
        for (int c = 0; c < 16; ++c) wins_ops[c] += r.wins_by_ops[c];
    }

    out << std::fixed << std::setprecision(4);
    out << "{\n";
    out << "  \"gpu\": {\n";
    out << "    \"name\": \"" << dev.name << "\",\n";
    out << "    \"sm_count\": " << dev.sm_count << ",\n";
    out << "    \"cc\": \"" << dev.cc_major << "." << dev.cc_minor << "\",\n";
    out << "    \"total_vram_mb\": " << dev.total_vram_mb << ",\n";
    out << "    \"alloc_bloom_mb\": " << dev.alloc_bloom_mb << ",\n";
    out << "    \"bloom_blocks\": " << dev.bloom_blocks << ",\n";
    out << "    \"bloom_bytes\": " << dev.bloom_bytes << ",\n";
    out << "    \"gpus_used\": " << num_gpus << "\n";
    out << "  },\n";
    out << "  \"config\": {\n";
    out << "    \"seconds_per_puzzle\": " << sopts.seconds_per_puzzle << ",\n";
    out << "    \"cold_restarts\": " << sopts.cold_restarts << ",\n";
    out << "    \"enable_warm_start\": " << (sopts.enable_warm_start ? "true" : "false") << ",\n";
    out << "    \"enable_cold_start\": " << (sopts.enable_cold_start ? "true" : "false") << ",\n";
    const char* k7m_str = (!ocfg.enable_kernel7 || ocfg.k7_mode == K7_OFF) ? "off"
                        : ((ocfg.k7_mode == K7_FAST) ? "fast" : "full");
    out << "    \"enable_backbone_pass\": " << (sopts.enable_backbone_pass ? "true" : "false") << ",\n";
    out << "    \"enable_pass_c2\": " << (sopts.enable_pass_c2 ? "true" : "false") << ",\n";
    out << "    \"enable_peak_decomp\": " << (sopts.enable_peak_decomp ? "true" : "false") << ",\n";
    out << "    \"max_le2\": " << ocfg.max_le2 << ",\n";
    out << "    \"knn_d2\": " << ocfg.knn_d2 << ",\n";
    out << "    \"enable_d3_bloom\": " << (ocfg.enable_d3_bloom ? "true" : "false") << ",\n";
    out << "    \"enable_d3_chain\": " << (ocfg.enable_d3_chain ? "true" : "false") << ",\n";
    out << "    \"enable_k5\": " << (ocfg.enable_kernel5 ? "true" : "false") << ",\n";
    out << "    \"k5_d2_samples\": " << ocfg.k5_d2_samples << ",\n";
    out << "    \"k5_wing_samples\": " << ocfg.k5_wing_samples << ",\n";
    out << "    \"enable_ediv_k5\": " << (ocfg.enable_ediv_k5 ? "true" : "false") << ",\n";
    out << "    \"ediv_k5_k\": " << ocfg.ediv_k5_k << ",\n";
    out << "    \"ediv_k5_samples\": " << ocfg.ediv_k5_samples << ",\n";
    out << "    \"enable_pass_c3\": " << (sopts.enable_pass_c3 ? "true" : "false") << ",\n";
    out << "    \"c3_max_targets\": " << sopts.c3_max_targets << ",\n";
    out << "    \"c3_samples_per_target\": " << sopts.c3_samples_per_target << ",\n";
    out << "    \"enable_k5_peels\": " << (ocfg.enable_k5_peels ? "true" : "false") << ",\n";
    out << "    \"enable_k6\": " << (ocfg.enable_kernel6 ? "true" : "false") << ",\n";
    out << "    \"enable_k7\": " << (ocfg.enable_kernel7 ? "true" : "false") << ",\n";
    out << "    \"k7_mode\": \"" << k7m_str << "\",\n";
    out << "    \"enable_k8\": " << (ocfg.enable_kernel8 ? "true" : "false") << ",\n";
    out << "    \"enable_k9\": " << (ocfg.enable_kernel9 ? "true" : "false") << ",\n";
    out << "    \"enable_k10\": " << (ocfg.enable_kernel10 ? "true" : "false") << ",\n";
    out << "    \"enable_windowed_d3\": " << (sopts.enable_windowed_d3 ? "true" : "false") << ",\n";
    bool is_lean = (!sopts.enable_windowed_d3 && !ocfg.enable_kernel8 && !ocfg.enable_kernel9 && !ocfg.enable_kernel10);
    out << "    \"lean_mode\": " << (is_lean ? "true" : "false") << ",\n";
    out << "    \"d3_window_cap\": " << sopts.d3_window_cap << ",\n";
    out << "    \"enable_soft_reg_cap\": " << (sopts.enable_soft_reg_cap ? "true" : "false") << ",\n";
    out << "    \"soft_reg_cap\": " << sopts.soft_reg_cap << ",\n";
    out << "    \"soft_beam_width\": " << sopts.soft_beam_width << ",\n";
    out << "    \"seed\": " << sopts.seed << "\n";
    out << "  },\n";
    out << "  \"summary\": {\n";
    out << "    \"puzzles\": " << reports.size() << ",\n";
    out << "    \"all_verified\": " << (all_ok ? "true" : "false") << ",\n";
    out << "    \"total_targets\": " << tot_targets << ",\n";
    out << "    \"total_init_ops\": " << tot_init << ",\n";
    out << "    \"total_final_ops\": " << tot_final << ",\n";
    out << "    \"delta_vs_init\": " << (tot_final - tot_init) << ",\n";
    out << "    \"pk48_init\": " << pk48_init << ",\n";
    out << "    \"pk48_final\": " << pk48_final << ",\n";
    out << "    \"ops_per_target_init\": " << (tot_targets > 0 ? static_cast<double>(tot_init) / tot_targets : 0.0) << ",\n";
    out << "    \"ops_per_target_final\": " << (tot_targets > 0 ? static_cast<double>(tot_final) / tot_targets : 0.0) << ",\n";
    out << "    \"wall_sec\": " << wall_sec << ",\n";
    out << "    \"gpu_bank_builds\": " << tot_builds << ",\n";
    out << "    \"d3_bank_builds\": " << tot_d3_builds << ",\n";
    out << "    \"d2_bank_builds\": " << tot_d2_builds << ",\n";
    out << "    \"gpu_target_queries\": " << tot_queries << ",\n";
    out << "    \"mean_build_ms\": " << (tot_builds > 0 ? tot_build_ms / tot_builds : 0.0) << ",\n";
    out << "    \"mean_query_ms\": " << (tot_queries > 0 ? tot_query_ms / tot_queries : 0.0) << ",\n";
    out << "    \"timing_ms\": {\"build\":" << tot_build_ms
        << ",\"query\":" << tot_query_ms
        << ",\"k0\":" << tot_k0
        << ",\"k1\":" << tot_k1
        << ",\"k2\":" << tot_k2
        << ",\"k3\":" << tot_k3
        << ",\"k4\":" << tot_k4
        << ",\"k5\":" << tot_k5
        << ",\"ediv_k5\":" << tot_ediv_k5_ms
        << ",\"k6\":" << tot_k6
        << ",\"k7\":" << tot_k7
        << ",\"k8\":" << tot_k8
        << ",\"k9\":" << tot_k9
        << ",\"k10\":" << tot_k10
        << ",\"c3\":" << tot_c3_ms
        << ",\"cpu_verify\":" << tot_cpu_ver << "},\n";
    out << "    \"d3_bloom_candidates\": " << tot_d3_cands << ",\n";
    out << "    \"d3_false_positives\": " << tot_d3_fp << ",\n";
    out << "    \"verified_hits\": " << tot_ver_hits << ",\n";
    out << "    \"pollard_factors\": " << tot_pollard_factors << ",\n";
    out << "    \"pollard_pairs\": " << tot_pollard_pairs << ",\n";
    out << "    \"k9_peels_found\": " << tot_k9_peels << ",\n";
    out << "    \"k10_div_goals\": " << tot_k10_goals << ",\n";
    out << "    \"warm_strict_wins\": " << tot_warm_strict << ",\n";
    out << "    \"warm_lateral_moves\": " << tot_warm_lat << ",\n";
    out << "    \"warm_joint_wins\": " << tot_warm_joint << ",\n";
    out << "    \"warm_pass_c2_wins\": " << tot_pass_c2 << ",\n";
    out << "    \"e1_wins\": " << tot_e1_wins << ",\n";
    out << "    \"e1_d3_wins\": " << tot_e1_d3_wins << ",\n";
    out << "    \"e2_wins\": " << tot_e2_wins << ",\n";
    out << "    \"e2_d3_wins\": " << tot_e2_d3_wins << ",\n";
    out << "    \"e1_queries\": " << tot_e1_queries << ",\n";
    out << "    \"e2_queries\": " << tot_e2_queries << ",\n";
    out << "    \"c2_wins\": " << tot_pass_c2 << ",\n";
    out << "    \"k5_wins\": " << wins_k[KERN_D2_MULT] << ",\n";
    out << "    \"k6_wins\": " << wins_k[KERN_POLLARD_RHO] << ",\n";
    out << "    \"k7_wins\": " << wins_k[KERN_D2_ADD_D2] << ",\n";
    out << "    \"k8_wins\": " << wins_k[KERN_D3_D2_D1] << ",\n";
    out << "    \"k9_wins\": " << wins_k[KERN_D2_ADD_D2_D1] << ",\n";
    out << "    \"k10_wins\": " << wins_k[KERN_EXACT_DIV_SCALE] << ",\n";
    out << "    \"v4_attribution\": {\n";
    out << "      \"windowed_d3_builds\": " << tot_win_d3_builds << ",\n";
    out << "      \"windowed_d3_wins\": " << tot_win_d3_wins << ",\n";
    out << "      \"windowed_d3_ops_saved\": " << tot_win_d3_ops << ",\n";
    out << "      \"windowed_d3_by_kind\": {";
    for (int w = 0; w < kNumWindowKinds; ++w) {
        out << (w ? "," : "") << "\"" << window_kind_name(w) << "\":" << wins_by_win[w];
    }
    out << "},\n";
    out << "      \"d3_bloom_wins\": " << tot_d3_bloom_wins << ",\n";
    out << "      \"d3_bloom_ops_saved\": " << tot_d3_bloom_ops << ",\n";
    out << "      \"k8_d3_d2_d1_wins\": " << wins_k[KERN_D3_D2_D1] << ",\n";
    out << "      \"k8_d3_d2_d1_ops_saved\": " << ops_k[KERN_D3_D2_D1] << ",\n";
    out << "      \"k9_d2addd2_d1_wins\": " << wins_k[KERN_D2_ADD_D2_D1] << ",\n";
    out << "      \"k9_d2addd2_d1_ops_saved\": " << ops_k[KERN_D2_ADD_D2_D1] << ",\n";
    out << "      \"k10_exact_div_tb_wins\": " << wins_k[KERN_EXACT_DIV_SCALE] << ",\n";
    out << "      \"k10_exact_div_tb_ops_saved\": " << ops_k[KERN_EXACT_DIV_SCALE] << ",\n";
    out << "      \"exact_div_scale_total_wins\": " << tot_ediv_wins << ",\n";
    out << "      \"exact_div_scale_total_ops_saved\": " << tot_ediv_ops << ",\n";
    out << "      \"soft_reg_cap_attempts\": " << tot_soft_att << ",\n";
    out << "      \"soft_reg_cap_wins\": " << tot_soft_wins << ",\n";
    out << "      \"soft_reg_cap_ops_saved\": " << tot_soft_ops << ",\n";
    out << "      \"soft_reg_cap_topo_wins\": " << tot_soft_topo << ",\n";
    out << "      \"soft_reg_cap_remat_wins\": " << tot_soft_remat << ",\n";
    out << "      \"soft_reg_cap_regsched_wins\": " << tot_soft_regsched << ",\n";
    out << "      \"soft_reg_cap_decomps\": " << tot_soft_decomps << "\n";
    out << "    },\n";
    out << "    \"v5_attribution\": {\n";
    out << "      \"k5_total_wins\": " << wins_k[KERN_D2_MULT] << ",\n";
    out << "      \"k5_total_ops_saved\": " << ops_k[KERN_D2_MULT] << ",\n";
    out << "      \"k5_stream_hits\": " << tot_k5_stream_hits << ",\n";
    out << "      \"k5_stream_wins\": " << tot_k5_stream_wins << ",\n";
    out << "      \"k5_stream_ops_saved\": " << tot_k5_stream_ops << ",\n";
    out << "      \"avg_ms_k5\": " << (tot_queries > 0 ? tot_k5 / tot_queries : 0.0) << ",\n";
    out << "      \"ediv_k5_goals\": " << tot_ediv_k5_goals << ",\n";
    out << "      \"ediv_k5_hits\": " << tot_ediv_k5_hits << ",\n";
    out << "      \"ediv_k5_wins\": " << tot_ediv_k5_wins << ",\n";
    out << "      \"ediv_k5_ops_saved\": " << tot_ediv_k5_ops << ",\n";
    out << "      \"avg_ms_ediv_k5\": " << (tot_queries > 0 ? tot_ediv_k5_ms / tot_queries : 0.0) << ",\n";
    out << "      \"c3_runs\": " << tot_c3_runs << ",\n";
    out << "      \"c3_tuples_collected\": " << tot_c3_tuples << ",\n";
    out << "      \"c3_collided_hubs_2t\": " << tot_c3_hubs_2t << ",\n";
    out << "      \"c3_collided_hubs_3t\": " << tot_c3_hubs_3t << ",\n";
    out << "      \"c3_splices_attempted\": " << tot_c3_att << ",\n";
    out << "      \"c3_wins\": " << tot_c3_wins << ",\n";
    out << "      \"c3_ops_saved\": " << tot_c3_ops << ",\n";
    out << "      \"total_c3_ms\": " << tot_c3_ms << "\n";
    out << "    },\n";
    out << "    \"warm_peak_decomps\": " << tot_peak_decomps << ",\n";
    out << "    \"warm_remat_rescues\": " << tot_remat << ",\n";
    out << "    \"cold_restarts_run\": " << tot_cold_runs << ",\n";
    out << "    \"cold_targets_rem_mitm\": " << tot_cold_rem << ",\n";
    out << "    \"cold_targets_horner\": " << tot_cold_horner << ",\n";
    out << "    \"shared_d1_wins\": " << tot_shared_d1 << ",\n";
    out << "    \"winning_modes\": {\"init\":" << wins_mode_init
        << ",\"warm\":" << wins_mode_warm
        << ",\"cold\":" << wins_mode_cold << "},\n";
    out << "    \"wins_by_kernel\": {";
    for (int k = 0; k < kNumKernels; ++k) {
        out << (k ? "," : "") << "\"" << kernel_name(k) << "\":" << wins_k[k];
    }
    out << "},\n";
    out << "    \"ops_saved_by_kernel\": {";
    for (int k = 0; k < kNumKernels; ++k) {
        out << (k ? "," : "") << "\"" << kernel_name(k) << "\":" << ops_k[k];
    }
    out << "},\n";
    out << "    \"hits_by_kernel\": {";
    for (int k = 0; k < kNumKernels; ++k) {
        out << (k ? "," : "") << "\"" << kernel_name(k) << "\":" << hits_k[k];
    }
    out << "},\n";
    out << "    \"wins_by_rsrc\": {\"exact\":" << wins_rsrc[0]
        << ",\"le2\":" << wins_rsrc[1]
        << ",\"D3_tree\":" << wins_rsrc[2]
        << ",\"D3_chain\":" << wins_rsrc[3]
        << ",\"D2_bloom\":" << wins_rsrc[4] << "},\n";
    out << "    \"wins_by_ops\": [";
    for (int c = 0; c < 16; ++c) out << (c ? "," : "") << wins_ops[c];
    out << "]\n";
    out << "  },\n";
    out << "  \"puzzles\": [\n";
    for (size_t i = 0; i < reports.size(); ++i) {
        const auto& r = reports[i];
        out << "    {\"id\":\"" << r.id
            << "\",\"n_targets\":" << r.n_targets
            << ",\"max_bits\":" << r.max_target_bits
            << ",\"ceiling_ratio\":" << r.ceiling_ratio
            << ",\"init_len\":" << r.init_len
            << ",\"init_pk\":" << r.init_peak_regs
            << ",\"warm_best\":" << r.warm_best_len
            << ",\"cold_best\":" << r.cold_best_len
            << ",\"final_len\":" << r.final_len
            << ",\"delta\":" << (r.final_len - r.init_len)
            << ",\"mode\":\"" << r.winning_mode << "\""
            << ",\"peak_regs\":" << r.final_peak_regs
            << ",\"verified\":" << (r.verified_ok ? "true" : "false")
            << ",\"elapsed_sec\":" << r.elapsed_sec
            << ",\"builds\":" << r.gpu_bank_builds
            << ",\"queries\":" << r.gpu_target_queries
            << ",\"d3_builds\":" << r.d3_bank_builds
            << ",\"warm_wins\":" << r.warm_strict_wins
            << ",\"e1_wins\":" << r.warm_e1_wins
            << ",\"e1_d3_wins\":" << r.warm_e1_d3_wins
            << ",\"e2_wins\":" << r.warm_e2_wins
            << ",\"e2_d3_wins\":" << r.warm_e2_d3_wins
            << ",\"joint_wins\":" << r.warm_joint_wins
            << ",\"c2_wins\":" << r.warm_pass_c2_wins
            << ",\"k5_wins\":" << r.wins_by_kernel[KERN_D2_MULT]
            << ",\"k5_stream_wins\":" << r.k5_stream_wins
            << ",\"k5_stream_ops\":" << r.k5_stream_ops_saved
            << ",\"ediv_k5_hits\":" << r.ediv_k5_hits
            << ",\"ediv_k5_wins\":" << r.ediv_k5_wins
            << ",\"ediv_k5_ops\":" << r.ediv_k5_ops_saved
            << ",\"c3_tuples\":" << r.c3_tuples_collected
            << ",\"c3_hubs_2t\":" << r.c3_collided_hubs_2t
            << ",\"c3_hubs_3t\":" << r.c3_collided_hubs_3t
            << ",\"c3_att\":" << r.c3_splices_attempted
            << ",\"c3_wins\":" << r.c3_wins
            << ",\"c3_ops\":" << r.c3_ops_saved
            << ",\"k6_wins\":" << r.wins_by_kernel[KERN_POLLARD_RHO]
            << ",\"k7_wins\":" << r.wins_by_kernel[KERN_D2_ADD_D2]
            << ",\"k8_wins\":" << r.wins_by_kernel[KERN_D3_D2_D1]
            << ",\"k9_wins\":" << r.wins_by_kernel[KERN_D2_ADD_D2_D1]
            << ",\"k10_wins\":" << r.wins_by_kernel[KERN_EXACT_DIV_SCALE]
            << ",\"win_d3_builds\":" << r.windowed_d3_builds
            << ",\"win_d3_wins\":" << r.windowed_d3_wins
            << ",\"win_d3_ops\":" << r.windowed_d3_ops_saved
            << ",\"ediv_wins\":" << r.exact_div_scale_wins
            << ",\"soft_att\":" << r.soft_reg_cap_attempts
            << ",\"soft_wins\":" << r.soft_reg_cap_wins
            << ",\"soft_ops\":" << r.soft_reg_cap_ops_saved
            << ",\"soft_topo\":" << r.soft_reg_cap_topo_wins
            << ",\"soft_remat\":" << r.soft_reg_cap_remat_wins
            << ",\"peak_decomps\":" << r.warm_peak_decomps
            << ",\"remat\":" << r.warm_remat_rescues
            << ",\"shared_d1\":" << r.shared_d1_wins
            << ",\"d3_tree_wins\":" << r.wins_by_rsrc[2]
            << ",\"d3_chain_wins\":" << r.wins_by_rsrc[3]
            << ",\"d2_bloom_wins\":" << r.wins_by_rsrc[4]
            << ",\"le2_wins\":" << r.wins_by_rsrc[1]
            << "}" << (i + 1 < reports.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv = "data/puzzles.csv";
    std::string practice_csv;
    std::string warm_path;
    std::string out_dir;
    std::string out_csv;
    std::string bench_json;
    std::string ids_arg;
    std::string shard_spec;

    OracleConfig ocfg{};
    SolverOptions sopts{};
    int num_gpus = 1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };

        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--puzzles") {
            puzzles_csv = need_val(a);
        } else if (a == "--practice-puzzles") {
            practice_csv = need_val(a);
        } else if (a == "--warm-start" || a == "--init") {
            warm_path = need_val(a);
        } else if (a == "--out-dir") {
            out_dir = need_val(a);
        } else if (a == "--out-csv") {
            out_csv = need_val(a);
        } else if (a == "--bench-json") {
            bench_json = need_val(a);
        } else if (a == "--ids") {
            ids_arg = need_val(a);
        } else if (a == "--shard-spec") {
            shard_spec = need_val(a);
        } else if (a == "--seconds-per-puzzle") {
            sopts.seconds_per_puzzle = std::stod(need_val(a));
        } else if (a == "--cold-restarts") {
            sopts.cold_restarts = std::stoi(need_val(a));
        } else if (a == "--warm-only") {
            sopts.enable_cold_start = false;
            sopts.cold_restarts = 0;
        } else if (a == "--cold-only") {
            sopts.enable_warm_start = false;
        } else if (a == "--bloom-mb") {
            ocfg.bloom_mb = std::stoi(need_val(a));
        } else if (a == "--max-le2") {
            ocfg.max_le2 = std::stoi(need_val(a));
        } else if (a == "--knn") {
            ocfg.knn_d2 = std::max(2, std::stoi(need_val(a)));
            ocfg.knn_le1 = std::max(4, ocfg.knn_d2 * 2);
        } else if (a == "--pollard-ms") {
            ocfg.pollard_time_cap_ms = std::max(0.5, std::stod(need_val(a)));
        } else if (a == "--no-d3-bloom") {
            ocfg.enable_d3_bloom = false;
        } else if (a == "--no-d3-chain") {
            ocfg.enable_d3_chain = false;
        } else if (a == "--no-k5") {
            ocfg.enable_kernel5 = false;
        } else if (a == "--k5-samples") {
            ocfg.k5_d2_samples = std::max(0, std::stoi(need_val(a)));
        } else if (a == "--k5-wing-samples") {
            ocfg.k5_wing_samples = std::max(0, std::stoi(need_val(a)));
        } else if (a == "--no-dense-k5") {
            ocfg.k5_d2_samples = 524288;
            ocfg.k5_wing_samples = 262144;
        } else if (a == "--enable-ediv-k5") {
            ocfg.enable_ediv_k5 = true;
        } else if (a == "--no-ediv-k5") {
            ocfg.enable_ediv_k5 = false;
        } else if (a == "--ediv-k5-k") {
            ocfg.ediv_k5_k = std::max(0, std::stoi(need_val(a)));
        } else if (a == "--ediv-k5-samples") {
            ocfg.ediv_k5_samples = std::max(0, std::stoi(need_val(a)));
        } else if (a == "--enable-pass-c3") {
            sopts.enable_pass_c3 = true;
        } else if (a == "--no-pass-c3") {
            sopts.enable_pass_c3 = false;
        } else if (a == "--c3-samples") {
            sopts.c3_samples_per_target = std::max(0, std::stoi(need_val(a)));
        } else if (a == "--c3-max-targets") {
            sopts.c3_max_targets = std::clamp(std::stoi(need_val(a)), 2, kMaxC3Targets);
        } else if (a == "--no-k6") {
            ocfg.enable_kernel6 = false;
        } else if (a == "--k7-mode") {
            std::string m = need_val(a);
            if (m == "off") { ocfg.k7_mode = K7_OFF; ocfg.enable_kernel7 = false; }
            else if (m == "fast") { ocfg.k7_mode = K7_FAST; ocfg.enable_kernel7 = true; }
            else if (m == "full") { ocfg.k7_mode = K7_FULL; ocfg.enable_kernel7 = true; }
            else {
                std::cerr << "Invalid --k7-mode: " << m << " (expected off|fast|full)\n";
                return 2;
            }
        } else if (a == "--no-k7") {
            ocfg.k7_mode = K7_OFF;
            ocfg.enable_kernel7 = false;
        } else if (a == "--no-k8") {
            ocfg.enable_kernel8 = false;
        } else if (a == "--no-k9") {
            ocfg.enable_kernel9 = false;
        } else if (a == "--no-k10") {
            ocfg.enable_kernel10 = false;
        } else if (a == "--no-windowed-d3") {
            sopts.enable_windowed_d3 = false;
        } else if (a == "--lean") {
            apply_lean_mode(ocfg, sopts);
        } else if (a == "--d3-window-cap") {
            sopts.d3_window_cap = std::clamp(std::stoi(need_val(a)), 40, 64);
        } else if (a == "--no-soft-reg-cap") {
            sopts.enable_soft_reg_cap = false;
        } else if (a == "--soft-reg-cap") {
            sopts.soft_reg_cap = std::max(48, std::stoi(need_val(a)));
        } else if (a == "--soft-beam-width") {
            sopts.soft_beam_width = std::max(4, std::stoi(need_val(a)));
        } else if (a == "--no-async-pollard") {
            ocfg.enable_async_pollard = false;
        } else if (a == "--no-backbone-pass") {
            sopts.enable_backbone_pass = false;
        } else if (a == "--no-joint") {
            sopts.enable_joint_2target = false;
        } else if (a == "--no-c2") {
            sopts.enable_pass_c2 = false;
        } else if (a == "--no-peak-decomp") {
            sopts.enable_peak_decomp = false;
        } else if (a == "--no-lateral") {
            sopts.enable_lateral_walk = false;
        } else if (a == "--no-remat") {
            sopts.enable_remat_rescue = false;
        } else if (a == "--gpu") {
            ocfg.device_id = std::stoi(need_val(a));
        } else if (a == "--gpus") {
            num_gpus = std::max(1, std::stoi(need_val(a)));
        } else if (a == "--seed") {
            sopts.seed = std::stoull(need_val(a));
        } else if (a == "--verbose") {
            sopts.verbose = true;
        } else {
            std::cerr << "Unknown option: " << a << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!shard_spec.empty()) {
        std::string txt = io::read_file_all(shard_spec);
        if (ids_arg.empty()) ids_arg = shard_spec;
        std::string sp = extract_json_string(txt, "puzzles_csv");
        if (!sp.empty()) puzzles_csv = sp;
    }

    auto puzzles = io::load_puzzles_csv(puzzles_csv);
    if (!practice_csv.empty()) {
        auto prac = io::load_puzzles_csv(practice_csv);
        for (auto& kv : prac) puzzles[kv.first] = std::move(kv.second);
    }

    auto warm_map = io::load_init_programs(warm_path);

    std::vector<std::string> target_ids;
    if (!ids_arg.empty()) {
        target_ids = io::parse_ids_spec(ids_arg);
    } else {
        target_ids.reserve(puzzles.size());
        for (const auto& kv : puzzles) target_ids.push_back(kv.first);
        std::sort(target_ids.begin(), target_ids.end());
    }

    // Filter to known puzzle IDs
    std::vector<std::string> valid_ids;
    for (const auto& id : target_ids) {
        if (puzzles.count(id)) valid_ids.push_back(id);
    }
    if (valid_ids.empty()) {
        std::cerr << "No matching puzzle IDs found.\n";
        return 1;
    }

    int avail_gpus = get_cuda_device_count();
    if (avail_gpus <= 0) {
        std::cerr << "No CUDA GPUs detected.\n";
        return 1;
    }
    int actual_gpus = std::min(num_gpus, avail_gpus);
    if (num_gpus > 1 && actual_gpus < num_gpus) {
        std::cerr << "Warning: requested " << num_gpus << " GPUs, only " << avail_gpus << " available.\n";
    }

    bool is_lean = (!sopts.enable_windowed_d3 && !ocfg.enable_kernel8 && !ocfg.enable_kernel9 && !ocfg.enable_kernel10);
    std::cout << "[bilinear_mitm_v5] Solving " << valid_ids.size() << " puzzles on "
              << actual_gpus << " GPU(s), budget=" << sopts.seconds_per_puzzle
              << "s/p, cold_restarts=" << sopts.cold_restarts
              << ", bloom_mb=" << ocfg.bloom_mb
              << ", lean=" << (is_lean ? 1 : 0)
              << ", k5=" << ocfg.k5_d2_samples << "+" << ocfg.k5_wing_samples
              << ", ediv_k5=" << (ocfg.enable_ediv_k5 ? ocfg.ediv_k5_k : 0)
              << ", c3=" << (sopts.enable_pass_c3 ? 1 : 0)
              << ", soft_cap=" << (sopts.enable_soft_reg_cap ? sopts.soft_reg_cap : 0) << "\n";

    auto t_wall0 = std::chrono::steady_clock::now();

    std::vector<PuzzleReport> reports(valid_ids.size());
    std::unordered_map<std::string, std::vector<santa2026::Instruction>> solved_map;
    std::mutex io_mtx;
    std::atomic<size_t> next_idx{0};
    GpuDeviceInfo primary_dev{};

    auto worker_fn = [&](int worker_id) {
        OracleConfig wcfg = ocfg;
        wcfg.device_id = (actual_gpus > 1) ? worker_id : ocfg.device_id;
        // Keep host thread count <= 2 when running 2 GPUs in parallel (Kaggle 2x T4 / CPU cap)
        if (actual_gpus > 1) wcfg.enable_async_pollard = false;
        GpuBilinearOracle oracle(wcfg);

        {
            std::lock_guard<std::mutex> lk(io_mtx);
            if (worker_id == 0) primary_dev = oracle.device_info();
            std::cout << "  [GPU " << wcfg.device_id << "] " << oracle.device_info().name
                      << " (SM=" << oracle.device_info().sm_count
                      << ", CC=" << oracle.device_info().cc_major << "." << oracle.device_info().cc_minor
                      << ", VRAM=" << oracle.device_info().total_vram_mb << " MiB"
                      << ", Bloom=" << oracle.device_info().alloc_bloom_mb << " MiB)\n";
        }

        while (true) {
            size_t idx = next_idx.fetch_add(1);
            if (idx >= valid_ids.size()) break;
            const std::string& pid = valid_ids[idx];
            const auto& puz = puzzles.at(pid);

            std::vector<santa2026::Instruction> init_p;
            auto wit = warm_map.find(pid);
            if (wit != warm_map.end()) init_p = wit->second;

            SolverOptions lopts = sopts;
            lopts.seed = sopts.seed ^ (static_cast<uint64_t>(idx + 1) * 0x9e3779b97f4a7c15ULL);

            PuzzleReport rep = solve_puzzle_bilinear_mitm(puz, init_p, oracle, lopts);

            {
                std::lock_guard<std::mutex> lk(io_mtx);
                if (!out_dir.empty() && rep.verified_ok) {
                    io::write_program_json_file(out_dir, pid, rep.best_program);
                }
                solved_map[pid] = rep.best_program;
                std::cout << "  [" << (idx + 1) << "/" << valid_ids.size() << "] " << pid
                          << " (" << rep.n_targets << "t, " << rep.max_target_bits << "b)"
                          << ": init=" << rep.init_len
                          << " warm=" << rep.warm_best_len
                          << " cold=" << rep.cold_best_len
                          << " -> final=" << rep.final_len
                          << " (delta=" << (rep.final_len - rep.init_len)
                          << ", mode=" << rep.winning_mode
                          << ", pk=" << rep.init_peak_regs << "->" << rep.final_peak_regs
                          << ", e1=" << rep.warm_e1_wins << "(d3:" << rep.warm_e1_d3_wins << ")"
                          << ", e2=" << rep.warm_e2_wins
                          << ", c2=" << rep.warm_pass_c2_wins
                          << ", k5=" << rep.wins_by_kernel[KERN_D2_MULT]
                          << "(str:" << rep.k5_stream_wins << ",ed:" << rep.ediv_k5_wins << ")"
                          << ", c3=" << rep.c3_wins << "(h2:" << rep.c3_collided_hubs_2t << ",h3:" << rep.c3_collided_hubs_3t << ")"
                          << ", k8=" << rep.wins_by_kernel[KERN_D3_D2_D1]
                          << ", k9=" << rep.wins_by_kernel[KERN_D2_ADD_D2_D1]
                          << ", k10=" << rep.wins_by_kernel[KERN_EXACT_DIV_SCALE]
                          << ", wd3=" << rep.windowed_d3_wins
                          << ", soft=" << rep.soft_reg_cap_wins
                          << ", dec=" << rep.warm_peak_decomps
                          << ", ok=" << (rep.verified_ok ? 1 : 0)
                          << ", bld=" << rep.gpu_bank_builds << "(d3:" << rep.d3_bank_builds << ")"
                          << ", qry=" << rep.gpu_target_queries
                          << ", " << std::fixed << std::setprecision(1) << rep.elapsed_sec << "s)\n"
                          << std::flush;
                reports[idx] = std::move(rep);
            }
        }
    };

    if (actual_gpus == 1) {
        worker_fn(0);
    } else {
        std::vector<std::thread> threads;
        for (int g = 0; g < actual_gpus; ++g) threads.emplace_back(worker_fn, g);
        for (auto& th : threads) th.join();
    }

    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();

    if (!out_csv.empty()) {
        // If warm_start had other puzzles (e.g. full 1000-row CSV), only output solved valid_ids
        // (eval_bench --suite dev40_scored works directly on subset CSVs or full CSVs!)
        io::write_submission_csv(out_csv, valid_ids, solved_map);
    }
    if (!bench_json.empty()) {
        write_bench_json(bench_json, primary_dev, ocfg, sopts, actual_gpus, reports, wall_sec);
    }

    long long sum_init = 0, sum_final = 0, sum_targets = 0;
    bool all_ok = true;
    for (const auto& r : reports) {
        sum_init += r.init_len;
        sum_final += r.final_len;
        sum_targets += r.n_targets;
        if (!r.verified_ok) all_ok = false;
    }

    int s_e1 = 0, s_e1_d3 = 0, s_e2 = 0, s_e2_d3 = 0, s_c2 = 0, s_c1 = 0;
    int s_k5 = 0, s_k6 = 0, s_k7 = 0, s_k8 = 0, s_k9 = 0, s_k10 = 0, s_d3b = 0;
    int s_wd3_b = 0, s_wd3_w = 0, s_wd3_ops = 0, s_ediv_w = 0, s_ediv_ops = 0;
    int s_soft_att = 0, s_soft_w = 0, s_soft_ops = 0, s_soft_topo = 0, s_soft_rem = 0, s_soft_rs = 0;
    int s_k5str_w = 0, s_k5str_ops = 0, s_edk5_w = 0, s_edk5_ops = 0;
    uint64_t s_edk5_hits = 0, s_c3_tup = 0, s_c3_h2 = 0, s_c3_h3 = 0;
    int s_c3_att = 0, s_c3_w = 0, s_c3_ops = 0;
    for (const auto& r : reports) {
        s_k5str_w += r.k5_stream_wins;
        s_k5str_ops += r.k5_stream_ops_saved;
        s_edk5_hits += r.ediv_k5_hits;
        s_edk5_w += r.ediv_k5_wins;
        s_edk5_ops += r.ediv_k5_ops_saved;
        s_c3_tup += r.c3_tuples_collected;
        s_c3_h2 += r.c3_collided_hubs_2t;
        s_c3_h3 += r.c3_collided_hubs_3t;
        s_c3_att += r.c3_splices_attempted;
        s_c3_w += r.c3_wins;
        s_c3_ops += r.c3_ops_saved;
        s_e1 += r.warm_e1_wins;
        s_e1_d3 += r.warm_e1_d3_wins;
        s_e2 += r.warm_e2_wins;
        s_e2_d3 += r.warm_e2_d3_wins;
        s_c2 += r.warm_pass_c2_wins;
        s_c1 += r.warm_joint_wins;
        s_k5 += r.wins_by_kernel[KERN_D2_MULT];
        s_k6 += r.wins_by_kernel[KERN_POLLARD_RHO];
        s_k7 += r.wins_by_kernel[KERN_D2_ADD_D2];
        s_k8 += r.wins_by_kernel[KERN_D3_D2_D1];
        s_k9 += r.wins_by_kernel[KERN_D2_ADD_D2_D1];
        s_k10 += r.wins_by_kernel[KERN_EXACT_DIV_SCALE];
        s_d3b += r.d3_bank_builds;
        s_wd3_b += r.windowed_d3_builds;
        s_wd3_w += r.windowed_d3_wins;
        s_wd3_ops += r.windowed_d3_ops_saved;
        s_ediv_w += r.exact_div_scale_wins;
        s_ediv_ops += r.exact_div_scale_ops_saved;
        s_soft_att += r.soft_reg_cap_attempts;
        s_soft_w += r.soft_reg_cap_wins;
        s_soft_ops += r.soft_reg_cap_ops_saved;
        s_soft_topo += r.soft_reg_cap_topo_wins;
        s_soft_rem += r.soft_reg_cap_remat_wins;
        s_soft_rs += r.soft_reg_cap_regsched_wins;
    }

    std::cout << "\n=== SUMMARY (" << reports.size() << " puzzles, " << std::fixed << std::setprecision(1)
              << wall_sec << "s wall) ===\n"
              << "  All verified: " << (all_ok ? "YES" : "NO") << "\n"
              << "  Total init:   " << sum_init << "\n"
              << "  Total final:  " << sum_final << " (delta = " << (sum_final - sum_init) << ")\n"
              << "  Ops/target:   " << std::setprecision(3)
              << (sum_targets > 0 ? static_cast<double>(sum_final) / sum_targets : 0.0) << "\n"
              << "  v3 Telemetry: e1_wins=" << s_e1 << " (e1_d3=" << s_e1_d3
              << "), e2_wins=" << s_e2 << " (e2_d3=" << s_e2_d3
              << "), c1_wins=" << s_c1 << ", c2_wins=" << s_c2
              << ", k5=" << s_k5 << ", k6=" << s_k6 << ", k7=" << s_k7
              << ", d3_builds=" << s_d3b << "\n"
              << "  v4 Upgrades:  Windowed_D3=" << s_wd3_w << " wins (-" << s_wd3_ops << " ops, " << s_wd3_b << " builds)"
              << ", K8_(D3*D2)+-D1=" << s_k8
              << ", K9_(D2+-D2)*D1+-D1=" << s_k9
              << ", K10_ExactDiv=" << s_k10 << " (all_ediv=" << s_ediv_w << ", -" << s_ediv_ops << " ops)"
              << ", SoftRegCap=" << s_soft_w << "/" << s_soft_att << " (-" << s_soft_ops
              << " ops; topo=" << s_soft_topo << ", remat=" << s_soft_rem << ", regsched=" << s_soft_rs << ")\n"
              << "  v5 Upgrades:  Dense_K5_stream=" << s_k5str_w << " wins (-" << s_k5str_ops << " ops; total_k5=" << s_k5 << ")"
              << ", Ediv_K5=" << s_edk5_w << " wins (-" << s_edk5_ops << " ops, " << s_edk5_hits << " hits)"
              << ", Pass_C3=" << s_c3_w << "/" << s_c3_att << " wins (-" << s_c3_ops
              << " ops; tuples=" << s_c3_tup << ", h2=" << s_c3_h2 << ", h3=" << s_c3_h3 << ")\n";

    return all_ok ? 0 : 1;
}
