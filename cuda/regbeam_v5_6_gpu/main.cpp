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
#include "gpu_engine.cuh"
#include "regbeam_solver.hpp"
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

const char* tier_name(int t) {
    if (t == 0) return "K";
    if (t == 1) return "D1";
    return "D2";
}

void write_qr_cost_map(std::ofstream& out, const uint64_t arr[10]) {
    out << "{";
    bool first = true;
    for (int c = 0; c < 10; ++c) {
        if (arr[c] == 0ULL) continue;
        if (!first) out << ", ";
        first = false;
        out << "\"" << c << "\": " << arr[c];
    }
    out << "}";
}

void write_qr_tier_map(std::ofstream& out, const uint64_t arr[27]) {
    out << "{";
    bool first = true;
    for (int idx = 0; idx < 27; ++idx) {
        if (arr[idx] == 0ULL) continue;
        int u = idx / 9;
        int q = (idx / 3) % 3;
        int r = idx % 3;
        if (!first) out << ", ";
        first = false;
        out << "\"" << tier_name(u) << "_" << tier_name(q) << "_" << tier_name(r) << "\": " << arr[idx];
    }
    out << "}";
}

void write_stats_json(
    const std::string& path,
    const std::vector<regbeam_v5::ColdSolveReport>& reports) {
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
        out << "      \"valid\": " << (r.valid ? "true" : "false") << ",\n";
        out << "      \"arm1_ops\": " << r.arm1_ops << ",\n";
        out << "      \"arm1_peak\": " << r.arm1_peak << ",\n";
        out << "      \"arm1_pre_dce_ops\": " << r.arm1_pre_dce_ops << ",\n";
        out << "      \"arm1_elapsed_sec\": " << std::fixed << std::setprecision(3) << r.arm1_elapsed_sec << ",\n";
        out << "      \"winning_pass_kind\": \"" << json_escape(r.winning_pass_kind) << "\",\n";
        out << "      \"lrm_fallback_used\": " << (r.lrm_fallback_used ? "true" : "false") << ",\n";
        out << "      \"fullk_best_ops\": " << r.fullk_best_ops << ",\n";
        out << "      \"epoch2_rollouts_valid\": " << r.epoch2_rollouts_valid << ",\n";
        out << "      \"epoch2_best_ops\": " << r.epoch2_best_ops << ",\n";
        out << "      \"remat_attempts\": " << r.remat_attempts << ",\n";
        out << "      \"remat_successes\": " << r.remat_successes << ",\n";
        out << "      \"remat_ops_pre_c1_best\": " << r.remat_ops_pre_c1_best << ",\n";
        out << "      \"post_s4a_c1_ops_saved\": " << r.post_s4a_c1_ops_saved_best << ",\n";
        out << "      \"post_s4a_c1_total_ops_saved\": " << r.post_s4a_c1_total_ops_saved << ",\n";
        out << "      \"remat_ops_used_best\": " << r.remat_ops_used_best << ",\n";
        out << "      \"remat_peak_before_best\": " << r.remat_peak_before_best << ",\n";
        out << "      \"remat_peak_after_best\": " << r.remat_peak_after_best << ",\n";
        out << "      \"stage4a_triggers\": " << r.stage4a_triggers << ",\n";
        out << "      \"stage4a_successes\": " << r.stage4a_successes << ",\n";
        out << "      \"stage4b_triggers\": " << r.stage4b_triggers << ",\n";
        out << "      \"stage4b_successes\": " << r.stage4b_successes << ",\n";
        out << "      \"best_remat_stage\": \"" << json_escape(r.best_remat_stage) << "\",\n";
        out << "      \"warm_neutral_peak_sheds\": " << r.warm_neutral_peak_sheds << ",\n";
        out << "      \"c3_peak_sheds\": " << r.c3_peak_sheds << ",\n";
        out << "      \"arm1_total_divs\": " << r.arm1_total_divs << ",\n";
        out << "      \"arm1_large_divs_d10\": " << r.arm1_large_divs_d10 << ",\n";
        out << "      \"arm1_target_large_divs_d10\": " << r.arm1_target_large_divs_d10 << ",\n";
        out << "      \"cold_passes_completed\": " << r.cold_passes_completed << ",\n";
        out << "      \"cold_rollouts_evaluated\": " << r.cold_rollouts_evaluated << ",\n";
        out << "      \"joint_pair_steps_used\": " << r.joint_pair_steps_used << ",\n";
        out << "      \"batch_d2d3_steps_used\": " << r.batch_d2d3_steps_used << ",\n";
        out << "      \"qsplit_fallbacks_used\": " << r.qsplit_fallbacks_used << ",\n";
        out << "      \"reg_sched_failures\": " << r.reg_sched_failures << ",\n";
        out << "      \"arm2a_ops\": " << r.arm2a_ops << ",\n";
        out << "      \"arm2a_peak\": " << r.arm2a_peak << ",\n";
        out << "      \"arm2a_total_divs\": " << r.arm2a_total_divs << ",\n";
        out << "      \"arm2a_large_divs_d10\": " << r.arm2a_large_divs_d10 << ",\n";
        out << "      \"arm2a_target_large_divs_d10\": " << r.arm2a_target_large_divs_d10 << ",\n";
        out << "      \"arm2a_elapsed_sec\": " << std::fixed << std::setprecision(3) << r.arm2a_elapsed_sec << ",\n";
        out << "      \"warm_rounds_completed\": " << r.warm_rounds_completed << ",\n";
        out << "      \"warm_strict_found\": " << r.warm_strict_found << ",\n";
        out << "      \"warm_strict_rejected\": " << r.warm_strict_rejected << ",\n";
        out << "      \"clone_merge_wins\": " << r.clone_merge_wins << ",\n";
        out << "      \"clone_merge_ops\": " << r.clone_merge_ops << ",\n";
        out << "      \"clone_resynth_wins\": " << r.clone_resynth_wins << ",\n";
        out << "      \"clone_resynth_ops\": " << r.clone_resynth_ops << ",\n";
        out << "      \"phaseA_safe_found\": " << r.phaseA_safe_found << ",\n";
        out << "      \"phaseA_safe_accepted\": " << r.phaseA_safe_accepted << ",\n";
        out << "      \"phaseA_safe_ops_saved\": " << r.phaseA_safe_ops_saved << ",\n";
        out << "      \"phaseB_safe_found\": " << r.phaseB_safe_found << ",\n";
        out << "      \"phaseB_safe_accepted\": " << r.phaseB_safe_accepted << ",\n";
        out << "      \"phaseB_safe_ops_saved\": " << r.phaseB_safe_ops_saved << ",\n";
        out << "      \"cold_qr_selected_wins\": " << r.cold_qr_selected_wins << ",\n";
        out << "      \"warm_qr_selected_wins\": " << r.warm_qr_selected_wins << ",\n";
        out << "      \"qr_selected_wins\": " << (r.cold_qr_selected_wins + r.warm_qr_selected_wins) << ",\n";
        out << "      \"qr_selected_by_cost\": ";
        write_qr_cost_map(out, r.qr_selected_by_cost);
        out << ",\n";
        out << "      \"qr_selected_by_tier\": ";
        write_qr_tier_map(out, r.qr_selected_by_tier);
        out << ",\n";
        out << "      \"warm_attribution\": {";
        size_t ai = 0;
        for (const auto& kv : r.warm_attribution) {
            if (ai++ > 0) out << ", ";
            out << "\"" << json_escape(kv.first) << "\": {\"wins\": " << kv.second.wins
                << ", \"ops_saved\": " << kv.second.ops_saved << "}";
        }
        out << "},\n";
        out << "      \"engine\": {\n";
        out << "        \"bloom_builds\": " << r.engine_stats.bloom_builds << ",\n";
        out << "        \"bloom_build_ms\": " << std::setprecision(2) << r.engine_stats.bloom_build_ms << ",\n";
        out << "        \"beam_calls\": " << r.engine_stats.beam_calls << ",\n";
        out << "        \"beam_ms\": " << r.engine_stats.beam_ms << ",\n";
        out << "        \"beam_verified_hits\": " << r.engine_stats.beam_verified_hits << ",\n";
        out << "        \"beam_largediv_d10_hits\": " << r.engine_stats.beam_largediv_d10_hits << ",\n";
        out << "        \"batch_d2d3_calls\": " << r.engine_stats.batch_d2d3_calls << ",\n";
        out << "        \"batch_d2d3_ms\": " << r.engine_stats.batch_d2d3_ms << ",\n";
        out << "        \"batch_d2d3_verified_hits\": " << r.engine_stats.batch_d2d3_verified_hits << ",\n";
        out << "        \"batch_largediv_d10_hits\": " << r.engine_stats.batch_largediv_d10_hits << ",\n";
        out << "        \"stream_calls\": " << r.engine_stats.stream_calls << ",\n";
        out << "        \"stream_ms\": " << r.engine_stats.stream_ms << ",\n";
        out << "        \"stream_verified_hits\": " << r.engine_stats.stream_verified_hits << ",\n";
        out << "        \"stream_largediv_d10_hits\": " << r.engine_stats.stream_largediv_d10_hits << ",\n";
        out << "        \"qr_d1_calls\": " << r.engine_stats.qr_d1_calls << ",\n";
        out << "        \"qr_d1_ms\": " << r.engine_stats.qr_d1_ms << ",\n";
        out << "        \"qr_d1_hits\": " << r.engine_stats.qr_d1_hits << ",\n";
        out << "        \"qr_d2_calls\": " << r.engine_stats.qr_d2_calls << ",\n";
        out << "        \"qr_d2_ms\": " << r.engine_stats.qr_d2_ms << ",\n";
        out << "        \"qr_d2_hits\": " << r.engine_stats.qr_d2_hits << ",\n";
        out << "        \"qr_verified_chains\": " << r.engine_stats.qr_verified_chains << ",\n";
        out << "        \"qr_by_cost\": ";
        write_qr_cost_map(out, r.engine_stats.qr_by_cost);
        out << ",\n";
        out << "        \"qr_by_tier\": ";
        write_qr_tier_map(out, r.engine_stats.qr_by_tier);
        out << "\n";
        out << "      },\n";
        out << "      \"error\": \"" << json_escape(r.error) << "\"\n";
        out << "    }" << (i + 1 < reports.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
}

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0 << " [options]\n"
              << "  --puzzles <path>         Path to puzzles.csv\n"
              << "  --ids <id1,id2,...>      Comma-separated puzzle IDs\n"
              << "  --init-csv <path>        Optional warm-start CSV (enables warm-only rip-out with --warm-only)\n"
              << "  --warm-only              Skip cold synthesis and run GPU warm rip-out directly on --init-csv\n"
              << "  --cold-sec <double>      Cold beam time budget per puzzle (default: 120)\n"
              << "  --warm-sec <double>      GPU warm time budget per puzzle (default: 45)\n"
              << "  --warm-rounds <int>      Max GPU warm rounds (default: 4, 0 to skip)\n"
              << "  --beam-states <int>      Multi-target beam width W (default: 6)\n"
              << "  --branch-per-state <int> Distinct branches per state (default: 3)\n"
              << "  --reg-cap <int>          Emergency LiveRegMachine cap (default: 45)\n"
              << "  --soft-peak-cap <int>    Full-K soft peak cap before remat (default: 62)\n"
              << "  --max-remat-ops <int>    Max cheap-core remat ops to reach <=48 (default: 16)\n"
              << "  --no-two-phase           Disable 2-phase batched target epochs\n"
              << "  --no-large-div           Disable LargeDiv d>10 upgrades\n"
              << "  --no-qr-mitm             Disable v5 QR-Product-MITM (T = u * q +- r)\n"
              << "  --probe-targets <int>    Targets probed by backward beam per state (default: 7)\n"
              << "  --bloom-mb <int>         Blocked Bloom VRAM in MiB (default: 6144)\n"
              << "  --beam-width <int>       GPU backward peel beam width (default: 32768)\n"
              << "  --expand-width <int>     GPU backward peel expand width (default: 16384)\n"
              << "  --range-radius <int>     Range radius for batched D2*K+-D3 (default: 128)\n"
              << "  --alpha <double>         Multi-target shared-affinity weight (default: 0.45)\n"
              << "  --gpu <int>              CUDA device index (default: 0)\n"
              << "  --seed <uint64>          RNG seed (default: 310001)\n"
              << "  --arm1-csv <path>        Output Arm 1 (Cold Raw) submission CSV\n"
              << "  --out-csv <path>         Output best submission CSV\n"
              << "  --stats-json <path>      Output per-puzzle telemetry JSON\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_path;
    std::string ids_spec;
    std::string init_csv;
    std::string arm1_csv;
    std::string out_csv;
    std::string stats_json;
    bool warm_only = false;

    regbeam_v5::ColdBeamConfig cfg;
    cfg.cold_time_sec = 125.0;
    cfg.warm_time_sec = 155.0;
    cfg.warm_max_rounds = 12;
    cfg.seed = 310001ULL;
    int bloom_mb = 6144;
    int gpu_id = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
            return argv[++i];
        };
        if (arg == "--puzzles") puzzles_path = need_val("--puzzles");
        else if (arg == "--ids") ids_spec = need_val("--ids");
        else if (arg == "--init-csv") init_csv = need_val("--init-csv");
        else if (arg == "--warm-only") warm_only = true;
        else if (arg == "--cold-sec") cfg.cold_time_sec = std::stod(need_val("--cold-sec"));
        else if (arg == "--warm-sec") cfg.warm_time_sec = std::stod(need_val("--warm-sec"));
        else if (arg == "--warm-rounds") cfg.warm_max_rounds = std::stoi(need_val("--warm-rounds"));
        else if (arg == "--beam-states") cfg.beam_states = std::stoi(need_val("--beam-states"));
        else if (arg == "--branch-per-state") cfg.branch_per_state = std::stoi(need_val("--branch-per-state"));
        else if (arg == "--reg-cap") cfg.reg_cap = std::stoi(need_val("--reg-cap"));
        else if (arg == "--soft-peak-cap") cfg.soft_peak_cap = std::stoi(need_val("--soft-peak-cap"));
        else if (arg == "--max-remat-ops") cfg.max_remat_ops = std::stoi(need_val("--max-remat-ops"));
        else if (arg == "--no-two-phase") cfg.enable_two_phase_epochs = false;
        else if (arg == "--no-large-div") cfg.enable_large_div_d10 = false;
        else if (arg == "--no-qr-mitm") cfg.enable_qr_mitm = false;
        else if (arg == "--probe-targets") cfg.probe_targets = std::stoi(need_val("--probe-targets"));
        else if (arg == "--bloom-mb") bloom_mb = std::stoi(need_val("--bloom-mb"));
        else if (arg == "--beam-width") cfg.beam_width = std::stoi(need_val("--beam-width"));
        else if (arg == "--expand-width") cfg.expand_width = std::stoi(need_val("--expand-width"));
        else if (arg == "--range-radius") cfg.stream_range_radius = std::stoi(need_val("--range-radius"));
        else if (arg == "--alpha") cfg.alpha_shared = std::stod(need_val("--alpha"));
        else if (arg == "--gpu") gpu_id = std::stoi(need_val("--gpu"));
        else if (arg == "--seed") cfg.seed = std::stoull(need_val("--seed"));
        else if (arg == "--arm1-csv") arm1_csv = need_val("--arm1-csv");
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
    if (warm_only && init_csv.empty()) {
        std::cerr << "--warm-only requires --init-csv\n";
        return 2;
    }

    auto puzzles = regbeam_v5::io::load_puzzles_csv(puzzles_path);
    auto ids = regbeam_v5::io::split_ids(ids_spec);
    auto init_progs = warm_only ? regbeam_v5::io::load_programs_csv(init_csv)
                                : std::unordered_map<std::string, std::vector<santa2026::Instruction>>{};

    regbeam_v5::GpuRegBeamEngine engine(gpu_id, bloom_mb);
    std::cout << "[regbeam_v5_6_gpu] GPU=" << gpu_id
              << " mode=" << (warm_only ? "WARM_ONLY" : "COLD+WARM")
              << " bloom_mb=" << bloom_mb
              << " (" << engine.bloom_blocks() << " 128b blocks)"
              << " qr_mitm=" << (cfg.enable_qr_mitm ? 1 : 0)
              << " large_div=" << (cfg.enable_large_div_d10 ? 1 : 0)
              << " two_phase=" << (cfg.enable_two_phase_epochs ? 1 : 0)
              << " cold_sec=" << cfg.cold_time_sec
              << " warm_sec=" << cfg.warm_time_sec
              << " warm_rounds=" << cfg.warm_max_rounds
              << " n_puzzles=" << ids.size() << std::endl;

    std::unordered_map<std::string, std::vector<santa2026::Instruction>> arm1_progs;
    std::unordered_map<std::string, std::vector<santa2026::Instruction>> out_progs;
    std::vector<regbeam_v5::ColdSolveReport> reports;
    reports.reserve(ids.size());

    int tot_start = 0;
    int tot_end = 0;

    for (size_t idx = 0; idx < ids.size(); ++idx) {
        const std::string& pid = ids[idx];
        auto pit = puzzles.find(pid);
        if (pit == puzzles.end()) {
            std::cerr << "[ERROR] Unknown puzzle id: " << pid << std::endl;
            return 3;
        }
        const santa2026::Puzzle& p = pit->second;

        regbeam_v5::ColdSolveReport rep;
        if (warm_only) {
            auto iit = init_progs.find(pid);
            if (iit == init_progs.end()) {
                std::cerr << "[ERROR] Missing init program for " << pid << " in " << init_csv << std::endl;
                return 4;
            }
            engine.reset_stats();
            rep.puzzle_id = pid;
            auto vr0 = santa2026::verify_program(p, iit->second, true);
            if (!vr0.valid || vr0.peak_live_regs > p.registers) {
                std::cerr << "[ERROR] Invalid init program for " << pid << ": " << vr0.error << std::endl;
                return 5;
            }
            rep.valid = true;
            rep.winning_pass_kind = "head_warm_init";
            rep.arm1_ops = vr0.length;
            rep.arm1_peak = vr0.peak_live_regs;
            rep.arm1_program = iit->second;
            regbeam_v5::count_program_divs(p, rep.arm1_program,
                                           rep.arm1_total_divs, rep.arm1_large_divs_d10, rep.arm1_target_large_divs_d10);

            auto tw0 = std::chrono::steady_clock::now();
            std::vector<santa2026::Instruction> wprog;
            santa2026::VerifyResult wvr;
            regbeam_v5::run_gpu_warm_polish(
                p, rep.arm1_program, engine,
                cfg.warm_time_sec, cfg.warm_max_rounds, cfg.seed + idx * 1009ULL,
                wprog, wvr,
                rep.warm_rounds_completed, rep.warm_strict_found, rep.warm_strict_rejected,
                rep.warm_attribution,
                cfg.enable_qr_mitm,
                &rep.warm_qr_selected_wins,
                rep.qr_selected_by_cost,
                rep.qr_selected_by_tier,
                &rep.warm_neutral_peak_sheds,
                &rep.clone_merge_wins,
                &rep.clone_merge_ops,
                &rep.clone_resynth_wins,
                &rep.clone_resynth_ops,
                &rep.c3_peak_sheds,
                &rep.phaseA_safe_found,
                &rep.phaseA_safe_accepted,
                &rep.phaseA_safe_ops_saved,
                &rep.phaseB_safe_found,
                &rep.phaseB_safe_accepted,
                &rep.phaseB_safe_ops_saved);
            rep.arm2a_elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
            if (wvr.valid && wvr.peak_live_regs <= p.registers &&
                (wvr.length < vr0.length || (wvr.length == vr0.length && wvr.peak_live_regs < vr0.peak_live_regs))) {
                rep.arm2a_ops = wvr.length;
                rep.arm2a_peak = wvr.peak_live_regs;
                rep.arm2a_program = std::move(wprog);
            } else {
                rep.arm2a_ops = vr0.length;
                rep.arm2a_peak = vr0.peak_live_regs;
                rep.arm2a_program = rep.arm1_program;
            }
            regbeam_v5::count_program_divs(p, rep.arm2a_program,
                                           rep.arm2a_total_divs, rep.arm2a_large_divs_d10, rep.arm2a_target_large_divs_d10);
            rep.engine_stats = engine.stats();
        } else {
            regbeam_v5::ColdBeamConfig pcfg = cfg;
            pcfg.seed = cfg.seed + idx * 1009ULL;
            bool do_warm = (pcfg.warm_max_rounds > 0 && pcfg.warm_time_sec > 2.0);
            rep = regbeam_v5::solve_cold_regbeam(p, engine, pcfg, do_warm);
            if (!rep.valid) {
                std::cerr << "[ERROR] Puzzle " << pid << " failed: " << rep.error << std::endl;
                return 4;
            }
        }

        auto vr1 = santa2026::verify_program(p, rep.arm1_program, true);
        if (!vr1.valid || vr1.peak_live_regs > p.registers) {
            std::cerr << "[ERROR] Arm 1 verify failed for " << pid << ": " << vr1.error << std::endl;
            return 5;
        }
        auto vr2 = santa2026::verify_program(p, rep.arm2a_program, true);
        if (!vr2.valid || vr2.peak_live_regs > p.registers) {
            std::cerr << "[ERROR] Output verify failed for " << pid << ": " << vr2.error << std::endl;
            return 6;
        }

        arm1_progs[pid] = rep.arm1_program;
        out_progs[pid] = rep.arm2a_program;
        tot_start += rep.arm1_ops;
        tot_end += rep.arm2a_ops;

        std::cout << "[GPU " << gpu_id << "][" << (idx + 1) << "/" << ids.size() << "] "
                  << pid << ": " << rep.arm1_ops << "(pk=" << rep.arm1_peak
                  << ",mode=" << rep.winning_pass_kind
                  << ",rm=" << rep.remat_ops_pre_c1_best << "->+" << rep.remat_ops_used_best
                  << "(pc1=-" << rep.post_s4a_c1_ops_saved_best << ")"
                  << ",s4a=" << rep.stage4a_successes << "/" << rep.stage4a_triggers
                  << ",s4b=" << rep.stage4b_successes << "/" << rep.stage4b_triggers
                  << ") -> " << rep.arm2a_ops << "(pk=" << rep.arm2a_peak
                  << ",d=" << (rep.arm2a_ops - rep.arm1_ops)
                  << ",rd=" << rep.warm_rounds_completed
                  << ",c1=" << rep.clone_merge_wins << "(-" << rep.clone_merge_ops << ")"
                  << ",c2=" << rep.clone_resynth_wins << "(-" << rep.clone_resynth_ops << ")"
                  << ",c3=" << rep.c3_peak_sheds
                  << ",aS=" << rep.phaseA_safe_accepted << "/" << rep.phaseA_safe_found << "(-" << rep.phaseA_safe_ops_saved << ")"
                  << ",bS=" << rep.phaseB_safe_accepted << "/" << rep.phaseB_safe_found << "(-" << rep.phaseB_safe_ops_saved << ")"
                  << ",nshed=" << rep.warm_neutral_peak_sheds << ")"
                  << " t=(" << std::fixed << std::setprecision(1) << rep.arm1_elapsed_sec
                  << "s+" << rep.arm2a_elapsed_sec << "s)"
                  << " qr=(d1:" << rep.engine_stats.qr_d1_hits
                  << ",d2:" << rep.engine_stats.qr_d2_hits
                  << ",ver:" << rep.engine_stats.qr_verified_chains
                  << ",win:" << (rep.cold_qr_selected_wins + rep.warm_qr_selected_wins)
                  << ",ms:" << std::setprecision(0) << (rep.engine_stats.qr_d1_ms + rep.engine_stats.qr_d2_ms) << ")"
                  << std::endl;

        reports.push_back(std::move(rep));
        if (!arm1_csv.empty()) regbeam_v5::io::write_submission_csv(arm1_csv, ids, arm1_progs);
        regbeam_v5::io::write_submission_csv(out_csv, ids, out_progs);
        if (!stats_json.empty()) write_stats_json(stats_json, reports);
    }

    std::cout << "[DONE GPU " << gpu_id << "] start_total=" << tot_start
              << " end_total=" << tot_end
              << " (delta=" << (tot_end - tot_start) << ")" << std::endl;
    return 0;
}
