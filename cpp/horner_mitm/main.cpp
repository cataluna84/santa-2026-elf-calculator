// Clean-Room C++20 CLI for Multi-Stage Backward Horner Meet-in-the-Middle (cpp/horner_mitm).
//   Mode 1 (--mode warm --init-csv <csv>): Target-Rip + 2-Target Joint Horner Optimizer.
//   Mode 2 (--mode cold):                  Cold-Start Rolling-Pool Horner Synthesizer.

#include "arith.hpp"
#include "backward_horner.hpp"
#include "forward_oracle.hpp"
#include "horner_cold.hpp"
#include "horner_warm.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

void print_usage(const char* argv0) {
    std::cerr
        << "Usage: " << argv0 << " [options]\n"
        << "Required:\n"
        << "  --puzzles <csv>               Path to puzzles CSV (e.g. data/puzzles.csv)\n"
        << "  --out-csv <csv>               Output programs CSV (id,program)\n"
        << "Optional:\n"
        << "  --ids <file|comma-list>       Subset of puzzle IDs to solve\n"
        << "  --mode <warm|cold>            Solver mode (default: warm if --init-csv else cold)\n"
        << "  --init-csv <csv>              Initial warm programs CSV (required for warm mode)\n"
        << "  --out-json <json>             Detailed per-puzzle telemetry JSON\n"
        << "  --seconds-per-puzzle <float>  Time budget per puzzle in seconds (default: 30.0)\n"
        << "  --threads <int>               OpenMP worker threads (default: 4)\n"
        << "  --seed <uint64>               Base RNG seed (default: 42)\n"
        << "  --quiet                       Reduce stdout progress output\n";
}

struct PuzzleTelemetry {
    std::string id;
    std::string mode;
    bool valid = false;
    int max_bits = 0;
    int sum_bits = 0;
    int n_targets = 0;
    int init_ops = 0;
    int init_peak = 0;
    int pre_polish_ops = 0;
    int best_ops = 0;
    int peak_live = 0;
    double bits_per_op = 0.0;
    double elapsed_sec = 0.0;
    // Warm attribution
    int passes = 0;
    int single_tested = 0;
    int single_wins = 0;
    int single_ops_saved = 0;
    int f3_wins = 0;
    int pair_tested = 0;
    int pair_wins = 0;
    int pair_ops_saved = 0;
    int hub_wins = 0;
    int peak_decomp_wins = 0;
    int neutral_hops = 0;
    uint64_t bloom_probes = 0;
    uint64_t bloom_hits = 0;
    uint64_t f3_verified = 0;
    // Cold attribution
    int restarts = 0;
    int bank_ops = 0;
    int horner_hits = 0;
    int f3_hits = 0;
    int fallback_hits = 0;
    int polish_ops_saved = 0;
    std::string error;
};

bool write_telemetry_json(
    const std::string& path,
    const std::string& mode,
    const std::vector<PuzzleTelemetry>& rows,
    double total_wall_sec,
    std::string& err) {
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        err = "Failed to open telemetry JSON for write: " + path;
        return false;
    }

    int total_ops = 0, total_init = 0, total_bits = 0, total_valid = 0;
    int max_peak = 0, pk48_cnt = 0;
    for (const auto& r : rows) {
        if (r.valid) ++total_valid;
        total_ops += r.best_ops;
        total_init += r.init_ops;
        total_bits += r.sum_bits;
        if (r.peak_live > max_peak) max_peak = r.peak_live;
        if (r.peak_live == 48) ++pk48_cnt;
    }
    double agg_bop = (total_ops > 0) ? (static_cast<double>(total_bits) / static_cast<double>(total_ops)) : 0.0;

    ofs << std::fixed << std::setprecision(4);
    ofs << "{\n";
    ofs << "  \"mode\": \"" << mode << "\",\n";
    ofs << "  \"num_puzzles\": " << rows.size() << ",\n";
    ofs << "  \"num_valid\": " << total_valid << ",\n";
    ofs << "  \"total_init_ops\": " << total_init << ",\n";
    ofs << "  \"total_best_ops\": " << total_ops << ",\n";
    ofs << "  \"total_delta_ops\": " << (total_init > 0 ? (total_ops - total_init) : 0) << ",\n";
    ofs << "  \"total_bits\": " << total_bits << ",\n";
    ofs << "  \"agg_bits_per_op\": " << agg_bop << ",\n";
    ofs << "  \"max_peak_live\": " << max_peak << ",\n";
    ofs << "  \"pk48_count\": " << pk48_cnt << ",\n";
    ofs << "  \"wall_sec\": " << total_wall_sec << ",\n";
    ofs << "  \"puzzles\": [\n";
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        ofs << "    {"
            << "\"id\":\"" << r.id << "\","
            << "\"valid\":" << (r.valid ? "true" : "false") << ","
            << "\"max_bits\":" << r.max_bits << ","
            << "\"sum_bits\":" << r.sum_bits << ","
            << "\"n_targets\":" << r.n_targets << ","
            << "\"init_ops\":" << r.init_ops << ","
            << "\"init_peak\":" << r.init_peak << ","
            << "\"pre_polish_ops\":" << r.pre_polish_ops << ","
            << "\"best_ops\":" << r.best_ops << ","
            << "\"peak_live\":" << r.peak_live << ","
            << "\"bits_per_op\":" << r.bits_per_op << ","
            << "\"elapsed_sec\":" << r.elapsed_sec << ","
            << "\"passes\":" << r.passes << ","
            << "\"single_tested\":" << r.single_tested << ","
            << "\"single_wins\":" << r.single_wins << ","
            << "\"single_ops_saved\":" << r.single_ops_saved << ","
            << "\"f3_wins\":" << r.f3_wins << ","
            << "\"pair_tested\":" << r.pair_tested << ","
            << "\"pair_wins\":" << r.pair_wins << ","
            << "\"pair_ops_saved\":" << r.pair_ops_saved << ","
            << "\"hub_wins\":" << r.hub_wins << ","
            << "\"peak_decomp_wins\":" << r.peak_decomp_wins << ","
            << "\"neutral_hops\":" << r.neutral_hops << ","
            << "\"bloom_probes\":" << r.bloom_probes << ","
            << "\"bloom_hits\":" << r.bloom_hits << ","
            << "\"f3_verified\":" << r.f3_verified << ","
            << "\"restarts\":" << r.restarts << ","
            << "\"bank_ops\":" << r.bank_ops << ","
            << "\"horner_hits\":" << r.horner_hits << ","
            << "\"f3_hits\":" << r.f3_hits << ","
            << "\"fallback_hits\":" << r.fallback_hits << ","
            << "\"polish_ops_saved\":" << r.polish_ops_saved
            << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    return static_cast<bool>(ofs);
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv;
    std::string out_csv;
    std::string out_json;
    std::string ids_arg;
    std::string mode_arg;
    std::string init_csv;
    double seconds_per_puzzle = 30.0;
    int threads = 4;
    uint64_t seed = 42;
    bool quiet = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (arg == "--puzzles") puzzles_csv = need(arg);
        else if (arg == "--out-csv") out_csv = need(arg);
        else if (arg == "--out-json") out_json = need(arg);
        else if (arg == "--ids") ids_arg = need(arg);
        else if (arg == "--mode") mode_arg = need(arg);
        else if (arg == "--init-csv") init_csv = need(arg);
        else if (arg == "--seconds-per-puzzle") seconds_per_puzzle = std::stod(need(arg));
        else if (arg == "--threads") threads = std::max(1, std::stoi(need(arg)));
        else if (arg == "--seed") seed = std::stoull(need(arg));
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

    if (puzzles_csv.empty() || out_csv.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    if (mode_arg.empty()) {
        mode_arg = init_csv.empty() ? "cold" : "warm";
    }
    if (mode_arg != "warm" && mode_arg != "cold") {
        std::cerr << "Invalid --mode: " << mode_arg << " (expected warm or cold)\n";
        return 2;
    }
    if (mode_arg == "warm" && init_csv.empty()) {
        std::cerr << "--mode warm requires --init-csv\n";
        return 2;
    }

    std::vector<horner_mitm::PuzzleRecord> all_puzzles;
    std::unordered_map<std::string, std::size_t> id_to_idx;
    std::string err;
    if (!horner_mitm::load_puzzles_csv(puzzles_csv, all_puzzles, id_to_idx, err)) {
        std::cerr << err << "\n";
        return 1;
    }

    std::vector<std::size_t> work_indices;
    if (ids_arg.empty()) {
        work_indices.resize(all_puzzles.size());
        for (std::size_t i = 0; i < all_puzzles.size(); ++i) work_indices[i] = i;
    } else {
        auto req_ids = horner_mitm::load_ids_arg(ids_arg);
        for (const auto& pid : req_ids) {
            auto it = id_to_idx.find(pid);
            if (it == id_to_idx.end()) {
                std::cerr << "Unknown puzzle ID: " << pid << "\n";
                return 1;
            }
            work_indices.push_back(it->second);
        }
    }

    std::unordered_map<std::string, std::vector<reg_sched::Instruction>> init_progs;
    if (mode_arg == "warm") {
        if (!horner_mitm::load_programs_csv(init_csv, init_progs, err)) {
            std::cerr << err << "\n";
            return 1;
        }
        for (std::size_t idx : work_indices) {
            const std::string& pid = all_puzzles[idx].id;
            if (init_progs.find(pid) == init_progs.end()) {
                std::cerr << "Missing warm-start program for puzzle: " << pid << "\n";
                return 1;
            }
        }
    }

    const std::size_t n_work = work_indices.size();
    std::vector<std::pair<std::string, std::vector<reg_sched::Instruction>>> out_rows(n_work);
    std::vector<PuzzleTelemetry> telem(n_work);

    const int outer_threads = std::min<int>(threads, std::max<int>(1, static_cast<int>(n_work)));
    const int inner_f3_threads = std::max<int>(1, threads / outer_threads);

    std::mutex print_mtx;
    std::atomic<int> failures{0};
    const auto t_wall0 = std::chrono::steady_clock::now();

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(outer_threads)
#endif
    for (std::size_t wi = 0; wi < n_work; ++wi) {
        const auto& pz = all_puzzles[work_indices[wi]];
        PuzzleTelemetry r;
        r.id = pz.id;
        r.mode = mode_arg;
        r.max_bits = pz.max_target_bits;
        r.sum_bits = pz.sum_target_bits;
        r.n_targets = static_cast<int>(pz.spec.targets.size());

        std::vector<reg_sched::Instruction> best_prog;

        if (mode_arg == "warm") {
            horner_mitm::WarmOptions wopts;
            wopts.time_budget_sec = seconds_per_puzzle;
            wopts.seed = seed;
            wopts.f3_log2_blocks = (outer_threads >= 4) ? 20 : 21;
            wopts.f3_threads = inner_f3_threads;
            wopts.enable_joint_pairs = true;
            wopts.enable_neutral_hops = true;
            wopts.quiet = quiet;

            const auto& init_p = init_progs.at(pz.id);
            auto ws = horner_mitm::run_horner_warm(pz, init_p, wopts);
            r.valid = ws.valid;
            r.init_ops = ws.init_ops;
            r.init_peak = ws.init_peak;
            r.pre_polish_ops = ws.init_ops;
            r.best_ops = ws.best_ops;
            r.peak_live = ws.best_peak;
            r.elapsed_sec = ws.elapsed_sec;
            r.passes = ws.passes;
            r.single_tested = ws.single_tested;
            r.single_wins = ws.single_wins;
            r.single_ops_saved = ws.single_ops_saved;
            r.f3_wins = ws.f3_wins;
            r.pair_tested = ws.pair_tested;
            r.pair_wins = ws.pair_wins;
            r.pair_ops_saved = ws.pair_ops_saved;
            r.hub_wins = ws.hub_wins;
            r.peak_decomp_wins = ws.peak_decomp_wins;
            r.neutral_hops = ws.neutral_hops;
            r.bloom_probes = ws.bloom_probes;
            r.bloom_hits = ws.bloom_hits;
            r.f3_verified = ws.f3_verified;
            r.error = ws.error;
            best_prog = std::move(ws.best_program);
        } else {
            horner_mitm::ColdOptions copts;
            copts.time_budget_sec = seconds_per_puzzle;
            copts.seed = seed;
            copts.f3_log2_blocks = 19;
            copts.f3_threads = inner_f3_threads;
            copts.polish_fraction = 0.35;
            copts.quiet = quiet;

            auto cs = horner_mitm::run_horner_cold(pz, copts);
            r.valid = cs.valid;
            r.pre_polish_ops = cs.pre_polish_ops;
            r.best_ops = cs.best_ops;
            r.peak_live = cs.best_peak;
            r.elapsed_sec = cs.elapsed_sec;
            r.restarts = cs.restarts;
            r.bank_ops = cs.bank_ops;
            r.horner_hits = cs.horner_hits;
            r.f3_hits = cs.f3_hits;
            r.fallback_hits = cs.fallback_hits;
            r.polish_ops_saved = cs.polish_ops_saved;
            r.error = cs.error;
            best_prog = std::move(cs.best_program);
        }

        // Final strict dual verification gate
        auto dv = horner_mitm::strict_verify_program(pz, best_prog);
        if (!dv.valid) {
            r.valid = false;
            r.error = dv.error;
            failures.fetch_add(1);
        } else {
            r.valid = true;
            r.best_ops = dv.length;
            r.peak_live = dv.peak_live_regs;
            r.bits_per_op = (r.best_ops > 0)
                                ? (static_cast<double>(r.sum_bits) / static_cast<double>(r.best_ops))
                                : 0.0;
        }

        out_rows[wi] = std::make_pair(pz.id, std::move(best_prog));
        telem[wi] = r;

        if (!quiet) {
            std::lock_guard<std::mutex> lk(print_mtx);
            if (mode_arg == "warm") {
                std::cout << "[horner_warm] " << r.id
                          << " maxb=" << r.max_bits
                          << " init=" << r.init_ops << "(pk=" << r.init_peak << ")"
                          << " -> best=" << r.best_ops << "(pk=" << r.peak_live << ")"
                          << " delta=" << (r.best_ops - r.init_ops)
                          << " 1w=" << r.single_wins << "(f3=" << r.f3_wins << ")"
                          << " 2w=" << r.pair_wins << "(hub=" << r.hub_wins << ")"
                          << " b/op=" << std::fixed << std::setprecision(2) << r.bits_per_op
                          << " t=" << std::setprecision(1) << r.elapsed_sec << "s"
                          << (r.valid ? " OK" : " FAIL") << "\n"
                          << std::flush;
            } else {
                std::cout << "[horner_cold] " << r.id
                          << " maxb=" << r.max_bits
                          << " pre=" << r.pre_polish_ops
                          << " best=" << r.best_ops << "(pk=" << r.peak_live << ")"
                          << " b/op=" << std::fixed << std::setprecision(2) << r.bits_per_op
                          << " rst=" << r.restarts
                          << " f3=" << r.f3_hits
                          << " pol=-" << r.polish_ops_saved
                          << " t=" << std::setprecision(1) << r.elapsed_sec << "s"
                          << (r.valid ? " OK" : " FAIL") << "\n"
                          << std::flush;
            }
        }
    }

    const double wall_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();

    if (!horner_mitm::write_programs_csv(out_csv, out_rows, err)) {
        std::cerr << err << "\n";
        return 1;
    }

    if (!out_json.empty()) {
        if (!write_telemetry_json(out_json, mode_arg, telem, wall_sec, err)) {
            std::cerr << err << "\n";
            return 1;
        }
    }

    int tot_init = 0, tot_best = 0, tot_bits = 0, pk48 = 0;
    for (const auto& r : telem) {
        tot_init += r.init_ops;
        tot_best += r.best_ops;
        tot_bits += r.sum_bits;
        if (r.peak_live == 48) ++pk48;
    }
    double agg_bop = (tot_best > 0) ? (static_cast<double>(tot_bits) / static_cast<double>(tot_best)) : 0.0;
    std::cout << "[horner_mitm SUMMARY] mode=" << mode_arg
              << " n=" << n_work
              << " failures=" << failures.load()
              << " init=" << tot_init
              << " best=" << tot_best
              << " delta=" << (tot_init > 0 ? (tot_best - tot_init) : 0)
              << " agg_b/op=" << std::fixed << std::setprecision(3) << agg_bop
              << " pk48=" << pk48
              << " wall=" << std::setprecision(1) << wall_sec << "s\n";

    return (failures.load() == 0) ? 0 : 1;
}
