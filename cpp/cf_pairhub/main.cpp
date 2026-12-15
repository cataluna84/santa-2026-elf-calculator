// Clean-Room C++20 CLI for CF-PairHub
// (Continued-Fraction Pairwise & Recursive Shared-Hub Synthesizer & Warm Pair-Rip Optimizer).

#include "arith.hpp"
#include "cf_cold_synth.hpp"
#include "cf_convergents.hpp"
#include "cf_warm_opt.hpp"
#include "fast_cost_oracle.hpp"
#include "ssa_sched.hpp"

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
        << "  --mode <cold|warm>            Solver mode (default: warm if --init-csv else cold)\n"
        << "  --init-csv <csv>              Initial warm programs CSV (required for warm mode)\n"
        << "  --out-json <json>             Detailed per-puzzle telemetry JSON\n"
        << "  --seconds-per-puzzle <float>  Time budget per puzzle in seconds (default: 45.0)\n"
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
    int pre_polish_ops = 0;
    int best_ops = 0;
    int peak_live = 0;
    double bits_per_op = 0.0;
    double elapsed_sec = 0.0;
    // Cold attribution
    int restarts = 0;
    int bank_ops = 0;
    int l1_pairs = 0;
    int l2_meta_pairs = 0;
    int l2_ops_saved = 0;
    int lll3_triples = 0;
    int solos = 0;
    // Warm attribution
    int sweeps = 0;
    int pairs_tested = 0;
    int pair_wins = 0;
    int pair_ops_saved = 0;
    int triples_tested = 0;
    int triple_wins = 0;
    int triple_ops_saved = 0;
    int quads_tested = 0;
    int quad_wins = 0;
    int quad_ops_saved = 0;
    int lateral_hops = 0;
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
            << "\"pre_polish_ops\":" << r.pre_polish_ops << ","
            << "\"best_ops\":" << r.best_ops << ","
            << "\"peak_live\":" << r.peak_live << ","
            << "\"bits_per_op\":" << r.bits_per_op << ","
            << "\"elapsed_sec\":" << r.elapsed_sec << ","
            << "\"restarts\":" << r.restarts << ","
            << "\"bank_ops\":" << r.bank_ops << ","
            << "\"l1_pairs\":" << r.l1_pairs << ","
            << "\"l2_meta_pairs\":" << r.l2_meta_pairs << ","
            << "\"l2_ops_saved\":" << r.l2_ops_saved << ","
            << "\"lll3_triples\":" << r.lll3_triples << ","
            << "\"solos\":" << r.solos << ","
            << "\"sweeps\":" << r.sweeps << ","
            << "\"pairs_tested\":" << r.pairs_tested << ","
            << "\"pair_wins\":" << r.pair_wins << ","
            << "\"pair_ops_saved\":" << r.pair_ops_saved << ","
            << "\"triples_tested\":" << r.triples_tested << ","
            << "\"triple_wins\":" << r.triple_wins << ","
            << "\"triple_ops_saved\":" << r.triple_ops_saved << ","
            << "\"quads_tested\":" << r.quads_tested << ","
            << "\"quad_wins\":" << r.quad_wins << ","
            << "\"quad_ops_saved\":" << r.quad_ops_saved << ","
            << "\"lateral_hops\":" << r.lateral_hops
            << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    return static_cast<bool>(ofs);
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv;
    std::string ids_arg;
    std::string mode;
    std::string init_csv;
    std::string out_csv;
    std::string out_json;
    double seconds_per_puzzle = 45.0;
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
        else if (arg == "--ids") ids_arg = need(arg);
        else if (arg == "--mode") mode = need(arg);
        else if (arg == "--init-csv") init_csv = need(arg);
        else if (arg == "--out-csv") out_csv = need(arg);
        else if (arg == "--out-json") out_json = need(arg);
        else if (arg == "--seconds-per-puzzle") seconds_per_puzzle = std::stod(need(arg));
        else if (arg == "--threads") threads = std::max(1, std::stoi(need(arg)));
        else if (arg == "--seed") seed = std::stoull(need(arg));
        else if (arg == "--quiet") quiet = true;
        else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (puzzles_csv.empty() || out_csv.empty()) {
        std::cerr << "Error: --puzzles and --out-csv are required.\n";
        print_usage(argv[0]);
        return 2;
    }

    if (mode.empty()) {
        mode = init_csv.empty() ? "cold" : "warm";
    }
    if (mode != "cold" && mode != "warm") {
        std::cerr << "Error: --mode must be 'cold' or 'warm'.\n";
        return 2;
    }
    if (mode == "warm" && init_csv.empty()) {
        std::cerr << "Error: --mode warm requires --init-csv.\n";
        return 2;
    }

    std::vector<cf_pairhub::PuzzleRecord> all_puzzles;
    std::unordered_map<std::string, std::size_t> id_to_idx;
    std::string err;
    if (!cf_pairhub::load_puzzles_csv(puzzles_csv, all_puzzles, id_to_idx, err)) {
        std::cerr << "Error: " << err << "\n";
        return 1;
    }

    std::vector<std::size_t> selected;
    if (ids_arg.empty()) {
        selected.resize(all_puzzles.size());
        for (std::size_t i = 0; i < all_puzzles.size(); ++i) selected[i] = i;
    } else {
        auto ids = cf_pairhub::load_ids_arg(ids_arg);
        for (const auto& pid : ids) {
            auto it = id_to_idx.find(pid);
            if (it == id_to_idx.end()) {
                std::cerr << "Error: puzzle ID not found: " << pid << "\n";
                return 1;
            }
            selected.push_back(it->second);
        }
    }

    std::unordered_map<std::string, std::vector<reg_sched::Instruction>> init_progs;
    if (!init_csv.empty()) {
        if (!cf_pairhub::load_programs_csv(init_csv, init_progs, err)) {
            std::cerr << "Error: " << err << "\n";
            return 1;
        }
    }

    const std::size_t n_sel = selected.size();
    std::vector<std::pair<std::string, std::vector<reg_sched::Instruction>>> out_rows(n_sel);
    std::vector<PuzzleTelemetry> telems(n_sel);
    std::atomic<int> failures{0};
    std::mutex io_mtx;

    auto t_start = std::chrono::steady_clock::now();

#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif

    // Parallelize across selected puzzles (dynamic scheduling for load balance across bit bands)
    #pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t si = 0; si < n_sel; ++si) {
        const auto& pz = all_puzzles[selected[si]];
        PuzzleTelemetry tm;
        tm.id = pz.id;
        tm.mode = mode;
        tm.max_bits = pz.max_target_bits;
        tm.sum_bits = pz.sum_target_bits;
        tm.n_targets = static_cast<int>(pz.spec.targets.size());

        uint64_t p_seed = seed + static_cast<uint64_t>(si) * 10007ULL;
        cf_pairhub::SchedOutcome res;

        if (mode == "cold") {
            cf_pairhub::ColdSynthStats cs;
            res = cf_pairhub::cf_cold_synthesize(pz, seconds_per_puzzle, p_seed, cs);
            tm.pre_polish_ops = cs.pre_self_polish_ops;
            tm.restarts = cs.restarts;
            tm.bank_ops = cs.best_bank_ops;
            tm.l1_pairs = cs.l1_pairs;
            tm.l2_meta_pairs = cs.l2_meta_pairs;
            tm.l2_ops_saved = cs.l2_ops_saved;
            tm.lll3_triples = cs.lll3_triples;
            tm.solos = cs.solos;
            tm.elapsed_sec = cs.elapsed_sec;
        } else {
            auto it = init_progs.find(pz.id);
            if (it == init_progs.end()) {
                res.valid = false;
                res.error = "Missing puzzle in --init-csv: " + pz.id;
            } else {
                cf_pairhub::WarmOptStats ws;
                res = cf_pairhub::cf_warm_optimize(pz, it->second, seconds_per_puzzle, p_seed, ws);
                tm.init_ops = ws.init_ops;
                tm.sweeps = ws.sweeps;
                tm.pairs_tested = ws.pairs_tested;
                tm.pair_wins = ws.pair_wins;
                tm.pair_ops_saved = ws.pair_ops_saved;
                tm.triples_tested = ws.triples_tested;
                tm.triple_wins = ws.triple_wins;
                tm.triple_ops_saved = ws.triple_ops_saved;
                tm.quads_tested = ws.quads_tested;
                tm.quad_wins = ws.quad_wins;
                tm.quad_ops_saved = ws.quad_ops_saved;
                tm.lateral_hops = ws.lateral_hops;
                tm.elapsed_sec = ws.elapsed_sec;
            }
        }

        if (!res.valid) {
            ++failures;
            tm.valid = false;
            tm.error = res.error;
        } else {
            tm.valid = true;
            tm.best_ops = res.length;
            tm.peak_live = res.peak_live_regs;
            tm.bits_per_op = (res.length > 0)
                                 ? (static_cast<double>(pz.sum_target_bits) / static_cast<double>(res.length))
                                 : 0.0;
            out_rows[si] = {pz.id, std::move(res.program)};
        }
        telems[si] = tm;

        if (!quiet) {
            std::lock_guard<std::mutex> lk(io_mtx);
            if (mode == "cold") {
                std::cout << "[cf_cold] " << tm.id
                          << " mb=" << tm.max_bits
                          << " ops=" << tm.best_ops
                          << " (pre=" << tm.pre_polish_ops << ")"
                          << " pk=" << tm.peak_live
                          << " b/op=" << std::fixed << std::setprecision(3) << tm.bits_per_op
                          << " rst=" << tm.restarts
                          << " bank=" << tm.bank_ops
                          << " L1=" << tm.l1_pairs
                          << " L2=" << tm.l2_meta_pairs << "(-" << tm.l2_ops_saved << ")"
                          << " LLL3=" << tm.lll3_triples
                          << " t=" << std::setprecision(1) << tm.elapsed_sec << "s"
                          << (tm.valid ? " OK" : (" FAIL: " + tm.error)) << "\n"
                          << std::flush;
            } else {
                std::cout << "[cf_warm] " << tm.id
                          << " mb=" << tm.max_bits
                          << " init=" << tm.init_ops
                          << " best=" << tm.best_ops
                          << " delta=" << (tm.best_ops - tm.init_ops)
                          << " pk=" << tm.peak_live
                          << " b/op=" << std::fixed << std::setprecision(3) << tm.bits_per_op
                          << " sw=" << tm.sweeps
                          << " pw=" << tm.pair_wins << "(-" << tm.pair_ops_saved << ")"
                          << " tw=" << tm.triple_wins << "(-" << tm.triple_ops_saved << ")"
                          << " qw=" << tm.quad_wins << "(-" << tm.quad_ops_saved << ")"
                          << " t=" << std::setprecision(1) << tm.elapsed_sec << "s"
                          << (tm.valid ? " OK" : (" FAIL: " + tm.error)) << "\n"
                          << std::flush;
            }
        }
    }

    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    if (failures.load() > 0) {
        std::cerr << "ERROR: " << failures.load() << " puzzle(s) failed verification!\n";
        return 1;
    }

    if (!cf_pairhub::write_programs_csv(out_csv, out_rows, err)) {
        std::cerr << "Error writing CSV: " << err << "\n";
        return 1;
    }

    if (!out_json.empty()) {
        if (!write_telemetry_json(out_json, mode, telems, wall_sec, err)) {
            std::cerr << "Error writing JSON: " << err << "\n";
            return 1;
        }
    }

    int sum_ops = 0, sum_init = 0, sum_bits = 0;
    for (const auto& t : telems) {
        sum_ops += t.best_ops;
        sum_init += t.init_ops;
        sum_bits += t.sum_bits;
    }
    if (!quiet) {
        std::cout << "[DONE " << mode << "] n=" << n_sel
                  << " total_ops=" << sum_ops
                  << (mode == "warm" ? (" delta=" + std::to_string(sum_ops - sum_init)) : "")
                  << " b/op=" << std::fixed << std::setprecision(3)
                  << (sum_ops > 0 ? static_cast<double>(sum_bits) / static_cast<double>(sum_ops) : 0.0)
                  << " wall=" << std::setprecision(1) << wall_sec << "s\n";
    }
    return 0;
}
