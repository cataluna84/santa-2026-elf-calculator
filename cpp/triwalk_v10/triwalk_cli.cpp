// Clean-Room C++20 Value-Graph Triwalk Annealing + Cone-LNS + Joint-Hub CLI.

#include "engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static void print_usage(const char* argv0) {
    std::cerr
        << "Usage: " << argv0 << " [options]\n"
        << "Required:\n"
        << "  --puzzles <csv[,csv2,...]>    Puzzle CSV path(s) (e.g. data/puzzles.csv,data/practice_puzzles.csv)\n"
        << "Optional I/O:\n"
        << "  --init <path>                 Initial programs CSV, dir of JSONs, or JSON mapping\n"
        << "  --pool-csvs <p1[,p2,...]>     Extra parent CSVs/dirs for Move 11 memetic crossover\n"
        << "  --ids <path|list>             Filter IDs via dev40.json, text file, or comma list\n"
        << "  --out-dir <dir>               Output directory for per-puzzle JSONs + summary\n"
        << "  --out-csv <csv>               Output submission CSV (id,program)\n"
        << "  --save-lineages <dir>         Save improving value-set lineages as JSONL\n"
        << "Search & Parallelism:\n"
        << "  --seconds-per-puzzle <float>  Time budget per puzzle in seconds (default: 5.0)\n"
        << "  --threads <N>                 OpenMP worker threads (default: 1)\n"
        << "  --islands <K>                 Islands per puzzle (default: auto)\n"
        << "  --seed <uint64>               Base RNG seed (default: 42)\n"
        << "Ablation & Tuning Flags:\n"
        << "  --max-destroy <1|2|3>         Max targets destroyed in Cone-LNS (default: 3)\n"
        << "  --no-lateral                  Disable lateral basin hopping & SA uphill moves\n"
        << "  --no-hub-swap                 Disable Move 3 joint shared-hub swaps\n"
        << "  --no-helper-drop              Disable Move 4 direct helper-drop cascade repair\n"
        << "  --no-d2-mitm                  Disable deep filtered-D2 & quotient-nudge MITM\n"
        << "  --no-splice                   Disable order-preserving linear-scan splice rescue\n"
        << "  --no-soft-reg                 Disable 49-50 register soft-penalty exploration\n"
        << "  --no-multi-island             Disable mixed strict/soft/cold multi-island schedule\n"
        << "  --no-cold-island              Disable multi-scale cold-start island\n"
        << "  --no-shifted-factor           Disable Move 5 full-DAG shifted Pollard-Rho collapse\n"
        << "  --no-peak-shed                Disable Move 6 peak-shedding / rematerialization\n"
        << "  --no-rr2                      Disable Move 7 2-target joint R&R-2\n"
        << "  --no-cross-merge              Disable Move 8 cross-cone private intermediate merging\n"
        << "  --no-ils                      Disable diversity-gated neutral walk & bounded ILS kicks\n"
        << "  --no-rrk                      Disable Move 9 K=3..4 target joint R&R-K\n"
        << "  --no-hub-insert               Disable Move 10 brand-new shared-hub insertion\n"
        << "  --no-memetic                  Disable Move 11 multi-parent memetic DAG crossover\n"
        << "  --no-d2-local                 Disable Move 12 compact D2_local witness hash\n"
        << "  --no-peak48-decomp            Disable Move 12 peak-48 decompression tie-breaking\n"
        << "  --no-backbone-rrk             Disable Move 13 deep K=4..6 shared-backbone R&R\n"
        << "  --no-mitm3                    Disable Move 14 mid-tree Off1xOff1 exact-div & bilinear MITM\n"
        << "  --no-internal-lll             Disable Move 15 internal-node algebraic & 2D/3D LLL hub rewiring\n"
        << "  --no-midtree-rr               Disable Move 16 multi-node mid-tree dominator sub-DAG R&R\n"
        << "  --no-exact-d2                 Disable Move 17 implicit exact-D2 full-DAG bilinear & cone collapse\n"
        << "  --no-v8-d2                    Disable Triwalk v8 exact-D2 extensions (17B-rev, Move 18 CF, 17D shifted)\n"
        << "  --no-move18                   Disable Move 18 2-target CF Exact-D2 rebuild\n"
        << "  --no-17d                      Disable Move 17D shifted Exact-D2 rebuild\n"
        << "  --no-17e                      Disable Move 17E exact-division target scaling inside Exact-D2\n"
        << "  --no-17f                      Disable Move 17F full-DAG 6-op D1 * D2 +- D1 search\n"
        << "  --no-move19                   Disable Move 19 soft-reg-cap (<=52) re-scheduler & rematerializer rescue\n"
        << "  --no-v9                       Disable all Triwalk v9 upgrades (17E, 17F, Move 19; soft_reg_cap=50)\n"
        << "  --no-gen-memetic              Disable Triwalk v10 generational multi-island memetic + Tabu-Hub diverger\n"
        << "  --no-17g                      Disable Triwalk v10 Move 17G (17E-S1 + 17F-Wide & internal rc>=2 hubs)\n"
        << "  --no-pair-collapse            Disable Triwalk v10 Move 20 joint 2-helper pair-collapse (2->0 / 2->1)\n"
        << "  --no-v10                      Disable all Triwalk v10 upgrades (gen-memetic, 17G, pair-collapse)\n"
        << "  --soft-reg-cap <int>          Max soft-penalty registers (default: 52)\n"
        << "  --seed-only                   Emit initial seed + quench only (skip search)\n"
        << "  --cold-seed-only              Emit multi-scale cold-start seed only (skip search)\n"
        << "  --quiet                       Suppress per-puzzle progress lines\n"
        << "  --verbose                     Extra diagnostics\n";
}

int main(int argc, char** argv) {
    std::string puzzles_arg;
    std::string init_path;
    std::string pool_csvs_arg;
    std::string ids_arg;
    std::string out_dir;
    std::string out_csv;
    triwalk::EngineConfig cfg;
    int threads = 1;
    int explicit_islands = 0;
    bool quiet = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return std::string(argv[++i]);
        };

        if (arg == "--puzzles") puzzles_arg = need_val(arg);
        else if (arg == "--init") init_path = need_val(arg);
        else if (arg == "--pool-csvs") pool_csvs_arg = need_val(arg);
        else if (arg == "--ids") ids_arg = need_val(arg);
        else if (arg == "--out-dir") out_dir = need_val(arg);
        else if (arg == "--out-csv") out_csv = need_val(arg);
        else if (arg == "--save-lineages") cfg.save_lineages_dir = need_val(arg);
        else if (arg == "--seconds-per-puzzle") cfg.seconds_per_puzzle = std::stod(need_val(arg));
        else if (arg == "--threads") threads = std::max(1, std::stoi(need_val(arg)));
        else if (arg == "--islands") explicit_islands = std::max(1, std::stoi(need_val(arg)));
        else if (arg == "--seed") cfg.seed = std::stoull(need_val(arg));
        else if (arg == "--max-destroy") cfg.max_destroy = std::clamp(std::stoi(need_val(arg)), 1, 4);
        else if (arg == "--no-lateral") cfg.enable_lateral = false;
        else if (arg == "--no-hub-swap") cfg.enable_hub_swap = false;
        else if (arg == "--no-helper-drop") cfg.enable_helper_drop = false;
        else if (arg == "--no-d2-mitm") cfg.enable_d2_mitm = false;
        else if (arg == "--no-splice") cfg.enable_splice = false;
        else if (arg == "--no-soft-reg") cfg.enable_soft_reg = false;
        else if (arg == "--no-multi-island") cfg.enable_multi_island = false;
        else if (arg == "--no-cold-island") cfg.enable_cold_island = false;
        else if (arg == "--no-shifted-factor") cfg.enable_shifted_factor = false;
        else if (arg == "--no-peak-shed") cfg.enable_peak_shed = false;
        else if (arg == "--no-rr2") cfg.enable_rr2 = false;
        else if (arg == "--no-cross-merge") cfg.enable_cross_merge = false;
        else if (arg == "--no-ils") cfg.enable_ils = false;
        else if (arg == "--no-rrk") cfg.enable_rrk = false;
        else if (arg == "--no-hub-insert") cfg.enable_hub_insert = false;
        else if (arg == "--no-memetic") cfg.enable_memetic = false;
        else if (arg == "--no-d2-local") cfg.enable_d2_local = false;
        else if (arg == "--no-peak48-decomp") cfg.enable_peak48_decomp = false;
        else if (arg == "--no-backbone-rrk") cfg.enable_backbone_rrk = false;
        else if (arg == "--no-mitm3") cfg.enable_mitm3 = false;
        else if (arg == "--no-internal-lll") cfg.enable_internal_lll = false;
        else if (arg == "--no-midtree-rr") cfg.enable_midtree_rr = false;
        else if (arg == "--no-exact-d2") cfg.enable_exact_d2 = false;
        else if (arg == "--no-v8-d2") cfg.enable_v8_d2 = false;
        else if (arg == "--no-move18") cfg.enable_move18 = false;
        else if (arg == "--no-17d") cfg.enable_17d = false;
        else if (arg == "--no-17e") cfg.enable_17e = false;
        else if (arg == "--no-17f") cfg.enable_17f = false;
        else if (arg == "--no-move19") cfg.enable_move19 = false;
        else if (arg == "--no-v9") {
            cfg.enable_17e = false;
            cfg.enable_17f = false;
            cfg.enable_move19 = false;
            cfg.soft_reg_cap = 50;
        }
        else if (arg == "--no-gen-memetic") cfg.enable_gen_memetic = false;
        else if (arg == "--no-17g") cfg.enable_17g = false;
        else if (arg == "--no-pair-collapse") cfg.enable_pair_collapse = false;
        else if (arg == "--no-v10") {
            cfg.enable_gen_memetic = false;
            cfg.enable_17g = false;
            cfg.enable_pair_collapse = false;
        }
        else if (arg == "--soft-reg-cap") cfg.soft_reg_cap = std::clamp(std::stoi(need_val(arg)), 48, 54);
        else if (arg == "--seed-only") cfg.seed_only = true;
        else if (arg == "--cold-seed-only") cfg.cold_seed_only = true;
        else if (arg == "--quiet") quiet = true;
        else if (arg == "--verbose") cfg.verbose = true;
        else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (puzzles_arg.empty()) {
        std::cerr << "Error: --puzzles is required.\n";
        print_usage(argv[0]);
        return 2;
    }

    // Load all puzzle CSVs specified (comma-separated)
    std::vector<triwalk::PuzzleRecord> all_puzzles;
    std::unordered_map<std::string, std::size_t> id_to_idx;
    std::string err;

    auto csv_paths = triwalk::split_comma_list(puzzles_arg);
    for (const auto& cp : csv_paths) {
        if (!triwalk::load_puzzles_csv(cp, all_puzzles, id_to_idx, err)) {
            std::cerr << "Error: " << err << "\n";
            return 1;
        }
    }

    // Load optional ID filter (and auto-discover sibling practice_puzzles.csv if dev40 needs practice_*)
    std::vector<std::string> filter_ids;
    std::unordered_map<std::string, std::string> family_hints;
    if (!ids_arg.empty()) {
        if (!triwalk::load_id_filter(ids_arg, filter_ids, family_hints, err)) {
            std::cerr << "Error: " << err << "\n";
            return 1;
        }
        // Check if any requested practice_* ID is missing and sibling practice_puzzles.csv exists
        bool need_practice = false;
        for (const auto& fid : filter_ids) {
            if (!id_to_idx.count(fid) && fid.rfind("practice_", 0) == 0) {
                need_practice = true;
                break;
            }
        }
        if (need_practice && !csv_paths.empty()) {
            namespace fs = std::filesystem;
            fs::path sib = fs::path(csv_paths[0]).parent_path() / "practice_puzzles.csv";
            if (fs::exists(sib)) {
                triwalk::load_puzzles_csv(sib.string(), all_puzzles, id_to_idx, err);
            }
        }
    }

    std::vector<triwalk::PuzzleRecord> work_puzzles;
    if (filter_ids.empty()) {
        work_puzzles = std::move(all_puzzles);
    } else {
        work_puzzles.reserve(filter_ids.size());
        for (const auto& fid : filter_ids) {
            auto it = id_to_idx.find(fid);
            if (it == id_to_idx.end()) {
                std::cerr << "Error: requested puzzle ID not found in puzzles CSV: " << fid << "\n";
                return 1;
            }
            triwalk::PuzzleRecord rec = all_puzzles[it->second];
            if (rec.family.empty()) {
                auto fit = family_hints.find(fid);
                if (fit != family_hints.end()) rec.family = fit->second;
            }
            work_puzzles.push_back(std::move(rec));
        }
    }

    // Load optional --init programs (supports comma-separated CSVs / dirs / JSONs!)
    std::unordered_map<std::string, std::vector<reg_sched::Instruction>> init_progs;
    if (!init_path.empty()) {
        for (const auto& ipath : triwalk::split_comma_list(init_path)) {
            std::unordered_map<std::string, std::vector<reg_sched::Instruction>> part;
            if (!triwalk::load_init_programs(ipath, part, err)) {
                std::cerr << "Error: " << err << "\n";
                return 1;
            }
            for (auto& [k, v] : part) {
                if (!init_progs.count(k)) init_progs.emplace(k, std::move(v));
            }
        }
    }

    // Load optional --pool-csvs parent programs for Move 11 multi-parent memetic crossover
    std::unordered_map<std::string, std::vector<std::vector<reg_sched::Instruction>>> pool_progs;
    std::size_t pool_entries_loaded = 0;
    if (!pool_csvs_arg.empty()) {
        for (const auto& ppath : triwalk::split_comma_list(pool_csvs_arg)) {
            std::unordered_map<std::string, std::vector<reg_sched::Instruction>> part;
            if (!triwalk::load_init_programs(ppath, part, err)) {
                std::cerr << "Error loading --pool-csvs: " << err << "\n";
                return 1;
            }
            for (auto& [k, v] : part) {
                pool_progs[k].push_back(std::move(v));
                ++pool_entries_loaded;
            }
        }
    }

    const int N = static_cast<int>(work_puzzles.size());
    if (N == 0) {
        std::cerr << "No puzzles to solve.\n";
        return 1;
    }

    // Decide puzzle-level vs island-level parallelism (strictly outer * islands <= threads)
    if (explicit_islands > 0) {
        cfg.islands_per_puzzle = std::min(explicit_islands, threads);
    } else if (N < threads) {
        cfg.islands_per_puzzle = std::max(1, threads / N);
    } else {
        cfg.islands_per_puzzle = 1;
    }
    int outer_threads = std::max(1, std::min(N, threads / cfg.islands_per_puzzle));

    if (!quiet) {
        std::cout << "[triwalk] puzzles=" << N
                  << " sec/puzzle=" << cfg.seconds_per_puzzle
                  << " threads=" << threads
                  << " (outer=" << outer_threads << ", islands=" << cfg.islands_per_puzzle << ")"
                  << " seed=" << cfg.seed
                  << " max_destroy=" << cfg.max_destroy
                  << " lateral=" << (cfg.enable_lateral ? 1 : 0)
                  << " hub_swap=" << (cfg.enable_hub_swap ? 1 : 0)
                  << " sfactor=" << (cfg.enable_shifted_factor ? 1 : 0)
                  << " pshed=" << (cfg.enable_peak_shed ? 1 : 0)
                  << " rr2=" << (cfg.enable_rr2 ? 1 : 0)
                  << " cmerge=" << (cfg.enable_cross_merge ? 1 : 0)
                  << " ils=" << (cfg.enable_ils ? 1 : 0)
                  << " rrk=" << (cfg.enable_rrk ? 1 : 0)
                  << " hins=" << (cfg.enable_hub_insert ? 1 : 0)
                  << " mem=" << (cfg.enable_memetic ? 1 : 0)
                  << " d2l=" << (cfg.enable_d2_local ? 1 : 0)
                  << " pk48d=" << (cfg.enable_peak48_decomp ? 1 : 0)
                  << " bbrr=" << (cfg.enable_backbone_rrk ? 1 : 0)
                  << " mitm3=" << (cfg.enable_mitm3 ? 1 : 0)
                  << " illl=" << (cfg.enable_internal_lll ? 1 : 0)
                  << " mtrr=" << (cfg.enable_midtree_rr ? 1 : 0)
                  << " ed2=" << (cfg.enable_exact_d2 ? 1 : 0)
                  << " v8d2=" << (cfg.enable_v8_d2 ? 1 : 0)
                  << " m18=" << (cfg.enable_move18 ? 1 : 0)
                  << " 17d=" << (cfg.enable_17d ? 1 : 0)
                  << " 17e=" << (cfg.enable_17e ? 1 : 0)
                  << " 17f=" << (cfg.enable_17f ? 1 : 0)
                  << " m19=" << (cfg.enable_move19 ? 1 : 0)
                  << " gmem=" << (cfg.enable_gen_memetic ? 1 : 0)
                  << " 17g=" << (cfg.enable_17g ? 1 : 0)
                  << " m20=" << (cfg.enable_pair_collapse ? 1 : 0)
                  << " soft_reg=" << (cfg.enable_soft_reg ? cfg.soft_reg_cap : 48)
                  << " init_loaded=" << init_progs.size()
                  << " pool_loaded=" << pool_entries_loaded
                  << (cfg.seed_only ? " [SEED-ONLY]" : "")
                  << "\n" << std::flush;
    }

    auto wall_t0 = std::chrono::steady_clock::now();
    std::vector<triwalk::SolveOutcome> outcomes(static_cast<std::size_t>(N));
    std::atomic<int> done_count{0};

#ifdef _OPENMP
    omp_set_max_active_levels(cfg.islands_per_puzzle > 1 ? 2 : 1);
#pragma omp parallel for schedule(dynamic, 1) num_threads(outer_threads)
#endif
    for (int i = 0; i < N; ++i) {
        const auto& pz = work_puzzles[static_cast<std::size_t>(i)];
        const std::vector<reg_sched::Instruction>* ip = nullptr;
        auto it = init_progs.find(pz.id);
        if (it != init_progs.end()) ip = &it->second;

        // Deterministic per-puzzle seed derived from cfg.seed and puzzle ID hash
        uint64_t id_hash = 0xcbf29ce484222325ULL;
        for (unsigned char c : pz.id) {
            id_hash ^= c;
            id_hash *= 0x100000001b3ULL;
        }
        uint64_t pseed = triwalk::splitmix64(cfg.seed ^ id_hash);

        const std::vector<std::vector<reg_sched::Instruction>>* pp = nullptr;
        auto pit = pool_progs.find(pz.id);
        if (pit != pool_progs.end()) pp = &pit->second;
        triwalk::SolveOutcome res = triwalk::solve_puzzle(pz, ip, cfg, pseed, pp);

        // Write per-puzzle JSON immediately if --out-dir is given
        if (!out_dir.empty() && res.stats.valid) {
            namespace fs = std::filesystem;
            std::string jpath = (fs::path(out_dir) / (pz.id + ".json")).string();
            triwalk::write_puzzle_json_file(
                jpath, pz.id, res.best_program, res.verify,
                res.stats.init_length, res.stats.elapsed_sec, res.stats.total_moves);
        }

        int finished = ++done_count;
        if (!quiet) {
#ifdef _OPENMP
#pragma omp critical
#endif
            {
                double ops_t = res.stats.n_targets > 0
                                   ? static_cast<double>(res.stats.best_length) / res.stats.n_targets
                                   : 0.0;
                double mps = res.stats.elapsed_sec > 1e-6
                                 ? static_cast<double>(res.stats.total_moves) / res.stats.elapsed_sec
                                 : 0.0;
                std::cout << "[" << std::setw(4) << finished << "/" << N << "] "
                          << std::left << std::setw(14) << pz.id << std::right
                          << " fam=" << std::setw(14) << (pz.family.empty() ? "unknown" : pz.family)
                          << " T=" << std::setw(2) << res.stats.n_targets
                          << " init=" << std::setw(4) << res.stats.init_length
                          << " -> best=" << std::setw(4) << res.stats.best_length
                          << " (delta=" << std::setw(4) << (res.stats.best_length - res.stats.init_length) << ")"
                          << " ops/T=" << std::fixed << std::setprecision(2) << ops_t
                          << " peak=" << std::setw(2) << res.stats.best_peak
                          << " moves=" << std::setw(5) << res.stats.total_moves
                          << " (" << std::setprecision(0) << mps << "/s)"
                          << " t=" << std::setprecision(2) << res.stats.elapsed_sec << "s"
                          << (res.stats.valid ? " OK" : (" FAIL:" + res.stats.error))
                          << "\n" << std::flush;
            }
        }
        outcomes[static_cast<std::size_t>(i)] = std::move(res);
    }

    double wall_sec = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - wall_t0).count();

    // Aggregate summary & write CSV/summary
    int valid_cnt = 0;
    int64_t total_init = 0;
    int64_t total_best = 0;
    int64_t total_targets = 0;
    uint64_t total_moves = 0;
    double total_cpu_sec = 0.0;
    int max_peak = 0;
    int peak48_cnt = 0;
    uint64_t tot_cone_imp = 0, tot_lat_imp = 0, tot_hub_imp = 0, tot_hdrop_imp = 0, tot_swp_imp = 0;
    uint64_t tot_sf_tries = 0, tot_sf_imp = 0;
    uint64_t tot_ps_tries = 0, tot_ps_imp = 0, tot_ps_drops = 0;
    uint64_t tot_rr2_tries = 0, tot_rr2_imp = 0;
    uint64_t tot_cm_tries = 0, tot_cm_acc = 0, tot_cm_imp = 0;
    uint64_t tot_ils_kicks = 0, tot_ils_acc = 0, tot_ils_imp = 0, tot_neutral_acc = 0;
    uint64_t tot_rrk_tries = 0, tot_rrk_acc = 0, tot_rrk_imp = 0;
    uint64_t tot_hi_tries = 0, tot_hi_acc = 0, tot_hi_imp = 0;
    uint64_t tot_mem_off = 0, tot_mem_acc = 0, tot_mem_imp = 0, tot_mem_won = 0;
    uint64_t tot_pk48_dec = 0;
    uint64_t tot_bb_tries = 0, tot_bb_acc = 0, tot_bb_imp = 0;
    uint64_t tot_m3_tries = 0, tot_m3_acc = 0, tot_m3_imp = 0;
    uint64_t tot_il_tries = 0, tot_il_acc = 0, tot_il_imp = 0;
    uint64_t tot_mr_tries = 0, tot_mr_acc = 0, tot_mr_imp = 0;
    uint64_t tot_ed2_tries = 0, tot_ed2_h17a = 0, tot_ed2_h17b = 0, tot_ed2_h17b_rev = 0, tot_ed2_h17c = 0, tot_ed2_h17d = 0, tot_ed2_h17e = 0, tot_ed2_h17f = 0;
    uint64_t tot_ed2_acc = 0, tot_ed2_imp = 0, tot_ed2_acc_17br = 0, tot_ed2_imp_17br = 0, tot_ed2_acc_17d = 0, tot_ed2_imp_17d = 0;
    uint64_t tot_ed2_acc_17e = 0, tot_ed2_imp_17e = 0, tot_ed2_acc_17f = 0, tot_ed2_imp_17f = 0;
    uint64_t tot_m18_tries = 0, tot_m18_pairs = 0, tot_m18_hits = 0, tot_m18_acc = 0, tot_m18_imp = 0;
    uint64_t tot_soft_acc = 0, tot_splice = 0, tot_rescues = 0, tot_cold_won = 0;
    uint64_t tot_m19_tries = 0, tot_m19_sched = 0, tot_m19_remat = 0;
    uint64_t tot_ed2_h17es1 = 0, tot_ed2_acc_17es1 = 0, tot_ed2_imp_17es1 = 0, tot_ed2_sav_17es1 = 0;
    uint64_t tot_ed2_h17fw = 0, tot_ed2_acc_17fw = 0, tot_ed2_imp_17fw = 0, tot_ed2_sav_17fw = 0;
    uint64_t tot_pc_tries = 0, tot_pc_pairs = 0, tot_pc_h20 = 0, tot_pc_h21 = 0, tot_pc_acc = 0, tot_pc_imp = 0, tot_pc_sav = 0;
    uint64_t tot_gmem_rnd = 0, tot_gmem_off = 0, tot_gmem_acc = 0, tot_gmem_imp = 0, tot_gmem_sav = 0, tot_gmem_won = 0;
    uint64_t tot_th_tries = 0, tot_th_acc = 0, tot_th_imp = 0, tot_th_sav = 0;

    struct FamAgg {
        int puzzles = 0;
        int64_t targets = 0;
        int64_t init_ops = 0;
        int64_t best_ops = 0;
    };
    std::map<std::string, FamAgg> by_fam;

    std::vector<std::pair<std::string, std::vector<reg_sched::Instruction>>> csv_rows;
    csv_rows.reserve(static_cast<std::size_t>(N));

    for (int i = 0; i < N; ++i) {
        const auto& oc = outcomes[static_cast<std::size_t>(i)];
        const auto& st = oc.stats;
        if (st.valid) ++valid_cnt;
        total_init += st.init_length;
        total_best += st.best_length;
        total_targets += st.n_targets;
        total_moves += st.total_moves;
        total_cpu_sec += st.elapsed_sec * static_cast<double>(cfg.islands_per_puzzle);
        if (st.best_peak > max_peak) max_peak = st.best_peak;
        if (st.best_peak >= 48) ++peak48_cnt;
        tot_cone_imp += st.cone_improves;
        tot_lat_imp += st.lateral_improves;
        tot_hub_imp += st.hub_improves;
        tot_hdrop_imp += st.hdrop_improves;
        tot_sf_tries += st.sfactor_tries;
        tot_sf_imp += st.sfactor_improves;
        tot_ps_tries += st.peak_shed_tries;
        tot_ps_imp += st.peak_shed_improves;
        tot_ps_drops += st.peak_shed_drops;
        tot_rr2_tries += st.rr2_tries;
        tot_rr2_imp += st.rr2_improves;
        tot_cm_tries += st.cross_merge_tries;
        tot_cm_acc += st.cross_merge_accepts;
        tot_cm_imp += st.cross_merge_improves;
        tot_ils_kicks += st.ils_kicks;
        tot_ils_acc += st.ils_accepts;
        tot_ils_imp += st.ils_improves;
        tot_neutral_acc += st.neutral_accepts;
        tot_rrk_tries += st.rrk_tries;
        tot_rrk_acc += st.rrk_accepts;
        tot_rrk_imp += st.rrk_improves;
        tot_hi_tries += st.hub_insert_tries;
        tot_hi_acc += st.hub_insert_accepts;
        tot_hi_imp += st.hub_insert_improves;
        tot_mem_off += st.memetic_offspring;
        tot_mem_acc += st.memetic_accepts;
        tot_mem_imp += st.memetic_improves;
        if (st.memetic_won) ++tot_mem_won;
        tot_pk48_dec += st.peak48_decomp_accepts;
        tot_bb_tries += st.backbone_rrk_tries;
        tot_bb_acc += st.backbone_rrk_accepts;
        tot_bb_imp += st.backbone_rrk_improves;
        tot_m3_tries += st.mitm3_tries;
        tot_m3_acc += st.mitm3_accepts;
        tot_m3_imp += st.mitm3_improves;
        tot_il_tries += st.illl_tries;
        tot_il_acc += st.illl_accepts;
        tot_il_imp += st.illl_improves;
        tot_mr_tries += st.mtrr_tries;
        tot_mr_acc += st.mtrr_accepts;
        tot_mr_imp += st.mtrr_improves;
        tot_ed2_tries += st.exact_d2_tries;
        tot_ed2_h17a += st.exact_d2_hits_17a;
        tot_ed2_h17b += st.exact_d2_hits_17b;
        tot_ed2_h17b_rev += st.exact_d2_hits_17b_rev;
        tot_ed2_h17c += st.exact_d2_hits_17c;
        tot_ed2_h17d += st.exact_d2_hits_17d;
        tot_ed2_h17e += st.exact_d2_hits_17e;
        tot_ed2_h17f += st.exact_d2_hits_17f;
        tot_ed2_acc += st.exact_d2_accepts;
        tot_ed2_imp += st.exact_d2_improves;
        tot_ed2_acc_17br += st.exact_d2_accepts_17b_rev;
        tot_ed2_imp_17br += st.exact_d2_improves_17b_rev;
        tot_ed2_acc_17d += st.exact_d2_accepts_17d;
        tot_ed2_imp_17d += st.exact_d2_improves_17d;
        tot_ed2_acc_17e += st.exact_d2_accepts_17e;
        tot_ed2_imp_17e += st.exact_d2_improves_17e;
        tot_ed2_acc_17f += st.exact_d2_accepts_17f;
        tot_ed2_imp_17f += st.exact_d2_improves_17f;
        tot_m18_tries += st.move18_tries;
        tot_m18_pairs += st.move18_cf_pairs;
        tot_m18_hits += st.move18_hits;
        tot_m18_acc += st.move18_accepts;
        tot_m18_imp += st.move18_improves;
        tot_swp_imp += st.sweep_improves;
        tot_soft_acc += st.soft_reg_accepts;
        tot_splice += st.splice_saves;
        tot_rescues += st.thorough_rescues;
        tot_m19_tries += st.soft_cap_rescue_tries;
        tot_m19_sched += st.soft_cap_rescued_sched;
        tot_m19_remat += st.soft_cap_rescued_remat;
        tot_ed2_h17es1 += st.exact_d2_hits_17e_s1;
        tot_ed2_acc_17es1 += st.exact_d2_accepts_17e_s1;
        tot_ed2_imp_17es1 += st.exact_d2_improves_17e_s1;
        tot_ed2_sav_17es1 += st.exact_d2_saved_ops_17e_s1;
        tot_ed2_h17fw += st.exact_d2_hits_17f_wide;
        tot_ed2_acc_17fw += st.exact_d2_accepts_17f_wide;
        tot_ed2_imp_17fw += st.exact_d2_improves_17f_wide;
        tot_ed2_sav_17fw += st.exact_d2_saved_ops_17f_wide;
        tot_pc_tries += st.pair_collapse_tries;
        tot_pc_pairs += st.pair_collapse_pairs_tested;
        tot_pc_h20 += st.pair_collapse_hits_2to0;
        tot_pc_h21 += st.pair_collapse_hits_2to1;
        tot_pc_acc += st.pair_collapse_accepts;
        tot_pc_imp += st.pair_collapse_improves;
        tot_pc_sav += st.pair_collapse_saved_ops;
        tot_gmem_rnd += st.gen_memetic_rounds;
        tot_gmem_off += st.gen_memetic_offspring;
        tot_gmem_acc += st.gen_memetic_accepts;
        tot_gmem_imp += st.gen_memetic_improves;
        tot_gmem_sav += st.gen_memetic_saved_ops;
        if (st.gen_memetic_won) ++tot_gmem_won;
        tot_th_tries += st.tabu_hub_tries;
        tot_th_acc += st.tabu_hub_accepts;
        tot_th_imp += st.tabu_hub_improves;
        tot_th_sav += st.tabu_hub_saved_ops;
        if (st.cold_seed_won) ++tot_cold_won;

        std::string fk = st.family.empty() ? "unknown" : st.family;
        auto& fa = by_fam[fk];
        fa.puzzles++;
        fa.targets += st.n_targets;
        fa.init_ops += st.init_length;
        fa.best_ops += st.best_length;

        csv_rows.emplace_back(st.id, oc.best_program);
    }

    if (!out_csv.empty()) {
        if (!triwalk::write_submission_csv(out_csv, csv_rows)) {
            std::cerr << "Error writing --out-csv: " << out_csv << "\n";
            return 1;
        }
    }

    if (!out_dir.empty()) {
        namespace fs = std::filesystem;
        fs::create_directories(out_dir);
        std::ofstream sfs((fs::path(out_dir) / "summary.json").string());
        if (sfs.is_open()) {
            double avg_mps = total_cpu_sec > 1e-6 ? static_cast<double>(total_moves) / total_cpu_sec : 0.0;
            sfs << "{\n"
                << "  \"puzzles\": " << N << ",\n"
                << "  \"valid\": " << valid_cnt << ",\n"
                << "  \"total_targets\": " << total_targets << ",\n"
                << "  \"total_init_ops\": " << total_init << ",\n"
                << "  \"total_best_ops\": " << total_best << ",\n"
                << "  \"delta_ops\": " << (total_best - total_init) << ",\n"
                << "  \"ops_per_target\": " << std::fixed << std::setprecision(4)
                << (total_targets > 0 ? static_cast<double>(total_best) / total_targets : 0.0) << ",\n"
                << "  \"max_peak_regs\": " << max_peak << ",\n"
                << "  \"peak_48_count\": " << peak48_cnt << ",\n"
                << "  \"total_moves\": " << total_moves << ",\n"
                << "  \"moves_per_sec_per_thread\": " << std::setprecision(2) << avg_mps << ",\n"
                << "  \"wall_sec\": " << std::setprecision(3) << wall_sec << ",\n"
                << "  \"cone_improves\": " << tot_cone_imp << ",\n"
                << "  \"lateral_improves\": " << tot_lat_imp << ",\n"
                << "  \"hub_improves\": " << tot_hub_imp << ",\n"
                << "  \"hdrop_improves\": " << tot_hdrop_imp << ",\n"
                << "  \"sfactor_tries\": " << tot_sf_tries << ",\n"
                << "  \"sfactor_improves\": " << tot_sf_imp << ",\n"
                << "  \"peak_shed_tries\": " << tot_ps_tries << ",\n"
                << "  \"peak_shed_improves\": " << tot_ps_imp << ",\n"
                << "  \"peak_shed_drops\": " << tot_ps_drops << ",\n"
                << "  \"rr2_tries\": " << tot_rr2_tries << ",\n"
                << "  \"rr2_improves\": " << tot_rr2_imp << ",\n"
                << "  \"cross_merge_tries\": " << tot_cm_tries << ",\n"
                << "  \"cross_merge_accepts\": " << tot_cm_acc << ",\n"
                << "  \"cross_merge_improves\": " << tot_cm_imp << ",\n"
                << "  \"ils_kicks\": " << tot_ils_kicks << ",\n"
                << "  \"ils_accepts\": " << tot_ils_acc << ",\n"
                << "  \"ils_improves\": " << tot_ils_imp << ",\n"
                << "  \"neutral_accepts\": " << tot_neutral_acc << ",\n"
                << "  \"rrk_tries\": " << tot_rrk_tries << ",\n"
                << "  \"rrk_accepts\": " << tot_rrk_acc << ",\n"
                << "  \"rrk_improves\": " << tot_rrk_imp << ",\n"
                << "  \"hub_insert_tries\": " << tot_hi_tries << ",\n"
                << "  \"hub_insert_accepts\": " << tot_hi_acc << ",\n"
                << "  \"hub_insert_improves\": " << tot_hi_imp << ",\n"
                << "  \"memetic_offspring\": " << tot_mem_off << ",\n"
                << "  \"memetic_accepts\": " << tot_mem_acc << ",\n"
                << "  \"memetic_improves\": " << tot_mem_imp << ",\n"
                << "  \"memetic_won\": " << tot_mem_won << ",\n"
                << "  \"peak48_decomp_accepts\": " << tot_pk48_dec << ",\n"
                << "  \"backbone_rrk_tries\": " << tot_bb_tries << ",\n"
                << "  \"backbone_rrk_accepts\": " << tot_bb_acc << ",\n"
                << "  \"backbone_rrk_improves\": " << tot_bb_imp << ",\n"
                << "  \"mitm3_tries\": " << tot_m3_tries << ",\n"
                << "  \"mitm3_accepts\": " << tot_m3_acc << ",\n"
                << "  \"mitm3_improves\": " << tot_m3_imp << ",\n"
                << "  \"illl_tries\": " << tot_il_tries << ",\n"
                << "  \"illl_accepts\": " << tot_il_acc << ",\n"
                << "  \"illl_improves\": " << tot_il_imp << ",\n"
                << "  \"mtrr_tries\": " << tot_mr_tries << ",\n"
                << "  \"mtrr_accepts\": " << tot_mr_acc << ",\n"
                << "  \"mtrr_improves\": " << tot_mr_imp << ",\n"
                << "  \"exact_d2_tries\": " << tot_ed2_tries << ",\n"
                << "  \"exact_d2_hits_17a\": " << tot_ed2_h17a << ",\n"
                << "  \"exact_d2_hits_17b\": " << tot_ed2_h17b << ",\n"
                << "  \"exact_d2_hits_17b_rev\": " << tot_ed2_h17b_rev << ",\n"
                << "  \"exact_d2_hits_17c\": " << tot_ed2_h17c << ",\n"
                << "  \"exact_d2_hits_17d\": " << tot_ed2_h17d << ",\n"
                << "  \"exact_d2_hits_17e\": " << tot_ed2_h17e << ",\n"
                << "  \"exact_d2_hits_17f\": " << tot_ed2_h17f << ",\n"
                << "  \"exact_d2_accepts\": " << tot_ed2_acc << ",\n"
                << "  \"exact_d2_improves\": " << tot_ed2_imp << ",\n"
                << "  \"exact_d2_accepts_17b_rev\": " << tot_ed2_acc_17br << ",\n"
                << "  \"exact_d2_improves_17b_rev\": " << tot_ed2_imp_17br << ",\n"
                << "  \"exact_d2_accepts_17d\": " << tot_ed2_acc_17d << ",\n"
                << "  \"exact_d2_improves_17d\": " << tot_ed2_imp_17d << ",\n"
                << "  \"exact_d2_accepts_17e\": " << tot_ed2_acc_17e << ",\n"
                << "  \"exact_d2_improves_17e\": " << tot_ed2_imp_17e << ",\n"
                << "  \"exact_d2_accepts_17f\": " << tot_ed2_acc_17f << ",\n"
                << "  \"exact_d2_improves_17f\": " << tot_ed2_imp_17f << ",\n"
                << "  \"move18_tries\": " << tot_m18_tries << ",\n"
                << "  \"move18_cf_pairs\": " << tot_m18_pairs << ",\n"
                << "  \"move18_hits\": " << tot_m18_hits << ",\n"
                << "  \"move18_accepts\": " << tot_m18_acc << ",\n"
                << "  \"move18_improves\": " << tot_m18_imp << ",\n"
                << "  \"sweep_improves\": " << tot_swp_imp << ",\n"
                << "  \"splice_saves\": " << tot_splice << ",\n"
                << "  \"soft_reg_accepts\": " << tot_soft_acc << ",\n"
                << "  \"thorough_rescues\": " << tot_rescues << ",\n"
                << "  \"soft_cap_rescue_tries\": " << tot_m19_tries << ",\n"
                << "  \"soft_cap_rescued_sched\": " << tot_m19_sched << ",\n"
                << "  \"soft_cap_rescued_remat\": " << tot_m19_remat << ",\n"
                << "  \"exact_d2_hits_17e_s1\": " << tot_ed2_h17es1 << ",\n"
                << "  \"exact_d2_accepts_17e_s1\": " << tot_ed2_acc_17es1 << ",\n"
                << "  \"exact_d2_improves_17e_s1\": " << tot_ed2_imp_17es1 << ",\n"
                << "  \"exact_d2_saved_ops_17e_s1\": " << tot_ed2_sav_17es1 << ",\n"
                << "  \"exact_d2_hits_17f_wide\": " << tot_ed2_h17fw << ",\n"
                << "  \"exact_d2_accepts_17f_wide\": " << tot_ed2_acc_17fw << ",\n"
                << "  \"exact_d2_improves_17f_wide\": " << tot_ed2_imp_17fw << ",\n"
                << "  \"exact_d2_saved_ops_17f_wide\": " << tot_ed2_sav_17fw << ",\n"
                << "  \"pair_collapse_tries\": " << tot_pc_tries << ",\n"
                << "  \"pair_collapse_pairs_tested\": " << tot_pc_pairs << ",\n"
                << "  \"pair_collapse_hits_2to0\": " << tot_pc_h20 << ",\n"
                << "  \"pair_collapse_hits_2to1\": " << tot_pc_h21 << ",\n"
                << "  \"pair_collapse_accepts\": " << tot_pc_acc << ",\n"
                << "  \"pair_collapse_improves\": " << tot_pc_imp << ",\n"
                << "  \"pair_collapse_saved_ops\": " << tot_pc_sav << ",\n"
                << "  \"gen_memetic_rounds\": " << tot_gmem_rnd << ",\n"
                << "  \"gen_memetic_offspring\": " << tot_gmem_off << ",\n"
                << "  \"gen_memetic_accepts\": " << tot_gmem_acc << ",\n"
                << "  \"gen_memetic_improves\": " << tot_gmem_imp << ",\n"
                << "  \"gen_memetic_saved_ops\": " << tot_gmem_sav << ",\n"
                << "  \"gen_memetic_won\": " << tot_gmem_won << ",\n"
                << "  \"tabu_hub_tries\": " << tot_th_tries << ",\n"
                << "  \"tabu_hub_accepts\": " << tot_th_acc << ",\n"
                << "  \"tabu_hub_improves\": " << tot_th_imp << ",\n"
                << "  \"tabu_hub_saved_ops\": " << tot_th_sav << ",\n"
                << "  \"cold_won\": " << tot_cold_won << ",\n"
                << "  \"by_family\": {\n";
            std::size_t fi = 0;
            for (const auto& [fk, fa] : by_fam) {
                sfs << "    \"" << fk << "\": {\"puzzles\": " << fa.puzzles
                    << ", \"targets\": " << fa.targets
                    << ", \"init_ops\": " << fa.init_ops
                    << ", \"best_ops\": " << fa.best_ops
                    << ", \"ops_per_target\": " << std::setprecision(4)
                    << (fa.targets > 0 ? static_cast<double>(fa.best_ops) / fa.targets : 0.0)
                    << "}" << (++fi < by_fam.size() ? "," : "") << "\n";
            }
            sfs << "  }\n}\n";
        }
    }

    double ops_t = total_targets > 0 ? static_cast<double>(total_best) / total_targets : 0.0;
    double mps_per_thread = total_cpu_sec > 1e-6 ? static_cast<double>(total_moves) / total_cpu_sec : 0.0;
    double mps_wall = wall_sec > 1e-6 ? static_cast<double>(total_moves) / wall_sec : 0.0;

    std::cout << "\n=== TRIWALK SUMMARY ===\n"
              << "Valid: " << valid_cnt << "/" << N
              << " | Targets: " << total_targets
              << " | Init: " << total_init
              << " -> Best: " << total_best
              << " (Delta: " << (total_best - total_init) << ")"
              << " | Ops/T: " << std::fixed << std::setprecision(4) << ops_t
              << " | MaxPeak: " << max_peak << " (peak48=" << peak48_cnt << ")\n"
              << "Wall: " << std::setprecision(2) << wall_sec << "s"
              << " | Moves: " << total_moves
              << " (" << std::setprecision(1) << mps_per_thread << " moves/s/thread, "
              << mps_wall << " moves/s wall)\n"
              << "Improves: cone=" << tot_cone_imp
              << " lateral=" << tot_lat_imp
              << " hub=" << tot_hub_imp
              << " hdrop=" << tot_hdrop_imp
              << " sfactor=" << tot_sf_imp << "/" << tot_sf_tries
              << " pshed=" << tot_ps_imp << "(drop=" << tot_ps_drops << ")/" << tot_ps_tries
              << " rr2=" << tot_rr2_imp << "/" << tot_rr2_tries
              << " cmerge=" << tot_cm_imp << "(acc=" << tot_cm_acc << ")/" << tot_cm_tries
              << " rrk=" << tot_rrk_imp << "(acc=" << tot_rrk_acc << ")/" << tot_rrk_tries
              << " hins=" << tot_hi_imp << "(acc=" << tot_hi_acc << ")/" << tot_hi_tries
              << " mem=" << tot_mem_imp << "(acc=" << tot_mem_acc << ",off=" << tot_mem_off << ",won=" << tot_mem_won << ")"
              << " pk48d=" << tot_pk48_dec
              << " bbrr=" << tot_bb_imp << "(acc=" << tot_bb_acc << ")/" << tot_bb_tries
              << " mitm3=" << tot_m3_imp << "(acc=" << tot_m3_acc << ")/" << tot_m3_tries
              << " illl=" << tot_il_imp << "(acc=" << tot_il_acc << ")/" << tot_il_tries
              << " mtrr=" << tot_mr_imp << "(acc=" << tot_mr_acc << ")/" << tot_mr_tries
              << " ed2=" << tot_ed2_imp << "(acc=" << tot_ed2_acc << ",17a=" << tot_ed2_h17a << ",17b=" << tot_ed2_h17b << ",17br=" << tot_ed2_h17b_rev << "[a=" << tot_ed2_acc_17br << ",i=" << tot_ed2_imp_17br << "],17c=" << tot_ed2_h17c << ",17d=" << tot_ed2_h17d << "[a=" << tot_ed2_acc_17d << ",i=" << tot_ed2_imp_17d << "],17e=" << tot_ed2_h17e << "[a=" << tot_ed2_acc_17e << ",i=" << tot_ed2_imp_17e << "],17f=" << tot_ed2_h17f << "[a=" << tot_ed2_acc_17f << ",i=" << tot_ed2_imp_17f << "])/" << tot_ed2_tries
              << " m18=" << tot_m18_imp << "(acc=" << tot_m18_acc << ",h=" << tot_m18_hits << ",p=" << tot_m18_pairs << ")/" << tot_m18_tries
              << " ils=" << tot_ils_imp << "(acc=" << tot_ils_acc << ")/" << tot_ils_kicks
              << " neutral=" << tot_neutral_acc
              << " sweep=" << tot_swp_imp
              << " | splice=" << tot_splice
              << " soft_reg_acc=" << tot_soft_acc
              << " thorough_rescues=" << tot_rescues
              << " m19_sched=" << tot_m19_sched
              << " m19_remat=" << tot_m19_remat << "/" << tot_m19_tries
              << " cold_won=" << tot_cold_won
              << " | v10: gmem=" << tot_gmem_imp << "(acc=" << tot_gmem_acc << ",sav=" << tot_gmem_sav << ",rnd=" << tot_gmem_rnd << ",won=" << tot_gmem_won << ")"
              << " thub=" << tot_th_imp << "(acc=" << tot_th_acc << ",sav=" << tot_th_sav << ")/" << tot_th_tries
              << " 17es1=" << tot_ed2_imp_17es1 << "(acc=" << tot_ed2_acc_17es1 << ",sav=" << tot_ed2_sav_17es1 << ",h=" << tot_ed2_h17es1 << ")"
              << " 17fw=" << tot_ed2_imp_17fw << "(acc=" << tot_ed2_acc_17fw << ",sav=" << tot_ed2_sav_17fw << ",h=" << tot_ed2_h17fw << ")"
              << " m20=" << tot_pc_imp << "(acc=" << tot_pc_acc << ",sav=" << tot_pc_sav << ",h20=" << tot_pc_h20 << ",h21=" << tot_pc_h21 << ",p=" << tot_pc_pairs << ")/" << tot_pc_tries
              << "\n";
    for (const auto& [fk, fa] : by_fam) {
        std::cout << "  family=" << std::left << std::setw(15) << fk << std::right
                  << " n=" << std::setw(3) << fa.puzzles
                  << " T=" << std::setw(4) << fa.targets
                  << " init=" << std::setw(6) << fa.init_ops
                  << " -> best=" << std::setw(6) << fa.best_ops
                  << " (" << std::fixed << std::setprecision(3)
                  << (fa.targets > 0 ? static_cast<double>(fa.best_ops) / fa.targets : 0.0)
                  << " ops/T)\n";
    }

    return (valid_cnt == N) ? 0 : 1;
}
