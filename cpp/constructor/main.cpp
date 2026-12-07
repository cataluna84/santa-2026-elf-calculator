#include "dag_polish.hpp"
#include "io.hpp"
#include "p2_mitm.hpp"
#include "pool_beam.hpp"
#include "structure.hpp"
#include "tiny_solver.hpp"
#include "types.hpp"
#include "verifier.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <omp.h>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace elf {

struct PuzzleSolveReport {
    std::string id;
    std::string family;
    std::string design_tier;
    int lower_bound = 0;
    size_t n_targets = 0;
    int max_bits = 0;
    bool valid = false;
    size_t best_len = 0;
    size_t byte_len = 0;
    std::string best_strategy;
    double elapsed_ms = 0.0;
    Program best_prog;
    std::vector<Candidate> top_k;
};

inline PuzzleSolveReport solve_puzzle_portfolio(const Puzzle& p, int budget_ms, int save_top_k) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    auto elapsed = [&]() -> double {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };

    PuzzleStructure ps = analyze_structure(p);
    PuzzleSolveReport rep;
    rep.id = p.id;
    rep.family = p.family;
    rep.design_tier = p.design_tier;
    rep.lower_bound = p.lower_bound;
    rep.n_targets = p.targets.size();
    rep.max_bits = ps.max_bits;

    std::vector<Candidate> valid_cands;
    size_t best_len = std::numeric_limits<size_t>::max();
    std::unordered_set<std::string> seen_sigs;

    auto consider = [&](Program prog, const std::string& name, bool do_polish) {
        if (prog.empty() && !verify_program(p, prog).ok) return;
        VerifyResult vr = verify_program(p, prog);
        if (!vr.ok) return;

        if (do_polish) {
            // Deep polish if competitive (within +25% of current best or first valid)
            bool deep = (best_len == std::numeric_limits<size_t>::max() ||
                         prog.size() <= best_len + std::max<size_t>(25, best_len / 4));
            prog = polish_program_dag(p, prog, deep);
            vr = verify_program(p, prog);
            if (!vr.ok) return;
        }

        if (prog.size() < best_len) {
            best_len = prog.size();
        }
        if (save_top_k > 0) {
            std::string sig = serialize_program_json(prog);
            if (seen_sigs.insert(sig).second) {
                valid_cands.push_back(Candidate{std::move(prog), name});
            }
        } else {
            if (valid_cands.empty() || prog.size() < valid_cands[0].prog.size()) {
                valid_cands.clear();
                valid_cands.push_back(Candidate{std::move(prog), name});
            }
        }
    };

    // 0. Exact optimal BFS for tiny puzzles
    if (ps.is_tiny) {
        Program exact_prog;
        if (solve_tiny_exact(p, exact_prog)) {
            consider(std::move(exact_prog), "ExactTinyBFS", false);
            // Proven optimal! Done immediately.
            goto finalize;
        }
    }

    {
        uint64_t id_hash = 0xcbf29ce484222325ULL;
        for (char c : p.id) id_hash = (id_hash ^ static_cast<uint64_t>(c)) * 0x100000001b3ULL;

        BeamConfig fast_beam;
        fast_beam.beam_width = 40;
        fast_beam.max_depth = 8;
        fast_beam.max_expansions = 160;
        fast_beam.bits_per_op = 6.2;

        BeamConfig deep_beam;
        deep_beam.beam_width = 72;
        deep_beam.max_depth = 10;
        deep_beam.max_expansions = 300;
        deep_beam.bits_per_op = 6.8;

        if (ps.looks_independent) {
            // Independent puzzles: P2-Guided Backward Beam + Filtered Reverse P2-DivScan multi-kit portfolio!
            consider(run_p2_beam_strategy(p, ps, MitmKitShape::BeamMedium, id_hash ^ 0x11ULL, 36, 3, 1500000),
                     "P2Beam_Medium_1", true);

            if (elapsed() < budget_ms * 0.65 || (budget_ms >= 900 && ps.max_bits >= 50 && elapsed() < budget_ms * 2.5)) {
                consider(run_p2_beam_strategy(p, ps, MitmKitShape::BeamWide, id_hash ^ 0x22ULL, 28, 3, 1500000),
                         "P2Beam_Wide_2", true);
            }
            if (elapsed() < budget_ms * 0.80) {
                consider(run_p2_beam_strategy(p, ps, MitmKitShape::BeamCompact, id_hash ^ 0x33ULL, 32, 3, 1200000),
                         "P2Beam_Compact_3", true);
            }
            if (elapsed() < budget_ms * 0.92) {
                consider(run_p2_beam_strategy(p, ps, MitmKitShape::BeamMedium, id_hash ^ 0x44ULL, 40, 3, 1500000),
                         "P2Beam_Medium_4", true);
            }
            if (elapsed() < budget_ms * 0.95 && ps.max_bits <= 48) {
                consider(run_p2_mitm_strategy(p, ps, MitmKitShape::DenseFactor, id_hash ^ 0x99ULL, 1400000),
                         "FactorMitm_Dense", true);
            }
            if (elapsed() < budget_ms || ps.max_bits <= 26) {
                consider(run_pool_beam_strategy(p, ps, KitPreset::StartDerived, OrderMode::CheapestFirst, fast_beam),
                         "PoolBeam_StartDerived_Cheapest", true);
            }
        } else {
            // Structured / shared / multiplicative / mixed puzzles!
            // Run ALL fast PoolBeam variants FIRST so HybridMixed never starves them on shared/mult!
            consider(run_pool_beam_strategy(p, ps, KitPreset::Minimal, OrderMode::CheapestFirst, fast_beam),
                     "PoolBeam_Min_Cheapest", true);

            if ((!ps.hubs.empty() && ps.hubs[0].score >= 16.0) || !ps.shared_atoms.empty()) {
                consider(run_pool_beam_strategy(p, ps, KitPreset::Minimal, OrderMode::HubSeeded, fast_beam),
                         "PoolBeam_HubAtomSeeded", true);
            }

            if (elapsed() < budget_ms * 0.45) {
                consider(run_pool_beam_strategy(p, ps, KitPreset::Minimal, OrderMode::ClusterOrder, fast_beam),
                         "PoolBeam_Min_Cluster", true);
            }

            if (elapsed() < budget_ms * 0.60) {
                consider(run_pool_beam_strategy(p, ps, KitPreset::SmallDense, OrderMode::CheapestFirst, fast_beam),
                         "PoolBeam_SmallDense_Cheapest", true);
            }

            if (ps.bit_spread >= 7) {
                consider(run_hybrid_mixed_mitm(p, ps, id_hash ^ 0x55ULL, MitmKitShape::BeamMedium),
                         "HybridMixed_BeamMedium", true);
            }

            if (ps.bit_spread >= 7 && elapsed() < budget_ms * 0.85) {
                consider(run_hybrid_mixed_mitm(p, ps, id_hash ^ 0x77ULL, MitmKitShape::BeamWide),
                         "HybridMixed_BeamWide", true);
            }

            if (elapsed() < budget_ms * 0.92) {
                consider(run_p2_beam_strategy(p, ps, MitmKitShape::BeamMedium, id_hash ^ 0x66ULL, 32, 3, 1400000),
                         "P2Beam_Medium", true);
            }

            if (elapsed() < budget_ms) {
                consider(run_pool_beam_strategy(p, ps, KitPreset::Minimal, OrderMode::CheapestFirst, deep_beam),
                         "PoolBeam_Min_DeepBeam", true);
            }
        }
    }

    // Guaranteed ceiling-safe fallback if somehow nothing succeeded
    if (valid_cands.empty()) {
        MachineState st;
        st.init(p);
        for (uint64_t t : ps.sorted_targets) {
            build_target_safe_fallback(st, t, 2);
        }
        consider(std::move(st.prog), "SafeAdditiveFallback", true);
    }

finalize:
    std::sort(valid_cands.begin(), valid_cands.end(), [](const Candidate& a, const Candidate& b) {
        return a.prog.size() < b.prog.size();
    });

    if (!valid_cands.empty()) {
        // One extra deep polish pass on the winner!
        Program final_best = polish_program_dag(p, valid_cands[0].prog, true);
        VerifyResult vr = verify_program(p, final_best);
        if (vr.ok && final_best.size() <= valid_cands[0].prog.size()) {
            valid_cands[0].prog = std::move(final_best);
        }
        VerifyResult vfin = verify_program(p, valid_cands[0].prog);
        rep.valid = vfin.ok;
        rep.best_len = vfin.instr_count;
        rep.byte_len = vfin.byte_len;
        rep.best_strategy = valid_cands[0].strategy;
        rep.best_prog = valid_cands[0].prog;

        if (save_top_k > 0) {
            if (static_cast<int>(valid_cands.size()) > save_top_k) {
                valid_cands.resize(save_top_k);
            }
            rep.top_k = std::move(valid_cands);
        }
    }

    rep.elapsed_ms = elapsed();
    return rep;
}

} // namespace elf

static void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " --puzzles <csv> [--out-csv <csv>] [--out-dir <dir>]"
              << " [--threads N] [--budget-ms MS] [--ids id1,id2,...] [--save-top-k K]\n";
}

int main(int argc, char** argv) {
    std::string puzzles_path;
    std::string out_csv;
    std::string out_dir;
    std::string ids_arg;
    int threads = 4;
    int budget_ms = 600;
    int save_top_k = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--puzzles") puzzles_path = next_val();
        else if (a == "--out-csv") out_csv = next_val();
        else if (a == "--out-dir") out_dir = next_val();
        else if (a == "--threads") threads = std::max(1, std::stoi(next_val()));
        else if (a == "--budget-ms") budget_ms = std::max(10, std::stoi(next_val()));
        else if (a == "--ids") ids_arg = next_val();
        else if (a == "--save-top-k") save_top_k = std::max(0, std::stoi(next_val()));
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else {
            std::cerr << "Unknown option: " << a << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (puzzles_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    auto all_puzzles = elf::load_puzzles_csv(puzzles_path);
    std::vector<elf::Puzzle> puzzles;
    if (!ids_arg.empty()) {
        std::unordered_set<std::string> keep;
        std::stringstream ss(ids_arg);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) keep.insert(tok);
        }
        for (auto& p : all_puzzles) {
            if (keep.count(p.id)) puzzles.push_back(std::move(p));
        }
    } else {
        puzzles = std::move(all_puzzles);
    }

    const size_t N = puzzles.size();
    std::cerr << "[constructor] Loaded " << N << " puzzles from " << puzzles_path
              << " | threads=" << threads << " | budget_ms=" << budget_ms << "\n";

    std::vector<elf::PuzzleSolveReport> reports(N);
    std::atomic<size_t> done_cnt{0};
    auto wall_t0 = std::chrono::steady_clock::now();

    omp_set_num_threads(threads);
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < N; ++i) {
        reports[i] = elf::solve_puzzle_portfolio(puzzles[i], budget_ms, save_top_k);
        size_t d = ++done_cnt;
        if (d % 100 == 0 || d == N) {
            double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();
            #pragma omp critical
            {
                std::cerr << "[constructor] Progress: " << d << "/" << N
                          << " (" << std::fixed << std::setprecision(1) << wall_s << "s)\n";
            }
        }
    }

    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();

    // Aggregate statistics & strict final verification pass
    size_t valid_cnt = 0;
    uint64_t total_instr = 0;
    uint64_t total_targets = 0;
    uint64_t total_lb = 0;
    size_t max_len = 0;
    size_t max_bytes = 0;

    struct FamStat { size_t n = 0; uint64_t instr = 0; uint64_t targets = 0; uint64_t lb = 0; double ms = 0.0; };
    std::map<std::string, FamStat> fam_stats;
    std::map<std::string, size_t> strat_wins;

    for (size_t i = 0; i < N; ++i) {
        const auto& r = reports[i];
        // Double-check independent verification
        auto vr = elf::verify_program(puzzles[i], r.best_prog);
        if (!vr.ok) {
            std::cerr << "ERROR: Verification failed for " << r.id << ": " << vr.error << "\n";
            continue;
        }
        ++valid_cnt;
        total_instr += vr.instr_count;
        total_targets += r.n_targets;
        total_lb += static_cast<uint64_t>(r.lower_bound);
        max_len = std::max(max_len, vr.instr_count);
        max_bytes = std::max(max_bytes, vr.byte_len);

        std::string fk = r.family.empty() ? "all" : r.family;
        auto& fs = fam_stats[fk];
        fs.n++;
        fs.instr += vr.instr_count;
        fs.targets += r.n_targets;
        fs.lb += static_cast<uint64_t>(r.lower_bound);
        fs.ms += r.elapsed_ms;
        strat_wins[r.best_strategy]++;
    }

    // Write output submission CSV
    if (!out_csv.empty()) {
        std::filesystem::path p_out(out_csv);
        if (p_out.has_parent_path()) std::filesystem::create_directories(p_out.parent_path());
        std::ofstream ofs(out_csv);
        if (!ofs) {
            std::cerr << "Failed to open --out-csv: " << out_csv << "\n";
            return 1;
        }
        ofs << "id,program\n";
        for (const auto& r : reports) {
            std::string json = elf::serialize_program_json(r.best_prog);
            ofs << r.id << "," << elf::csv_escape_program(json) << "\n";
        }
    }

    // Build summary text
    std::ostringstream sum;
    sum << "=== Clean-Room C++20 Constructor Summary ===\n";
    sum << "Puzzles:      " << valid_cnt << " / " << N << " valid\n";
    sum << "Total score:  " << total_instr << " instructions"
        << " (avg " << std::fixed << std::setprecision(2) << (N ? static_cast<double>(total_instr) / N : 0.0)
        << " / puzzle, " << (total_targets ? static_cast<double>(total_instr) / total_targets : 0.0)
        << " / target)\n";
    sum << "Max len:      " << max_len << " / " << elf::MAX_INSTRS
        << " | Max bytes: " << max_bytes << " / " << elf::MAX_JSON_BYTES << "\n";
    sum << "Wall time:    " << std::fixed << std::setprecision(2) << wall_sec
        << " s (" << (N ? wall_sec * 1000.0 / N : 0.0) << " ms/puzzle wall)\n";

    sum << "\nFamily breakdown:\n";
    for (const auto& [fk, fs] : fam_stats) {
        sum << "  " << std::left << std::setw(16) << fk
            << " n=" << std::setw(4) << fs.n
            << " instr=" << std::setw(7) << fs.instr
            << " avg/puz=" << std::setw(7) << std::fixed << std::setprecision(2) << (static_cast<double>(fs.instr) / fs.n)
            << " avg/tgt=" << std::setw(5) << (fs.targets ? static_cast<double>(fs.instr) / fs.targets : 0.0)
            << " avg_ms=" << std::setprecision(1) << (fs.ms / fs.n) << "\n";
    }

    sum << "\nStrategy wins:\n";
    for (const auto& [sn, cnt] : strat_wins) {
        sum << "  " << std::left << std::setw(34) << sn << " " << cnt << "\n";
    }

    // Top 15 worst puzzles
    std::vector<size_t> idx_order(N);
    std::iota(idx_order.begin(), idx_order.end(), 0);
    std::sort(idx_order.begin(), idx_order.end(), [&](size_t a, size_t b) {
        return reports[a].best_len > reports[b].best_len;
    });
    sum << "\nTop 15 largest puzzles:\n";
    for (size_t k = 0; k < std::min<size_t>(15, N); ++k) {
        const auto& r = reports[idx_order[k]];
        sum << "  " << std::left << std::setw(14) << r.id
            << " len=" << std::setw(4) << r.best_len
            << " tgts=" << std::setw(3) << r.n_targets
            << " bits=" << std::setw(3) << r.max_bits
            << " fam=" << std::setw(14) << (r.family.empty() ? "-" : r.family)
            << " strat=" << r.best_strategy
            << " (" << std::fixed << std::setprecision(0) << r.elapsed_ms << "ms)\n";
    }

    std::cout << sum.str();

    if (!out_dir.empty()) {
        std::filesystem::create_directories(out_dir);
        {
            std::ofstream sfs(out_dir + "/summary.txt");
            sfs << sum.str();
        }
        {
            std::ofstream mfs(out_dir + "/metrics.jsonl");
            for (const auto& r : reports) {
                mfs << "{\"id\":\"" << r.id
                    << "\",\"family\":\"" << r.family
                    << "\",\"valid\":" << (r.valid ? "true" : "false")
                    << ",\"len\":" << r.best_len
                    << ",\"bytes\":" << r.byte_len
                    << ",\"targets\":" << r.n_targets
                    << ",\"max_bits\":" << r.max_bits
                    << ",\"strategy\":\"" << r.best_strategy
                    << "\",\"elapsed_ms\":" << std::fixed << std::setprecision(2) << r.elapsed_ms
                    << "}\n";
            }
        }
        if (save_top_k > 0) {
            std::ofstream kfs(out_dir + "/top_k.jsonl");
            for (const auto& r : reports) {
                kfs << "{\"id\":\"" << r.id << "\",\"candidates\":[";
                for (size_t c = 0; c < r.top_k.size(); ++c) {
                    if (c > 0) kfs << ",";
                    kfs << "{\"strategy\":\"" << r.top_k[c].strategy
                        << "\",\"len\":" << r.top_k[c].prog.size()
                        << ",\"program\":" << elf::serialize_program_json(r.top_k[c].prog) << "}";
                }
                kfs << "]}\n";
            }
        }
    }

    return (valid_cnt == N) ? 0 : 2;
}
