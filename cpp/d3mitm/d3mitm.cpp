// Clean-room C++20 D3-MITM CPU Engine CLI & Diagnostic Driver for Santa 2026.

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "bank.hpp"
#include "d3_table.hpp"
#include "io.hpp"
#include "mitm_solver.hpp"
#include "verifier.hpp"

namespace {

using namespace d3mitm;

void print_histogram(const D3Table& tbl) {
    std::printf("  D3 bit-length histogram (|D3| = %zu, RAM = %.2f GB):\n",
                tbl.stats.n_d3, static_cast<double>(tbl.stats.ram_bytes) / (1024.0 * 1024.0 * 1024.0));
    std::size_t max_c = 1;
    for (int b = 1; b <= 64; ++b) max_c = std::max(max_c, tbl.bit_count[static_cast<std::size_t>(b)]);
    for (int b = 1; b <= 64; ++b) {
        std::size_t c = tbl.bit_count[static_cast<std::size_t>(b)];
        if (c == 0) continue;
        int bar = static_cast<int>((static_cast<double>(c) / static_cast<double>(max_c)) * 32.0 + 0.5);
        std::string bars(static_cast<std::size_t>(bar), '#');
        double pct = 100.0 * static_cast<double>(c) / std::max<std::size_t>(1, tbl.stats.n_d3);
        std::printf("    %2db: %9zu (%5.2f%%) %s\n", b, c, pct, bars.c_str());
    }
}

void print_result_summary(const PuzzleSolveResult& res, BankProfile prof, int K) {
    std::printf(
        "  [%s] K=%d prof=%-13s | valid=%d | total=%d (bank=%d/%d, tgt=%d, %.3f ops/T) | "
        "|D1|=%zu |D2|=%zu |D3|=%zu (raw=%zu) | build=%.0fms (gen=%.0f sort=%.0f ht=%.0f) solve=%.0fms | "
        "delta=%d/%d | RAM=%.2fGB\n",
        res.id.c_str(), K, profile_name(prof), res.valid ? 1 : 0,
        res.total_ops, res.bank_ops_final, res.bank_ops_raw, res.target_ops,
        static_cast<double>(res.total_ops) / std::max(1, res.n_targets),
        res.build_stats.n_d1, res.build_stats.n_d2, res.build_stats.n_d3, res.build_stats.n_d3_raw,
        res.build_stats.t_total_ms, res.build_stats.t_d3_gen_ms, res.build_stats.t_d3_sort_ms,
        res.build_stats.t_d3_ht_ms, res.solve_ms,
        res.delta_hits, res.n_targets,
        static_cast<double>(res.build_stats.ram_bytes) / (1024.0 * 1024.0 * 1024.0));

    // Print op-count distribution & mode counts
    std::printf("    cost hist:");
    for (int c = 0; c < 15; ++c) {
        if (res.cost_hist[static_cast<std::size_t>(c)] > 0) {
            std::printf(" %d:%d", c, res.cost_hist[static_cast<std::size_t>(c)]);
        }
    }
    if (res.cost_hist[15] > 0) std::printf(" >=15:%d", res.cost_hist[15]);

    std::unordered_map<std::string, int> modes;
    for (const auto& t : res.per_target) modes[t.mode]++;
    std::vector<std::pair<std::string, int>> mv(modes.begin(), modes.end());
    std::sort(mv.begin(), mv.end());
    std::printf("  | modes:");
    for (const auto& [m, cnt] : mv) std::printf(" %s=%d", m.c_str(), cnt);
    std::printf("\n");
    if (!res.valid) {
        std::printf("    VERIFY ERROR: %s\n", res.verify_error.c_str());
    }
    std::fflush(stdout);
}

struct TrialSpec {
    int k;
    BankProfile prof;
    uint64_t seed_off;
};

std::vector<TrialSpec> build_trial_plan(const santa2026::Puzzle& p, int forced_k, BankProfile forced_prof, bool sweep) {
    uint64_t max_t = 1;
    for (int64_t t : p.targets) max_t = std::max(max_t, static_cast<uint64_t>(t));
    const int max_b = bit_len(max_t);
    const int nt = static_cast<int>(p.targets.size());
    const int ns = static_cast<int>(p.starting_values.size());
    // Reserve 3 scratch regs (r_prev, r0, r1) so 2-scratch-reg delta (D+Fact, D+8G, D+7F, D+6A) always works!
    const int kmax3 = std::max(ns + 2, p.registers - 3);  // 45 for 48 regs

    if (forced_k > 0 && !sweep) {
        return {{std::min(forced_k, p.registers - 2), forced_prof, 0}};
    }

    std::vector<TrialSpec> trials;
    if (nt <= 14 && max_b <= 34) {
        // 30b small-T class (scored_0773, scored_0350): sweep small K aggressively across many seeds!
        for (int k : {std::max(ns + 2, 9), 11, 13, 14, 15, 16, 18, 20, 22, 25}) {
            if (k <= ns + 1 || k > kmax3) continue;
            for (uint64_t s = 0; s < 3; ++s) {
                trials.push_back({k, BankProfile::HalfScalePure, s});
                trials.push_back({k, BankProfile::HalfScale, s + 10});
                trials.push_back({k, BankProfile::FactPeak, s + 20});
                trials.push_back({k, BankProfile::HalfScaleDelta, s + 30});
            }
        }
    } else if (max_b <= 43) {
        // 40b class (scored_0703): ~1.5s/trial -> sweep K=26..42 with HalfScalePure first!
        for (int k : {32, 36, 30, 38, 34, 28, 40, 26, 42}) {
            if (k > kmax3) continue;
            trials.push_back({k, BankProfile::HalfScalePure, 0});
            trials.push_back({k, BankProfile::HalfScalePure, 1});
            trials.push_back({k, BankProfile::FactPeak, 2});
            trials.push_back({k, BankProfile::HalfScale, 3});
        }
    } else if (max_b <= 53) {
        // 50b class (scored_0661, scored_0702, scored_0865): ~4.5s/trial -> 5-6 trials in <=30s!
        trials.push_back({std::min(38, kmax3), BankProfile::HalfScalePure, 0});
        trials.push_back({std::min(42, kmax3), BankProfile::HalfScalePure, 1});
        trials.push_back({std::min(35, kmax3), BankProfile::HalfScalePure, 2});
        trials.push_back({std::min(45, kmax3), BankProfile::HalfScalePure, 3});
        trials.push_back({std::min(40, kmax3), BankProfile::FactPeak, 4});
        trials.push_back({std::min(40, kmax3), BankProfile::HalfScale, 5});
        trials.push_back({std::min(36, kmax3), BankProfile::HalfScalePure, 6});
        trials.push_back({std::min(43, kmax3), BankProfile::HalfScalePure, 7});
    } else {
        // 60b class (scored_0610, scored_0255): ~9.5s/trial -> 2-3 highest-yield trials in <=30s!
        trials.push_back({kmax3, BankProfile::UltraPure, 0});
        trials.push_back({std::min(42, kmax3), BankProfile::UltraPure, 1});
        trials.push_back({kmax3, BankProfile::HalfScalePure, 0});
        trials.push_back({kmax3, BankProfile::UltraPure, 2});
    }

    if (forced_k > 0) {
        for (auto& tr : trials) tr.k = std::min(forced_k, p.registers - 2);
    }
    if (forced_prof != BankProfile::Auto && !sweep) {
        for (auto& tr : trials) tr.prof = forced_prof;
    }
    return trials;
}

BankProfile parse_profile(const std::string& s) {
    if (s == "auto") return BankProfile::Auto;
    if (s == "half_scale") return BankProfile::HalfScale;
    if (s == "half_pure") return BankProfile::HalfScalePure;
    if (s == "ultra_pure") return BankProfile::UltraPure;
    if (s == "half_delta") return BankProfile::HalfScaleDelta;
    if (s == "fact_peak") return BankProfile::FactPeak;
    if (s == "half_core") return BankProfile::HalfCore;
    if (s == "balanced") return BankProfile::Balanced;
    if (s == "concentrated") return BankProfile::Concentrated;
    if (s == "low_mid_heavy") return BankProfile::LowMidHeavy;
    return BankProfile::Auto;
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_path = "data/puzzles.csv";
    std::string ids_arg;
    std::string out_csv;
    std::string profile_str = "auto";
    int threads = 4;
    int forced_k = 0;
    bool diag_mode = false;
    bool sweep_mode = true;
    bool allow_delta = true;
    double seconds_per_puzzle = 30.0;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--puzzles") puzzles_path = next();
        else if (a == "--ids") ids_arg = next();
        else if (a == "--out-csv") out_csv = next();
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--k") forced_k = std::stoi(next());
        else if (a == "--profile") {
            profile_str = next();
            if (profile_str != "sweep") sweep_mode = false;
        }
        else if (a == "--diag") diag_mode = true;
        else if (a == "--no-sweep") sweep_mode = false;
        else if (a == "--no-delta") allow_delta = false;
        else if (a == "--seconds-per-puzzle") seconds_per_puzzle = std::stod(next());
        else if (a == "--seed") seed = std::stoull(next());
        else {
            std::cerr << "Unknown arg: " << a << "\n";
            return 1;
        }
    }

    omp_set_num_threads(threads);
    auto filter_ids = parse_ids_arg(ids_arg);
    auto puzzles = load_puzzles_csv(puzzles_path, filter_ids.empty() ? nullptr : &filter_ids);
    std::printf("Loaded %zu puzzles from %s (threads=%d, delta=%d, budget=%.1fs/puzzle)\n",
                puzzles.size(), puzzles_path.c_str(), threads, allow_delta ? 1 : 0, seconds_per_puzzle);
    std::fflush(stdout);

    SolveConfig cfg;
    cfg.threads = threads;
    cfg.allow_delta = allow_delta;

    std::vector<std::pair<std::string, std::string>> csv_rows;
    int grand_total_ops = 0;
    int grand_total_targets = 0;
    int valid_count = 0;

    for (const auto& p : puzzles) {
        using Clock = std::chrono::steady_clock;
        auto p_t0 = Clock::now();
        uint64_t max_t = 1;
        for (int64_t t : p.targets) max_t = std::max(max_t, static_cast<uint64_t>(t));

        std::printf("\n=== Puzzle %s (#S=%zu, #T=%zu, maxB=%d, limB=%d, max/lim=%.4f) ===\n",
                    p.id.c_str(), p.starting_values.size(), p.targets.size(),
                    bit_len(max_t), bit_len(static_cast<uint64_t>(p.value_limit)),
                    static_cast<double>(max_t) / static_cast<double>(p.value_limit));
        std::fflush(stdout);

        if (diag_mode) {
            const int K = (forced_k > 0) ? std::min(forced_k, p.registers - 2) : (p.registers - 2);
            std::vector<BankProfile> profs;
            if (profile_str == "sweep" || profile_str == "auto") {
                profs = {BankProfile::UltraPure, BankProfile::HalfScalePure};
            } else {
                profs = {parse_profile(profile_str)};
            }
            for (auto prof : profs) {
                auto bank = build_bank(p, K, prof, seed);
                D3Table tbl;
                tbl.build(bank.vals, static_cast<uint64_t>(p.value_limit), threads);
                auto res = solve_puzzle_with_bank(p, bank, cfg, &tbl);
                print_result_summary(res, prof, static_cast<int>(bank.vals.size()));
                print_histogram(tbl);
            }
            continue;
        }

        auto trials = build_trial_plan(p, forced_k, parse_profile(profile_str), sweep_mode);
        PuzzleSolveResult best_res;
        best_res.total_ops = 1000000000;
        int best_k = 0;
        BankProfile best_prof = BankProfile::Auto;

        for (std::size_t ti = 0; ti < trials.size(); ++ti) {
            double elapsed = std::chrono::duration<double>(Clock::now() - p_t0).count();
            // Dynamic budget check: estimate avg trial time so we stay strictly <= seconds_per_puzzle!
            double avg_trial = (ti > 0) ? (elapsed / static_cast<double>(ti)) : 0.0;
            if (ti > 0 && (elapsed + avg_trial * 1.10 >= seconds_per_puzzle || elapsed >= seconds_per_puzzle * 0.85)) {
                std::printf("  [budget] stopping sweep at trial %zu/%zu (%.2fs elapsed)\n",
                            ti, trials.size(), elapsed);
                break;
            }
            const auto& tr = trials[ti];
            auto bank = build_bank(p, tr.k, tr.prof, seed + tr.seed_off * 1009ULL);
            auto res = solve_puzzle_with_bank(p, bank, cfg, nullptr);
            print_result_summary(res, tr.prof, static_cast<int>(bank.vals.size()));
            if (res.valid && res.total_ops < best_res.total_ops) {
                best_res = std::move(res);
                best_k = static_cast<int>(bank.vals.size());
                best_prof = tr.prof;
            }
        }

        double total_sec = std::chrono::duration<double>(Clock::now() - p_t0).count();
        std::printf(">>> BEST %s: %d ops (%.3f ops/T, K=%d, prof=%s, valid=%d, %.2fs)\n",
                    p.id.c_str(), best_res.total_ops,
                    static_cast<double>(best_res.total_ops) / std::max(1, best_res.n_targets),
                    best_k, profile_name(best_prof), best_res.valid ? 1 : 0, total_sec);
        std::fflush(stdout);

        if (best_res.valid) {
            ++valid_count;
            grand_total_ops += best_res.total_ops;
            grand_total_targets += best_res.n_targets;
            csv_rows.emplace_back(p.id, santa2026::serialize_program(best_res.program));
        }
    }

    if (!diag_mode) {
        std::printf("\n========================================\n");
        std::printf("TOTAL: %d/%zu valid | %d ops across %d targets (%.4f ops/T)\n",
                    valid_count, puzzles.size(), grand_total_ops, grand_total_targets,
                    static_cast<double>(grand_total_ops) / std::max(1, grand_total_targets));
        if (!out_csv.empty()) {
            write_submission_csv(out_csv, csv_rows);
            std::printf("Wrote %zu rows to %s\n", csv_rows.size(), out_csv.c_str());
        }
    }
    return 0;
}
