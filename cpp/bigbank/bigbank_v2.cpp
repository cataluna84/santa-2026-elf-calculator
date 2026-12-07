#include "bigbank_v2_opt.hpp"
#include "io.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

void print_usage(const char* argv0) {
    std::cerr
        << "Usage: " << argv0 << " [options]\n"
        << "Required:\n"
        << "  --puzzles <csv[,csv2,...]>   Puzzle CSV path(s)\n"
        << "Optional:\n"
        << "  --ids <path|list>            Filter puzzle IDs (dev40.json, text file, or comma list)\n"
        << "  --scored-only                With --ids, keep only scored_* IDs\n"
        << "  --seconds-per-puzzle <float> Time budget per puzzle (default: 10.0)\n"
        << "  --threads <N>                Worker threads (default: 1)\n"
        << "  --seed <uint64>              Base RNG seed (default: 42)\n"
        << "  --max-k <int>                Maximum bank size K (default: 44)\n"
        << "  --max-ext <size_t>           Max sorted_ext entries (default: 1350000)\n"
        << "  --out-csv <path>             Write submission CSV (id,program)\n"
        << "  --out-dir <dir>              Write per-puzzle JSONs\n"
        << "  --no-chaining                Disable target-to-target chaining\n"
        << "  --no-dynamic                 Disable Phase 3 dynamic bank promotion/pivots\n"
        << "  --no-exact-div               Disable exact-division multiples\n"
        << "  --quiet                      Suppress per-puzzle logs\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_path;
    std::string ids_spec;
    std::string out_csv;
    std::string out_dir;
    bool scored_only = false;
    bool quiet = false;
    int threads = 1;
    bbv2::SolveConfig cfg;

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
        } else if (a == "--puzzles") {
            puzzles_path = need_val("--puzzles");
        } else if (a == "--ids") {
            ids_spec = need_val("--ids");
        } else if (a == "--scored-only") {
            scored_only = true;
        } else if (a == "--seconds-per-puzzle") {
            cfg.seconds_budget = std::stod(need_val("--seconds-per-puzzle"));
        } else if (a == "--threads") {
            threads = std::max(1, std::stoi(need_val("--threads")));
        } else if (a == "--seed") {
            cfg.seed = std::stoull(need_val("--seed"));
        } else if (a == "--max-k") {
            cfg.max_k_cap = std::stoi(need_val("--max-k"));
        } else if (a == "--max-ext") {
            cfg.max_ext_entries = std::stoull(need_val("--max-ext"));
        } else if (a == "--out-csv") {
            out_csv = need_val("--out-csv");
        } else if (a == "--out-dir") {
            out_dir = need_val("--out-dir");
        } else if (a == "--no-chaining") {
            cfg.enable_chaining = false;
        } else if (a == "--no-dynamic") {
            cfg.enable_dynamic_bank = false;
        } else if (a == "--no-exact-div") {
            cfg.enable_exact_div = false;
        } else if (a == "--quiet") {
            quiet = true;
        } else {
            std::cerr << "Unknown flag: " << a << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (puzzles_path.empty()) {
        std::cerr << "Error: --puzzles is required.\n";
        print_usage(argv[0]);
        return 2;
    }

    auto all_puzzles = bigbank::load_puzzles_multi(puzzles_path);
    std::vector<santa2026::Puzzle> work;
    if (!ids_spec.empty()) {
        auto id_list = bigbank::load_id_filter(ids_spec, scored_only);
        std::unordered_set<std::string> keep(id_list.begin(), id_list.end());
        for (auto& pz : all_puzzles) {
            if (keep.count(pz.id)) work.push_back(std::move(pz));
        }
    } else {
        work = std::move(all_puzzles);
    }

    if (work.empty()) {
        std::cerr << "No puzzles matched.\n";
        return 1;
    }

    const int n_work = static_cast<int>(work.size());
    std::vector<bigbank::SolutionRow> rows(n_work);
    std::vector<bbv2::SolveStats> stats(n_work);
    std::atomic<int> next_idx{0};
    std::atomic<int> invalid_count{0};
    std::mutex io_mtx;

    const auto wall_t0 = std::chrono::steady_clock::now();
    const int n_threads = std::min(threads, n_work);

    auto worker = [&]() {
        while (true) {
            int idx = next_idx.fetch_add(1);
            if (idx >= n_work) break;

            const auto& pz = work[idx];
            bbv2::SolveStats st;
            auto prog = bbv2::solve_puzzle_bigbank_v2(pz, cfg, &st);
            auto vr = santa2026::verify_program(pz, prog, true);

            rows[idx].id = pz.id;
            rows[idx].program = std::move(prog);
            rows[idx].length = static_cast<int>(rows[idx].program.size());
            rows[idx].valid = vr.valid;
            stats[idx] = st;

            if (!vr.valid) invalid_count.fetch_add(1);
            if (!out_dir.empty()) bigbank::write_per_puzzle_json(out_dir, rows[idx], vr);

            if (!quiet) {
                std::lock_guard<std::mutex> lk(io_mtx);
                std::printf(
                    "%-12s | ops=%3d (%5.2f/T) | v=%d | K=%2d | U2=%6zu Ext=%7zu | eval=%3d | "
                    "dyn=-%d(p%d/v%d) | pk=%2d | D=%d QR1=%d QR2=%d H=%d ED=%d B=%d Ch=%d | %.2fs%s\n",
                    pz.id.c_str(), rows[idx].length,
                    static_cast<double>(rows[idx].length) /
                        std::max(1.0, static_cast<double>(pz.targets.size())),
                    vr.valid ? 1 : 0, st.bank_K, st.best_u2_size, st.best_ext_size, st.bank_evals,
                    st.dynamic_gain, st.promotions, st.pivots, vr.peak_live_regs,
                    st.method_counts[static_cast<int>(bbv2::MethodTag::Direct)],
                    st.method_counts[static_cast<int>(bbv2::MethodTag::SortedQR1)],
                    st.method_counts[static_cast<int>(bbv2::MethodTag::SortedQR2)],
                    st.method_counts[static_cast<int>(bbv2::MethodTag::Horner2L)],
                    st.method_counts[static_cast<int>(bbv2::MethodTag::ExactDiv)],
                    st.method_counts[static_cast<int>(bbv2::MethodTag::Beam)],
                    st.method_counts[static_cast<int>(bbv2::MethodTag::Chained)],
                    st.elapsed_sec,
                    vr.valid ? "" : (" ERR: " + vr.error).c_str());
                std::fflush(stdout);
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    const double wall_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();
    long long total_ops = 0;
    long long total_targets = 0;
    std::array<int, 9> agg_methods{};
    for (int i = 0; i < n_work; ++i) {
        total_ops += rows[i].length;
        total_targets += static_cast<long long>(work[i].targets.size());
        for (int m = 0; m < 9; ++m) agg_methods[m] += stats[i].method_counts[m];
    }

    if (!out_csv.empty()) bigbank::write_submission_csv(out_csv, rows);

    std::printf(
        "SUMMARY: puzzles=%d valid=%d/%d total_ops=%lld targets=%lld ops/T=%.4f wall=%.2fs | "
        "Methods[D=%d QR1=%d QR2=%d H2L=%d ED=%d Beam=%d Ch=%d FB=%d]\n",
        n_work, n_work - invalid_count.load(), n_work, total_ops, total_targets,
        static_cast<double>(total_ops) / std::max(1LL, total_targets), wall_sec,
        agg_methods[static_cast<int>(bbv2::MethodTag::Direct)],
        agg_methods[static_cast<int>(bbv2::MethodTag::SortedQR1)],
        agg_methods[static_cast<int>(bbv2::MethodTag::SortedQR2)],
        agg_methods[static_cast<int>(bbv2::MethodTag::Horner2L)],
        agg_methods[static_cast<int>(bbv2::MethodTag::ExactDiv)],
        agg_methods[static_cast<int>(bbv2::MethodTag::Beam)],
        agg_methods[static_cast<int>(bbv2::MethodTag::Chained)],
        agg_methods[static_cast<int>(bbv2::MethodTag::Fallback)]);

    return invalid_count.load() == 0 ? 0 : 1;
}
