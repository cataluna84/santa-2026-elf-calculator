// Clean-room C++20 CLI for StructSolver v6.
// Compiles with zero warnings under:
//   g++ -O3 -std=c++20 -Wall -Wextra -Wpedantic -pthread -I../include -I../scheduler

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../include/verifier.hpp"
#include "portfolio_v6.hpp"

namespace fs = std::filesystem;

static std::vector<int64_t> parse_int_list(const std::string& s) {
    std::vector<int64_t> out;
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        while (i < n && !(std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == '-')) ++i;
        if (i >= n) break;
        bool neg = false;
        if (s[i] == '-') { neg = true; ++i; }
        if (i >= n || !std::isdigit(static_cast<unsigned char>(s[i]))) continue;
        int64_t v = 0;
        while (i < n && std::isdigit(static_cast<unsigned char>(s[i]))) {
            v = v * 10 + (s[i] - '0');
            ++i;
        }
        out.push_back(neg ? -v : v);
    }
    return out;
}

static std::vector<std::string> parse_csv_row(const std::string& line) {
    std::vector<std::string> cols;
    std::string cur;
    bool in_quotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '\r') continue;
        if (in_quotes) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    cur.push_back('"');
                    ++i;
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push_back(c);
            }
        } else {
            if (c == '"') in_quotes = true;
            else if (c == ',') { cols.push_back(cur); cur.clear(); }
            else cur.push_back(c);
        }
    }
    cols.push_back(cur);
    return cols;
}

struct PuzzleRow {
    santa2026::Puzzle puzzle;
    std::string family;
};

static void load_puzzles_csv(const std::string& path,
                             std::vector<PuzzleRow>& out,
                             std::unordered_set<std::string>& seen_ids) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "ERROR: cannot open puzzles CSV: " << path << "\n";
        std::exit(1);
    }
    std::string header_line;
    if (!std::getline(in, header_line)) return;
    auto hdr = parse_csv_row(header_line);
    int idx_id = -1, idx_starts = -1, idx_targets = -1, idx_lim = -1, idx_regs = -1, idx_fam = -1;
    for (int i = 0; i < static_cast<int>(hdr.size()); ++i) {
        if (hdr[i] == "id") idx_id = i;
        else if (hdr[i] == "starting_values") idx_starts = i;
        else if (hdr[i] == "targets") idx_targets = i;
        else if (hdr[i] == "value_limit") idx_lim = i;
        else if (hdr[i] == "registers") idx_regs = i;
        else if (hdr[i] == "family") idx_fam = i;
    }
    if (idx_id < 0 || idx_starts < 0 || idx_targets < 0 || idx_lim < 0) {
        std::cerr << "ERROR: missing required columns in " << path << "\n";
        std::exit(1);
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (static_cast<int>(cols.size()) <= std::max({idx_id, idx_starts, idx_targets, idx_lim})) continue;
        std::string pid = cols[static_cast<size_t>(idx_id)];
        if (!seen_ids.insert(pid).second) continue;
        PuzzleRow row;
        row.puzzle.id = pid;
        row.puzzle.starting_values = parse_int_list(cols[static_cast<size_t>(idx_starts)]);
        row.puzzle.targets = parse_int_list(cols[static_cast<size_t>(idx_targets)]);
        row.puzzle.value_limit = std::stoll(cols[static_cast<size_t>(idx_lim)]);
        row.puzzle.registers = (idx_regs >= 0 && idx_regs < static_cast<int>(cols.size()))
                                   ? std::stoi(cols[static_cast<size_t>(idx_regs)])
                                   : santa2026::kDefaultRegisters;
        if (idx_fam >= 0 && idx_fam < static_cast<int>(cols.size())) {
            row.family = cols[static_cast<size_t>(idx_fam)];
        }
        out.push_back(std::move(row));
    }
}

static std::unordered_set<std::string> load_id_filter(const std::string& arg) {
    std::unordered_set<std::string> ids;
    if (arg.empty()) return ids;
    std::error_code ec;
    if (arg.size() < 240 && fs::exists(arg, ec)) {
        std::ifstream in(arg);
        std::stringstream ss;
        ss << in.rdbuf();
        std::string content = ss.str();
        if (arg.size() >= 5 && arg.substr(arg.size() - 5) == ".json") {
            size_t pos = 0;
            while (true) {
                pos = content.find("\"id\"", pos);
                if (pos == std::string::npos) break;
                size_t colon = content.find(':', pos + 4);
                size_t q1 = (colon != std::string::npos) ? content.find('"', colon + 1) : std::string::npos;
                size_t q2 = (q1 != std::string::npos) ? content.find('"', q1 + 1) : std::string::npos;
                if (q2 == std::string::npos) break;
                ids.insert(content.substr(q1 + 1, q2 - q1 - 1));
                pos = q2 + 1;
            }
            if (ids.empty()) {
                size_t p = 0;
                while (true) {
                    size_t q1 = content.find('"', p);
                    size_t q2 = (q1 != std::string::npos) ? content.find('"', q1 + 1) : std::string::npos;
                    if (q2 == std::string::npos) break;
                    std::string tok = content.substr(q1 + 1, q2 - q1 - 1);
                    if (!tok.empty()) ids.insert(tok);
                    p = q2 + 1;
                }
            }
        } else {
            std::istringstream ls(content);
            std::string tok;
            while (ls >> tok) {
                if (!tok.empty()) ids.insert(tok);
            }
        }
    } else {
        std::stringstream ss(arg);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) ids.insert(item);
        }
    }
    return ids;
}

static std::unordered_map<std::string, std::vector<santa2026::Instruction>> load_init_csv(
    const std::string& path) {
    std::unordered_map<std::string, std::vector<santa2026::Instruction>> out;
    if (path.empty()) return out;
    std::ifstream in(path);
    if (!in) {
        std::cerr << "ERROR: cannot open init CSV: " << path << "\n";
        std::exit(1);
    }
    std::string header_line;
    if (!std::getline(in, header_line)) return out;
    auto hdr = parse_csv_row(header_line);
    int idx_id = -1, idx_prog = -1;
    for (int i = 0; i < static_cast<int>(hdr.size()); ++i) {
        if (hdr[i] == "id") idx_id = i;
        else if (hdr[i] == "program") idx_prog = i;
    }
    if (idx_id < 0 || idx_prog < 0) {
        std::cerr << "ERROR: missing id/program columns in init CSV: " << path << "\n";
        std::exit(1);
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (static_cast<int>(cols.size()) <= std::max(idx_id, idx_prog)) continue;
        std::vector<santa2026::Instruction> prog;
        std::string err;
        if (santa2026::parse_program_json(cols[static_cast<size_t>(idx_prog)], prog, err) && !prog.empty()) {
            out[cols[static_cast<size_t>(idx_id)]] = std::move(prog);
        }
    }
    return out;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') out.append("\\n");
        else out.push_back(c);
    }
    return out;
}

static void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0 << " [options]\n"
              << "  --puzzles <csv[,csv2]>   Input puzzle CSV(s) (required)\n"
              << "  --init-csv <csv>         Optional warm-start submission CSV for Module D grafting\n"
              << "  --out-csv <csv>          Write submission CSV (id,program)\n"
              << "  --out-dir <dir>          Optional per-puzzle <id>.json output directory\n"
              << "  --out-stats <json>       Optional per-puzzle module attribution stats JSON\n"
              << "  --ids <file|json|csv>    Optional puzzle ID filter\n"
              << "  --threads <N>            Worker threads (default: 4)\n"
              << "  --budget-ms <ms>         Per-puzzle time budget in ms (default: 30000)\n"
              << "  --seed <u64>             RNG seed (default: 42)\n"
              << "  --verbose                Verbose candidate logging\n";
}

int main(int argc, char** argv) {
    std::string puzzles_arg;
    std::string init_csv;
    std::string out_csv;
    std::string out_dir;
    std::string out_stats;
    std::string ids_arg;
    int threads = 4;
    double budget_ms = 30000.0;
    uint64_t seed = 42;
    bool verbose = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing argument for " << flag << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--puzzles") puzzles_arg = need(a);
        else if (a == "--init-csv") init_csv = need(a);
        else if (a == "--out-csv") out_csv = need(a);
        else if (a == "--out-dir") out_dir = need(a);
        else if (a == "--out-stats") out_stats = need(a);
        else if (a == "--ids") ids_arg = need(a);
        else if (a == "--threads") threads = std::max(1, std::stoi(need(a)));
        else if (a == "--budget-ms") budget_ms = std::stod(need(a));
        else if (a == "--seed") seed = std::stoull(need(a));
        else if (a == "--verbose") verbose = true;
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else { std::cerr << "Unknown option: " << a << "\n"; print_usage(argv[0]); return 1; }
    }

    if (puzzles_arg.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    std::vector<PuzzleRow> all_rows;
    std::unordered_set<std::string> seen_ids;
    {
        std::stringstream ss(puzzles_arg);
        std::string p;
        while (std::getline(ss, p, ',')) {
            if (!p.empty()) load_puzzles_csv(p, all_rows, seen_ids);
        }
    }

    auto id_filter = load_id_filter(ids_arg);
    std::vector<PuzzleRow> work;
    for (auto& r : all_rows) {
        if (!id_filter.empty() && !id_filter.count(r.puzzle.id)) continue;
        work.push_back(std::move(r));
    }
    if (work.empty()) {
        std::cerr << "No puzzles matched!\n";
        return 1;
    }

    auto init_progs = load_init_csv(init_csv);

    if (!out_dir.empty()) fs::create_directories(out_dir);
    if (!out_csv.empty()) {
        fs::path p(out_csv);
        if (p.has_parent_path()) fs::create_directories(p.parent_path());
    }
    if (!out_stats.empty()) {
        fs::path p(out_stats);
        if (p.has_parent_path()) fs::create_directories(p.parent_path());
    }

    const size_t N = work.size();
    std::vector<struct_v6::SolveOutput> outputs(N);
    std::atomic<size_t> next_idx{0};
    auto t_start = std::chrono::steady_clock::now();

    const int n_workers = std::min<int>(threads, static_cast<int>(N));
    std::vector<std::thread> pool_threads;
    pool_threads.reserve(static_cast<size_t>(n_workers));

    for (int w = 0; w < n_workers; ++w) {
        pool_threads.emplace_back([&]() {
            while (true) {
                size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= N) break;
                const std::vector<santa2026::Instruction>* init_ptr = nullptr;
                auto it = init_progs.find(work[i].puzzle.id);
                if (it != init_progs.end()) init_ptr = &it->second;
                outputs[i] = struct_v6::solve_puzzle_v6(
                    work[i].puzzle, budget_ms, seed + i * 1315423911ULL, verbose, init_ptr);
            }
        });
    }
    for (auto& th : pool_threads) th.join();

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    int valid_cnt = 0;
    int64_t total_ops = 0;
    int64_t total_warm = 0;
    int64_t total_targets = 0;
    int max_peak = 0;
    int strict_wins = 0;
    int64_t net_delta = 0;
    std::map<std::string, int> by_mod;
    std::map<std::string, int> by_strat;

    std::ofstream csv_out;
    if (!out_csv.empty()) {
        csv_out.open(out_csv);
        csv_out << "id,program\n";
    }
    std::ofstream stats_out;
    if (!out_stats.empty()) {
        stats_out.open(out_stats);
        stats_out << "[\n";
    }

    for (size_t i = 0; i < N; ++i) {
        const auto& p = work[i].puzzle;
        const auto& r = outputs[i].best;
        const auto& tm = outputs[i].telemetry;

        if (!r.valid) {
            std::cerr << "FAILED puzzle " << p.id << ": " << r.error << "\n";
            continue;
        }
        ++valid_cnt;
        total_ops += r.ops;
        total_targets += static_cast<int64_t>(p.targets.size());
        max_peak = std::max(max_peak, r.peak_regs);
        by_mod[r.module]++;
        by_strat[r.strategy]++;

        if (tm.warm_init_ops > 0) {
            total_warm += tm.warm_init_ops;
            int d = r.ops - tm.warm_init_ops;
            net_delta += d;
            if (d < 0) ++strict_wins;
        }

        std::string prog_json = santa2026::serialize_program(r.program);
        if (!out_dir.empty()) {
            std::ofstream jf(fs::path(out_dir) / (p.id + ".json"));
            jf << "{\"id\":\"" << p.id << "\",\"strategy\":\"" << json_escape(r.strategy)
               << "\",\"module\":\"" << json_escape(r.module)
               << "\",\"length\":" << r.ops << ",\"peak_live_regs\":" << r.peak_regs
               << ",\"program\":" << prog_json << "}\n";
        }
        if (csv_out.is_open()) {
            csv_out << p.id << ",\"";
            for (char c : prog_json) {
                if (c == '"') csv_out << "\"\"";
                else csv_out << c;
            }
            csv_out << "\"\n";
        }
        if (stats_out.is_open()) {
            if (i > 0) stats_out << ",\n";
            stats_out << "  {\"id\":\"" << p.id
                      << "\",\"n_targets\":" << tm.n_targets
                      << ",\"warm_init_ops\":" << tm.warm_init_ops
                      << ",\"warm_init_peak\":" << tm.warm_init_peak
                      << ",\"best_ops\":" << tm.best_ops
                      << ",\"best_peak\":" << tm.best_peak
                      << ",\"delta\":" << (tm.warm_init_ops > 0 ? (tm.best_ops - tm.warm_init_ops) : 0)
                      << ",\"best_strategy\":\"" << json_escape(tm.best_strategy) << "\""
                      << ",\"best_module\":\"" << json_escape(tm.best_module) << "\""
                      << ",\"cold_vac_est\":" << tm.cold_vac_est
                      << ",\"cold_lll_est\":" << tm.cold_lll_est
                      << ",\"cold_euc_est\":" << tm.cold_euc_est
                      << ",\"best_cold_ops\":" << tm.best_cold_ops
                      << ",\"vac_div_ops\":" << tm.vac_div_ops
                      << ",\"vac_gcd_shortcuts\":" << tm.vac_gcd_shortcuts
                      << ",\"lll_bin_used\":" << tm.lll_bin_used
                      << ",\"lll_tern_used\":" << tm.lll_tern_used
                      << ",\"lll_div_used\":" << tm.lll_div_used
                      << ",\"euc_hubs_used\":" << tm.euc_hubs_used
                      << ",\"euc_qdiff_used\":" << tm.euc_qdiff_used
                      << ",\"hidden_gen_explained\":" << tm.hidden_gen_explained
                      << ",\"elapsed_ms\":" << std::fixed << std::setprecision(1) << tm.elapsed_ms
                      << "}";
        }
    }
    if (stats_out.is_open()) {
        stats_out << "\n]\n";
    }

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== C++20 struct_solver_v6 SUMMARY ===\n";
    std::cout << "Puzzles: " << valid_cnt << "/" << N
              << " VALID | Total Ops: " << total_ops
              << " | Targets: " << total_targets
              << " | Ops/T: " << (total_targets > 0 ? static_cast<double>(total_ops) / total_targets : 0.0)
              << " | MaxPeak: " << max_peak
              << " | Wall: " << wall_s << "s (" << n_workers << " threads)\n";
    if (total_warm > 0) {
        std::cout << "Warm Baseline: " << total_warm
                  << " | Net Delta: " << net_delta
                  << " | Strict Wins: " << strict_wins << "/" << valid_cnt << "\n";
    }
    std::cout << "Winning Modules:\n";
    for (const auto& [m, c] : by_mod) {
        std::cout << "  " << std::left << std::setw(20) << m << ": " << c << "\n";
    }
    std::cout << "Winning Strategies:\n";
    for (const auto& [s, c] : by_strat) {
        std::cout << "  " << std::left << std::setw(32) << s << ": " << c << "\n";
    }
    return (valid_cnt == static_cast<int>(N)) ? 0 : 2;
}
