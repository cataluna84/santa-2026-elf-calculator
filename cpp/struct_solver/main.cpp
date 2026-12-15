#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../include/verifier.hpp"
#include "portfolio.hpp"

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
            if (c == '"') {
                in_quotes = true;
            } else if (c == ',') {
                cols.push_back(cur);
                cur.clear();
            } else {
                cur.push_back(c);
            }
        }
    }
    cols.push_back(cur);
    return cols;
}

struct PuzzleRow {
    santa2026::Puzzle puzzle;
    std::string family;
    std::string tier;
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
    int idx_id = -1, idx_starts = -1, idx_targets = -1, idx_lim = -1, idx_regs = -1;
    int idx_fam = -1, idx_tier = -1;
    for (int i = 0; i < static_cast<int>(hdr.size()); ++i) {
        if (hdr[i] == "id") idx_id = i;
        else if (hdr[i] == "starting_values") idx_starts = i;
        else if (hdr[i] == "targets") idx_targets = i;
        else if (hdr[i] == "value_limit") idx_lim = i;
        else if (hdr[i] == "registers") idx_regs = i;
        else if (hdr[i] == "family") idx_fam = i;
        else if (hdr[i] == "design_tier") idx_tier = i;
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
        std::string pid = cols[idx_id];
        if (!seen_ids.insert(pid).second) continue;
        PuzzleRow row;
        row.puzzle.id = pid;
        row.puzzle.starting_values = parse_int_list(cols[idx_starts]);
        row.puzzle.targets = parse_int_list(cols[idx_targets]);
        row.puzzle.value_limit = std::stoll(cols[idx_lim]);
        row.puzzle.registers = (idx_regs >= 0 && idx_regs < static_cast<int>(cols.size()))
                                   ? std::stoi(cols[idx_regs])
                                   : santa2026::kDefaultRegisters;
        if (idx_fam >= 0 && idx_fam < static_cast<int>(cols.size())) row.family = cols[idx_fam];
        if (idx_tier >= 0 && idx_tier < static_cast<int>(cols.size())) row.tier = cols[idx_tier];
        out.push_back(std::move(row));
    }
}

// Parse --ids argument: either a dev40.json file (containing "id": "..." entries) or comma/newline list.
static std::unordered_set<std::string> load_id_filter(const std::string& arg,
                                                      std::unordered_map<std::string, std::string>& fam_hints) {
    std::unordered_set<std::string> ids;
    if (arg.empty()) return ids;

    std::error_code ec;
    if (arg.size() < 240 && fs::exists(arg, ec)) {
        std::ifstream in(arg);
        std::stringstream ss;
        ss << in.rdbuf();
        std::string content = ss.str();

        if (arg.size() >= 5 && arg.substr(arg.size() - 5) == ".json") {
            // Simple robust extraction of "id": "..." and optional nearby "family": "..."
            size_t pos = 0;
            while (true) {
                pos = content.find("\"id\"", pos);
                if (pos == std::string::npos) break;
                size_t colon = content.find(':', pos + 4);
                if (colon == std::string::npos) break;
                size_t q1 = content.find('"', colon + 1);
                if (q1 == std::string::npos) break;
                size_t q2 = content.find('"', q1 + 1);
                if (q2 == std::string::npos) break;
                std::string pid = content.substr(q1 + 1, q2 - q1 - 1);
                ids.insert(pid);
                // Look ahead slightly for "family": "..."
                size_t next_brace = content.find('}', q2);
                size_t fpos = content.find("\"family\"", q2);
                if (fpos != std::string::npos && (next_brace == std::string::npos || fpos < next_brace)) {
                    size_t fc = content.find(':', fpos + 8);
                    size_t fq1 = (fc != std::string::npos) ? content.find('"', fc + 1) : std::string::npos;
                    size_t fq2 = (fq1 != std::string::npos) ? content.find('"', fq1 + 1) : std::string::npos;
                    if (fq2 != std::string::npos) {
                        fam_hints[pid] = content.substr(fq1 + 1, fq2 - fq1 - 1);
                    }
                }
                pos = q2 + 1;
            }
            if (ids.empty()) {
                // Fallback: plain JSON string array ["scored_0001", ...]
                size_t p = 0;
                while (true) {
                    size_t q1 = content.find('"', p);
                    if (q1 == std::string::npos) break;
                    size_t q2 = content.find('"', q1 + 1);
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
        if (santa2026::parse_program_json(cols[idx_prog], prog, err) && !prog.empty()) {
            out[cols[idx_id]] = std::move(prog);
        }
    }
    return out;
}

static void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0 << " [options]\n"
              << "  --puzzles <csv[,csv2]>   Input puzzle CSV(s) (required)\n"
              << "  --init-csv <csv>         Optional warm-start submission CSV for v5 mixed/hybrid recomb\n"
              << "  --out-dir <dir>          Write per-puzzle <id>.json files\n"
              << "  --out-csv <csv>          Write submission CSV (id,program)\n"
              << "  --out-topk <jsonl>       Write diverse top-K lineages JSONL for CP-SAT recomb\n"
              << "  --top-k <K>              Number of diverse lineages per puzzle (default: 4 if --out-topk else 1)\n"
              << "  --ids <json|file|csv>    Optional puzzle ID filter (supports dev40.json)\n"
              << "  --threads <N>            OpenMP threads (default: 3)\n"
              << "  --budget-ms <ms>         Per-puzzle time budget in ms (default: 500)\n"
              << "  --seed <u64>             RNG seed (default: 42)\n";
}

int main(int argc, char** argv) {
    std::string puzzles_arg;
    std::string init_csv;
    std::string out_dir;
    std::string out_csv;
    std::string out_topk;
    std::string ids_arg;
    int threads = 3;
    int top_k = 0;
    double budget_ms = 500.0;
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
        else if (a == "--out-dir") out_dir = need(a);
        else if (a == "--out-csv") out_csv = need(a);
        else if (a == "--out-topk") out_topk = need(a);
        else if (a == "--top-k") top_k = std::max(1, std::stoi(need(a)));
        else if (a == "--ids") ids_arg = need(a);
        else if (a == "--threads") threads = std::max(1, std::stoi(need(a)));
        else if (a == "--budget-ms") budget_ms = std::stod(need(a));
        else if (a == "--seed") seed = std::stoull(need(a));
        else if (a == "--verbose") verbose = true;
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown option: " << a << "\n";
            print_usage(argv[0]);
            return 1;
        }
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

    std::unordered_map<std::string, std::string> fam_hints;
    auto id_filter = load_id_filter(ids_arg, fam_hints);

    std::vector<PuzzleRow> work;
    work.reserve(all_rows.size());
    for (auto& r : all_rows) {
        if (!id_filter.empty() && !id_filter.count(r.puzzle.id)) continue;
        if (r.family.empty() && fam_hints.count(r.puzzle.id)) {
            r.family = fam_hints[r.puzzle.id];
        }
        work.push_back(std::move(r));
    }

    if (work.empty()) {
        std::cerr << "No puzzles matched!\n";
        return 1;
    }

    if (!out_dir.empty()) {
        fs::create_directories(out_dir);
    }
    if (!out_csv.empty()) {
        fs::path cp(out_csv);
        if (cp.has_parent_path()) fs::create_directories(cp.parent_path());
    }
    if (!out_topk.empty()) {
        fs::path tp(out_topk);
        if (tp.has_parent_path()) fs::create_directories(tp.parent_path());
    }
    const int eff_top_k = (top_k > 0) ? top_k : (out_topk.empty() ? 1 : 4);

    auto init_progs = load_init_csv(init_csv);

    const size_t N = work.size();
    std::vector<struct_solver::CompiledProgram> results(N);
    std::vector<std::vector<struct_solver::CompiledProgram>> topk_results(N);

#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif

    auto t_start = std::chrono::steady_clock::now();

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1)
#endif
    for (size_t i = 0; i < N; ++i) {
        const std::vector<santa2026::Instruction>* init_ptr = nullptr;
        auto it_init = init_progs.find(work[i].puzzle.id);
        if (it_init != init_progs.end()) init_ptr = &it_init->second;
        auto vec = struct_solver::solve_puzzle_portfolio_topk(
            work[i].puzzle, budget_ms, seed + i * 1315423911ULL, eff_top_k, verbose, init_ptr);
        if (!vec.empty()) results[i] = vec[0];
        if (!out_topk.empty()) topk_results[i] = std::move(vec);
    }

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    // Verify all results, write outputs, and print summary
    int valid_cnt = 0;
    int64_t total_ops = 0;
    int64_t total_targets = 0;
    int max_peak = 0;
    int peak_48_cnt = 0;

    struct FamAgg {
        int n = 0;
        int64_t ops = 0;
        int64_t nt = 0;
        int max_pk = 0;
    };
    std::map<std::string, FamAgg> by_fam;
    std::map<std::string, int> by_strat;

    std::ofstream csv_out;
    if (!out_csv.empty()) {
        csv_out.open(out_csv);
        csv_out << "id,program\n";
    }
    std::ofstream topk_out;
    if (!out_topk.empty()) {
        topk_out.open(out_topk);
    }

    for (size_t i = 0; i < N; ++i) {
        const auto& p = work[i].puzzle;
        const auto& r = results[i];
        if (!r.valid) {
            std::cerr << "FAILED puzzle " << p.id << ": " << r.error << "\n";
            continue;
        }
        ++valid_cnt;
        total_ops += r.ops;
        total_targets += static_cast<int64_t>(p.targets.size());
        max_peak = std::max(max_peak, r.peak_regs);
        if (r.peak_regs >= p.registers) ++peak_48_cnt;

        std::string fam = work[i].family.empty() ? "unknown" : work[i].family;
        auto& fa = by_fam[fam];
        fa.n++;
        fa.ops += r.ops;
        fa.nt += static_cast<int64_t>(p.targets.size());
        fa.max_pk = std::max(fa.max_pk, r.peak_regs);
        by_strat[r.strategy]++;

        std::string prog_json = santa2026::serialize_program(r.program);

        if (!out_dir.empty()) {
            std::ofstream jf(fs::path(out_dir) / (p.id + ".json"));
            jf << "{\"id\":\"" << p.id << "\",\"strategy\":\"" << r.strategy
               << "\",\"length\":" << r.ops << ",\"peak_live_regs\":" << r.peak_regs
               << ",\"program\":" << prog_json << "}\n";
        }
        if (csv_out.is_open()) {
            // Escape quotes for CSV field
            csv_out << p.id << ",\"";
            for (char c : prog_json) {
                if (c == '"') csv_out << "\"\"";
                else csv_out << c;
            }
            csv_out << "\"\n";
        }
        if (topk_out.is_open()) {
            topk_out << "{\"id\":\"" << p.id << "\",\"candidates\":[";
            bool first_c = true;
            for (const auto& cand : topk_results[i]) {
                if (!cand.valid) continue;
                if (!first_c) topk_out << ",";
                first_c = false;
                topk_out << "{\"strategy\":\"" << cand.strategy
                         << "\",\"length\":" << cand.ops
                         << ",\"peak_live_regs\":" << cand.peak_regs
                         << ",\"program\":" << santa2026::serialize_program(cand.program) << "}";
            }
            topk_out << "]}\n";
        }
    }

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== C++20 struct_solver SUMMARY ===\n";
    std::cout << "Puzzles: " << valid_cnt << "/" << N
              << " VALID | Total Ops: " << total_ops
              << " | Targets: " << total_targets
              << " | Ops/T: " << (total_targets > 0 ? static_cast<double>(total_ops) / total_targets : 0.0)
              << " | MaxPeak: " << max_peak << " (at_48=" << peak_48_cnt << ")"
              << " | Wall: " << wall_s << "s (" << threads << " threads)\n";

    if (by_fam.size() > 1 || by_fam.find("unknown") == by_fam.end()) {
        std::cout << "\nPer-Family Breakdown:\n";
        for (const auto& [fam, fa] : by_fam) {
            std::cout << "  " << std::left << std::setw(15) << fam
                      << " n=" << std::right << std::setw(4) << fa.n
                      << " nT=" << std::setw(5) << fa.nt
                      << " ops=" << std::setw(7) << fa.ops
                      << " ops/T=" << std::setw(6) << (fa.nt > 0 ? static_cast<double>(fa.ops) / fa.nt : 0.0)
                      << " max_peak=" << fa.max_pk << "\n";
        }
    }

    std::cout << "\nWinning Strategies:\n";
    for (const auto& [st, cnt] : by_strat) {
        std::cout << "  " << std::left << std::setw(28) << st << ": " << cnt << "\n";
    }

    return (valid_cnt == static_cast<int>(N)) ? 0 : 2;
}
