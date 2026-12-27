// Clean-room C++20 CLI for Wave 44A D3-TwoPointer-MITM Synthesizer
// Supports Arm 1 (Cold-to-End) and Arm 2 (Macro-Suffix LNS on Head) with strict verification.

#include <algorithm>
#include <cctype>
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

#include "solver.hpp"
#include "verifier.hpp"

namespace {

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool in_quotes = false;
    for (std::size_t i = 0U; i < line.size(); ++i) {
        const char c = line[i];
        if (in_quotes) {
            if (c == '"') {
                if (i + 1U < line.size() && line[i + 1U] == '"') {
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
                fields.push_back(cur);
                cur.clear();
            } else if (c != '\r') {
                cur.push_back(c);
            }
        }
    }
    fields.push_back(cur);
    return fields;
}

std::vector<int64_t> parse_int_array(const std::string& s) {
    std::vector<int64_t> out;
    std::size_t i = 0U;
    while (i < s.size()) {
        while (i < s.size() && !(std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == '-')) ++i;
        if (i >= s.size()) break;
        bool neg = false;
        if (s[i] == '-') {
            neg = true;
            ++i;
        }
        int64_t v = 0;
        bool any = false;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            v = v * 10 + (s[i] - '0');
            any = true;
            ++i;
        }
        if (any) out.push_back(neg ? -v : v);
    }
    return out;
}

std::vector<santa2026::Puzzle> load_puzzles_csv(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::cerr << "Failed to open puzzles CSV: " << path << "\n";
        std::exit(2);
    }
    std::string header_line;
    if (!std::getline(ifs, header_line)) return {};
    const auto headers = split_csv_line(header_line);
    std::unordered_map<std::string, std::size_t> col;
    for (std::size_t i = 0U; i < headers.size(); ++i) {
        col[headers[i]] = i;
    }

    auto get_col = [&](const std::vector<std::string>& row, const std::string& name) -> std::string {
        auto it = col.find(name);
        if (it == col.end() || it->second >= row.size()) return "";
        return row[it->second];
    };

    std::vector<santa2026::Puzzle> puzzles;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        const auto row = split_csv_line(line);
        const std::string id = get_col(row, "id");
        if (id.empty()) continue;
        santa2026::Puzzle p{};
        p.id = id;
        p.starting_values = parse_int_array(get_col(row, "starting_values"));
        p.targets = parse_int_array(get_col(row, "targets"));
        const std::string lim_s = get_col(row, "value_limit");
        if (!lim_s.empty()) p.value_limit = std::stoll(lim_s);
        const std::string reg_s = get_col(row, "registers");
        p.registers = reg_s.empty() ? santa2026::kDefaultRegisters : std::stoi(reg_s);
        puzzles.push_back(std::move(p));
    }
    return puzzles;
}

std::unordered_map<std::string, std::string> load_programs_csv(const std::string& path) {
    std::unordered_map<std::string, std::string> out;
    if (path.empty()) return out;
    std::ifstream ifs(path);
    if (!ifs) {
        std::cerr << "Failed to open init CSV: " << path << "\n";
        std::exit(2);
    }
    std::string line;
    std::getline(ifs, line);  // skip header
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        const auto row = split_csv_line(line);
        if (row.size() >= 2U && !row[0].empty()) {
            out[row[0]] = row[1];
        }
    }
    return out;
}

std::string serialize_program_json(const std::vector<santa2026::Instruction>& prog) {
    std::string s;
    s.reserve(prog.size() * 16U + 4U);
    s.push_back('[');
    for (std::size_t i = 0U; i < prog.size(); ++i) {
        if (i > 0U) s.push_back(',');
        s.append("[\"");
        s.push_back(prog[i].op);
        s.append("\",");
        s.append(std::to_string(prog[i].i));
        s.push_back(',');
        s.append(std::to_string(prog[i].j));
        s.push_back(',');
        s.append(std::to_string(prog[i].d));
        s.push_back(']');
    }
    s.push_back(']');
    return s;
}

std::string csv_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4U);
    out.push_back('"');
    for (char c : s) {
        if (c == '"') out.append("\"\"");
        else out.push_back(c);
    }
    out.push_back('"');
    return out;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4U);
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (c == '\n') {
            out.append("\\n");
        } else {
            out.push_back(c);
        }
    }
    return out;
}

void write_outcome_json(std::ostream& os, const d3_twoptr::RunOutcome& r) {
    os << "{"
       << "\"label\":\"" << json_escape(r.label) << "\","
       << "\"valid\":" << (r.valid ? "true" : "false") << ","
       << "\"cut_pct\":" << r.cut_pct << ","
       << "\"cut_step\":" << r.cut_step << ","
       << "\"prefix_ops_before_dce\":" << r.prefix_ops_before_dce << ","
       << "\"prefix_ops_after_dce\":" << r.prefix_ops_after_dce << ","
       << "\"rem_targets_at_cut\":" << r.rem_targets_at_cut << ","
       << "\"raw_total_ops\":" << r.raw_total_ops << ","
       << "\"final_ops\":" << r.final_ops << ","
       << "\"final_peak_regs\":" << r.final_peak_regs << ","
       << "\"dce_saved_ops\":" << r.dce_saved_ops << ","
       << "\"elapsed_sec\":" << std::fixed << std::setprecision(3) << r.elapsed_sec << ","
       << "\"hist\":{"
       << "\"le4\":" << r.hist.le4 << ","
       << "\"c5\":" << r.hist.c5 << ","
       << "\"c6\":" << r.hist.c6 << ","
       << "\"c7\":" << r.hist.c7 << ","
       << "\"fallback_ops\":" << r.hist.fallback_ops << ","
       << "\"targets_solved\":" << r.hist.targets_solved << ","
       << "\"d3_builds\":" << r.hist.total_steps_built << ","
       << "\"d3_build_ms\":" << std::fixed << std::setprecision(1) << r.hist.d3_build_ms << ","
       << "\"scan_c1_4_ms\":" << r.hist.scan_c1_4_ms << ","
       << "\"scan_c5_ms\":" << r.hist.scan_c5_ms << ","
       << "\"scan_c6_ms\":" << r.hist.scan_c6_ms << ","
       << "\"scan_c7_ms\":" << r.hist.scan_c7_ms << ","
       << "\"max_d2_size\":" << r.hist.max_d2_size << ","
       << "\"max_d3_size\":" << r.hist.max_d3_size
       << "}}";
}

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0 << " [options]\n"
              << "  --puzzles <csv>         Puzzles CSV path\n"
              << "  --init <csv>            Head submission CSV (required for Arm 2)\n"
              << "  --ids <id1,id2,...>     Comma-separated puzzle IDs\n"
              << "  --arm <both|arm1|arm2>  Which arm(s) to run (default: both)\n"
              << "  --cuts <30,40,50,60,70> Comma-separated Arm 2 cut percentages\n"
              << "  --d3-cap <N>            Max raw D3 entries (default: 32000000)\n"
              << "  --cold-seeds <N>        Arm 1 seeds per puzzle (default: 2)\n"
              << "  --threads <N>           OpenMP threads (default: 4)\n"
              << "  --seed <uint64>         Base RNG seed (default: 440012)\n"
              << "  --time-budget <sec>     Per-puzzle wall budget in seconds (default: 420)\n"
              << "  --out-dir <dir>         Output directory for per-puzzle JSON & arm CSVs\n"
              << "  --out-csv <csv>         Best valid candidate CSV across selected arms\n"
              << "  --json-report <file>    Aggregated JSON diagnostics report\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv;
    std::string init_csv;
    std::string ids_arg;
    std::string arm_mode = "both";
    std::string cuts_arg = "30,40,50,60,70";
    std::string out_dir;
    std::string out_csv;
    std::string json_report;

    d3_twoptr::SolverConfig cfg{};

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (arg == "--puzzles") puzzles_csv = need(arg);
        else if (arg == "--init") init_csv = need(arg);
        else if (arg == "--ids") ids_arg = need(arg);
        else if (arg == "--arm") arm_mode = need(arg);
        else if (arg == "--cuts") cuts_arg = need(arg);
        else if (arg == "--d3-cap") cfg.d3_cap = std::stoull(need(arg));
        else if (arg == "--cold-seeds") cfg.cold_seeds = std::max(1, std::stoi(need(arg)));
        else if (arg == "--threads") cfg.num_threads = std::max(1, std::stoi(need(arg)));
        else if (arg == "--seed") cfg.seed = std::stoull(need(arg));
        else if (arg == "--time-budget") cfg.time_budget_sec = std::stod(need(arg));
        else if (arg == "--out-dir") out_dir = need(arg);
        else if (arg == "--out-csv") out_csv = need(arg);
        else if (arg == "--json-report") json_report = need(arg);
        else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (puzzles_csv.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    // Parse cuts
    cfg.cut_pcts.clear();
    {
        std::stringstream ss(cuts_arg);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) cfg.cut_pcts.push_back(std::stoi(tok));
        }
    }

#ifdef _OPENMP
    omp_set_num_threads(cfg.num_threads);
#endif

    const auto all_puzzles = load_puzzles_csv(puzzles_csv);
    std::unordered_map<std::string, santa2026::Puzzle> pmap;
    for (const auto& p : all_puzzles) pmap[p.id] = p;

    std::vector<std::string> selected_ids;
    if (!ids_arg.empty()) {
        std::stringstream ss(ids_arg);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty() && pmap.count(tok) != 0U) selected_ids.push_back(tok);
        }
    } else {
        for (const auto& p : all_puzzles) selected_ids.push_back(p.id);
    }

    const auto head_map = load_programs_csv(init_csv);

    if (!out_dir.empty()) {
        std::filesystem::create_directories(out_dir);
    }

    d3_twoptr::D3Table shared_tbl;
    std::map<std::string, std::string> best_arm1_progs;
    std::map<std::string, std::string> best_arm2_progs;
    std::map<std::string, std::string> best_overall_progs;
    std::vector<std::string> report_entries;

    for (std::size_t pi = 0U; pi < selected_ids.size(); ++pi) {
        const std::string& pid = selected_ids[pi];
        const santa2026::Puzzle& puzzle = pmap.at(pid);

        std::vector<santa2026::Instruction> head_prog;
        santa2026::VerifyResult head_vr{};
        auto hit = head_map.find(pid);
        if (hit != head_map.end()) {
            std::string perr;
            if (santa2026::parse_program_json(hit->second, head_prog, perr)) {
                head_vr = santa2026::verify_program(puzzle, head_prog, true);
            }
        }
        const int head_ops = head_vr.valid ? head_vr.length : -1;
        const int head_pk = head_vr.valid ? head_vr.peak_live_regs : -1;

        std::cout << "[PZ " << (pi + 1U) << "/" << selected_ids.size() << "] " << pid
                  << " head=" << head_ops << "(pk=" << head_pk << ")"
                  << " nS=" << puzzle.starting_values.size()
                  << " nT=" << puzzle.targets.size()
                  << " lim=" << d3_twoptr::bit_len(static_cast<uint64_t>(puzzle.value_limit)) << "b"
                  << std::endl;

        const bool do_arm1 = (arm_mode == "both" || arm_mode == "arm1");
        const bool do_arm2 = (arm_mode == "both" || arm_mode == "arm2") && head_vr.valid;

        const double arm1_budget = do_arm2 ? (cfg.time_budget_sec * 0.30) : cfg.time_budget_sec;
        const double arm2_budget = do_arm1 ? (cfg.time_budget_sec * 0.70) : cfg.time_budget_sec;

        d3_twoptr::SolverConfig pcfg = cfg;
        pcfg.seed = cfg.seed + 100003ULL * static_cast<uint64_t>(pi + 1U);

        std::vector<d3_twoptr::RunOutcome> arm1_runs;
        if (do_arm1) {
            arm1_runs = d3_twoptr::run_arm1_cold(puzzle, shared_tbl, pcfg, arm1_budget);
        }

        std::vector<d3_twoptr::RunOutcome> arm2_runs;
        if (do_arm2) {
            arm2_runs = d3_twoptr::run_arm2_macro_suffix(puzzle, head_prog, shared_tbl, pcfg, arm2_budget);
        }

        auto pick_best = [](const std::vector<d3_twoptr::RunOutcome>& runs) -> const d3_twoptr::RunOutcome* {
            const d3_twoptr::RunOutcome* best = nullptr;
            for (const auto& r : runs) {
                if (!r.valid) continue;
                if (!best || r.final_ops < best->final_ops ||
                    (r.final_ops == best->final_ops && r.final_peak_regs < best->final_peak_regs)) {
                    best = &r;
                }
            }
            return best;
        };

        const auto* b1 = pick_best(arm1_runs);
        const auto* b2 = pick_best(arm2_runs);

        if (b1) best_arm1_progs[pid] = serialize_program_json(b1->program);
        if (b2) best_arm2_progs[pid] = serialize_program_json(b2->program);

        const d3_twoptr::RunOutcome* best_any = nullptr;
        if (b1 && b2) {
            if (b2->final_ops < b1->final_ops ||
                (b2->final_ops == b1->final_ops && b2->final_peak_regs <= b1->final_peak_regs)) {
                best_any = b2;
            } else {
                best_any = b1;
            }
        } else if (b2) {
            best_any = b2;
        } else if (b1) {
            best_any = b1;
        }

        if (best_any) {
            best_overall_progs[pid] = serialize_program_json(best_any->program);
        } else if (head_vr.valid) {
            best_overall_progs[pid] = serialize_program_json(head_prog);
        }

        std::cout << "  -> " << pid
                  << " Head=" << head_ops
                  << " Arm1=" << (b1 ? std::to_string(b1->final_ops) : "NA")
                  << " (pk=" << (b1 ? b1->final_peak_regs : -1) << ")"
                  << " Arm2=" << (b2 ? std::to_string(b2->final_ops) : "NA")
                  << " (pk=" << (b2 ? b2->final_peak_regs : -1)
                  << ", best=" << (b2 ? b2->label : "none")
                  << ", dce_saved=" << (b2 ? b2->dce_saved_ops : 0) << ")";
        if (b2 && head_ops > 0) {
            std::cout << " delta_arm2=" << (b2->final_ops - head_ops);
        }
        std::cout << std::endl;

        std::ostringstream oss;
        oss << "{"
            << "\"id\":\"" << json_escape(pid) << "\","
            << "\"head_ops\":" << head_ops << ","
            << "\"head_peak\":" << head_pk << ","
            << "\"arm1_best_ops\":" << (b1 ? b1->final_ops : -1) << ","
            << "\"arm1_best_peak\":" << (b1 ? b1->final_peak_regs : -1) << ","
            << "\"arm2_best_ops\":" << (b2 ? b2->final_ops : -1) << ","
            << "\"arm2_best_peak\":" << (b2 ? b2->final_peak_regs : -1) << ","
            << "\"arm2_best_label\":\"" << json_escape(b2 ? b2->label : "") << "\","
            << "\"arm1_runs\":[";
        for (std::size_t i = 0U; i < arm1_runs.size(); ++i) {
            if (i > 0U) oss << ",";
            write_outcome_json(oss, arm1_runs[i]);
        }
        oss << "],\"arm2_runs\":[";
        for (std::size_t i = 0U; i < arm2_runs.size(); ++i) {
            if (i > 0U) oss << ",";
            write_outcome_json(oss, arm2_runs[i]);
        }
        oss << "]}";
        report_entries.push_back(oss.str());

        if (!out_dir.empty()) {
            std::ofstream pjf(out_dir + "/" + pid + "_diag.json");
            pjf << oss.str() << "\n";
        }
    }

    auto write_prog_csv = [&](const std::string& path, const std::map<std::string, std::string>& m) {
        if (path.empty()) return;
        std::ofstream ofs(path);
        ofs << "id,program\n";
        for (const auto& pid : selected_ids) {
            auto it = m.find(pid);
            if (it != m.end()) {
                ofs << pid << "," << csv_escape(it->second) << "\n";
            }
        }
    };

    if (!out_dir.empty()) {
        write_prog_csv(out_dir + "/arm1_best.csv", best_arm1_progs);
        write_prog_csv(out_dir + "/arm2_best.csv", best_arm2_progs);
    }
    if (!out_csv.empty()) {
        write_prog_csv(out_csv, best_overall_progs);
    }
    if (!json_report.empty()) {
        std::ofstream jof(json_report);
        jof << "{\"puzzles\":[\n";
        for (std::size_t i = 0U; i < report_entries.size(); ++i) {
            if (i > 0U) jof << ",\n";
            jof << report_entries[i];
        }
        jof << "\n]}\n";
    }

    return 0;
}
