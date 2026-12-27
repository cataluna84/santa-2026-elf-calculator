// Clean-room C++20 CLI for Wave 45B SM-Hub-LNS (Zero-GPU CPU Multi-Target
// Hub-Cluster + Mode 2B DCE-First + Algebraic GCD/Factor/Diff + Fast D2/QR Beam LNS).

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "sm_engine.hpp"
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
        while (i < s.size() &&
               !(std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == '-')) {
            ++i;
        }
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

    auto get_col = [](const std::vector<std::string>& row,
                      const std::unordered_map<std::string, std::size_t>& c,
                      const std::string& name) -> std::string {
        auto it = c.find(name);
        if (it == c.end() || it->second >= row.size()) return "";
        return row[it->second];
    };

    std::vector<santa2026::Puzzle> puzzles;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        const auto row = split_csv_line(line);
        const std::string id = get_col(row, col, "id");
        if (id.empty()) continue;
        santa2026::Puzzle p{};
        p.id = id;
        p.starting_values = parse_int_array(get_col(row, col, "starting_values"));
        p.targets = parse_int_array(get_col(row, col, "targets"));
        const std::string lim_s = get_col(row, col, "value_limit");
        if (!lim_s.empty()) p.value_limit = std::stoll(lim_s);
        const std::string reg_s = get_col(row, col, "registers");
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

void print_usage(const char* argv0) {
    std::cerr
        << "Usage: " << argv0 << " [options]\n"
        << "Required:\n"
        << "  --puzzles <csv>       Puzzles CSV path\n"
        << "  --init <csv>          Initial (Head) programs CSV (id,program)\n"
        << "Optional:\n"
        << "  --ids <list|path>     Comma-separated puzzle ids, or a text file / dev40-style JSON\n"
        << "  --time-budget <sec>   SM-Hub-LNS seconds per puzzle (default: 90)\n"
        << "  --threads <N>         OpenMP threads (default: 4)\n"
        << "  --seed <uint64>       Base RNG seed (default: 42)\n"
        << "  --beam <width>         Beam width (default: 48)\n"
        << "  --max-ops <N>         Max recipe ops per target (default: 6)\n"
        << "  --out-csv <csv>       Output submission CSV (id,program)\n"
        << "  --json-report <path>  Per-puzzle JSON report path\n"
        << "  --quiet               Suppress per-puzzle progress lines\n";
}

std::vector<std::string> parse_ids_arg(const std::string& arg) {
    std::vector<std::string> ids;
    std::ifstream f(arg);
    if (f) {
        std::string line;
        while (std::getline(f, line)) {
            // Handle dev40-style JSON arrays and plain text lists
            std::size_t pos = 0U;
            while (pos < line.size()) {
                while (pos < line.size() && !std::isalnum(static_cast<unsigned char>(line[pos]))) ++pos;
                std::size_t start = pos;
                while (pos < line.size() && (std::isalnum(static_cast<unsigned char>(line[pos])) || line[pos] == '_')) ++pos;
                if (pos > start) ids.push_back(line.substr(start, pos - start));
            }
        }
    }
    if (ids.empty()) {
        std::size_t pos = 0U;
        while (pos < arg.size()) {
            while (pos < arg.size() && (arg[pos] == ',' || arg[pos] == ' ')) ++pos;
            std::size_t start = pos;
            while (pos < arg.size() && arg[pos] != ',' && arg[pos] != ' ') ++pos;
            if (pos > start) ids.push_back(arg.substr(start, pos - start));
        }
    }
    return ids;
}

struct Outcome {
    std::string id;
    int head_len = 0;
    int head_peak = 0;
    int best_len = 0;
    int best_peak = 0;
    sm_hub::EngineReport rep{};
    double elapsed = 0.0;
};

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_arg;
    std::string init_arg;
    std::string ids_arg;
    std::string out_csv;
    std::string json_report;
    sm_hub::EngineConfig cfg{};
    bool quiet = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (arg == "--puzzles") puzzles_arg = need_val(arg);
        else if (arg == "--init") init_arg = need_val(arg);
        else if (arg == "--ids") ids_arg = need_val(arg);
        else if (arg == "--time-budget") cfg.seconds = std::stod(need_val(arg));
        else if (arg == "--threads") cfg.threads = std::stoi(need_val(arg));
        else if (arg == "--seed") cfg.seed = std::stoull(need_val(arg));
        else if (arg == "--beam") cfg.beam_width = std::max(1, std::stoi(need_val(arg)));
        else if (arg == "--max-ops") cfg.max_recipe_ops = std::max(1, std::stoi(need_val(arg)));
        else if (arg == "--out-csv") out_csv = need_val(arg);
        else if (arg == "--json-report") json_report = need_val(arg);
        else if (arg == "--quiet") quiet = true;
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }
    if (puzzles_arg.empty() || init_arg.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    const auto puzzles_vec = load_puzzles_csv(puzzles_arg);
    std::unordered_map<std::string, santa2026::Puzzle> puzzles;
    for (const auto& p : puzzles_vec) puzzles[p.id] = p;
    const auto init_map = load_programs_csv(init_arg);

    std::vector<std::string> ids;
    if (!ids_arg.empty()) {
        ids = parse_ids_arg(ids_arg);
    } else {
        ids.reserve(init_map.size());
        for (const auto& kv : init_map) ids.push_back(kv.first);
        std::sort(ids.begin(), ids.end());
    }
    if (ids.empty()) {
        std::cerr << "No puzzle ids to process.\n";
        return 2;
    }

    std::unordered_map<std::string, std::string> best_programs;
    std::vector<Outcome> outcomes;
    outcomes.reserve(ids.size());

    for (std::size_t idx = 0U; idx < ids.size(); ++idx) {
        const std::string& pid = ids[idx];
        auto pit = puzzles.find(pid);
        auto iit = init_map.find(pid);
        if (pit == puzzles.end() || iit == init_map.end()) {
            std::cerr << "Skipping unknown id (missing puzzle or init): " << pid << "\n";
            continue;
        }
        const santa2026::Puzzle& puzzle = pit->second;

        std::vector<santa2026::Instruction> head_prog;
        std::string perr;
        if (!santa2026::parse_program_json(iit->second, head_prog, perr)) {
            std::cerr << "Failed to parse Head program for " << pid << ": " << perr << "\n";
            continue;
        }
        santa2026::VerifyResult head_vr = santa2026::verify_program(puzzle, head_prog, true);
        if (!head_vr.valid) {
            std::cerr << "Head program invalid for " << pid << ": " << head_vr.error << "\n";
            continue;
        }

        sm_hub::EngineConfig pcfg = cfg;
        pcfg.seed = cfg.seed + static_cast<uint64_t>(idx) * 6364136223846793005ULL;

        std::vector<santa2026::Instruction> best_prog;
        santa2026::VerifyResult best_vr;
        sm_hub::EngineReport rep;
        const bool ok = sm_hub::run_sm_hub_lns(puzzle, head_prog, pcfg, best_prog, best_vr, rep);

        if (!ok) {
            best_prog = head_prog;
            best_vr = head_vr;
        }
        best_programs[pid] = serialize_program_json(best_prog);

        Outcome o{};
        o.id = pid;
        o.head_len = head_vr.length;
        o.head_peak = head_vr.peak_live_regs;
        o.best_len = best_vr.length;
        o.best_peak = best_vr.peak_live_regs;
        o.rep = rep;
        o.elapsed = rep.elapsed;
        outcomes.push_back(std::move(o));

        if (!quiet) {
            std::cout << "[" << (idx + 1U) << "/" << ids.size() << "] " << pid
                      << ": head=" << o.head_len << " (pk=" << o.head_peak << ")"
                      << " -> best=" << o.best_len << " (pk=" << o.best_peak << ")"
                      << " delta=" << (o.best_len - o.head_len)
                      << " rounds=" << rep.rounds << " improves=" << rep.improves
                      << " anchors=" << rep.anchors_discovered
                      << " anchor_wins=" << rep.anchor_wins
                      << " rips=[hub:" << rep.rip_accepts[0] << "/" << rep.rip_attempts[0]
                      << ",cone:" << rep.rip_accepts[1] << "/" << rep.rip_attempts[1]
                      << ",macro:" << rep.rip_accepts[2] << "/" << rep.rip_attempts[2] << "]"
                      << " t=" << std::fixed << std::setprecision(1) << o.elapsed << "s"
                      << std::defaultfloat << "\n";
            std::cout.flush();
        }
    }

    if (!out_csv.empty()) {
        std::ofstream f(out_csv);
        f << "id,program\n";
        for (const auto& pid : ids) {
            auto it = best_programs.find(pid);
            if (it != best_programs.end()) {
                f << pid << "," << it->second << "\n";
            }
        }
    }

    if (!json_report.empty()) {
        std::ofstream f(json_report);
        f << "{\"puzzles\":[\n";
        bool first = true;
        for (const auto& o : outcomes) {
            if (!first) f << ",\n";
            first = false;
            f << " {\"id\":\"" << o.id << "\""
              << ",\"head_len\":" << o.head_len
              << ",\"head_peak\":" << o.head_peak
              << ",\"best_len\":" << o.best_len
              << ",\"best_peak\":" << o.best_peak
              << ",\"delta\":" << (o.best_len - o.head_len)
              << ",\"elapsed_sec\":" << std::fixed << std::setprecision(2) << o.elapsed << std::defaultfloat
              << ",\"rounds\":" << o.rep.rounds
              << ",\"improves\":" << o.rep.improves
              << ",\"anchors_discovered\":" << o.rep.anchors_discovered
              << ",\"anchor_wins\":" << o.rep.anchor_wins
              << ",\"beam_completes\":" << o.rep.beam_completes
              << ",\"pack_fails\":" << o.rep.pack_fails
              << ",\"rip_attempts\":{\"hub_cluster\":" << o.rep.rip_attempts[0]
              << ",\"worst_cone\":" << o.rep.rip_attempts[1]
              << ",\"macro_suffix\":" << o.rep.rip_attempts[2] << "}"
              << ",\"rip_completes\":{\"hub_cluster\":" << o.rep.rip_completes[0]
              << ",\"worst_cone\":" << o.rep.rip_completes[1]
              << ",\"macro_suffix\":" << o.rep.rip_completes[2] << "}"
              << ",\"rip_accepts\":{\"hub_cluster\":" << o.rep.rip_accepts[0]
              << ",\"worst_cone\":" << o.rep.rip_accepts[1]
              << ",\"macro_suffix\":" << o.rep.rip_accepts[2] << "}"
              << "}";
        }
        f << "\n]}\n";
    }

    int total_head = 0;
    int total_best = 0;
    for (const auto& o : outcomes) {
        total_head += o.head_len;
        total_best += o.best_len;
    }
    std::cout << "SM-Hub-LNS done: puzzles=" << outcomes.size()
              << " head_total=" << total_head << " best_total=" << total_best
              << " delta=" << (total_best - total_head) << "\n";
    return 0;
}
