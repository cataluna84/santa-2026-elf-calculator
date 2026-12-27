#include "basis_solver.hpp"
#include "verifier.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<int64_t> parse_int_list(const std::string& s) {
    std::vector<int64_t> out;
    std::size_t pos = 0;
    while (pos < s.size()) {
        while (pos < s.size() && !std::isdigit(static_cast<unsigned char>(s[pos])) && s[pos] != '-') {
            ++pos;
        }
        if (pos >= s.size()) break;
        bool neg = false;
        if (s[pos] == '-') {
            neg = true;
            ++pos;
        }
        int64_t v = 0;
        bool any = false;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
            v = v * 10 + (s[pos] - '0');
            ++pos;
            any = true;
        }
        if (any) out.push_back(neg ? -v : v);
    }
    return out;
}

std::vector<std::string> parse_csv_row(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool in_quotes = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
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
                fields.push_back(cur);
                cur.clear();
            } else {
                cur.push_back(c);
            }
        }
    }
    fields.push_back(cur);
    return fields;
}

bool load_puzzle_by_id(const std::string& csv_path, const std::string& pid, santa2026::Puzzle& out) {
    std::ifstream ifs(csv_path);
    if (!ifs) return false;
    std::string line;
    if (!std::getline(ifs, line)) return false;  // header
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        const auto cols = parse_csv_row(line);
        if (cols.size() < 5) continue;
        if (cols[0] == pid) {
            out.id = cols[0];
            out.starting_values = parse_int_list(cols[1]);
            out.targets = parse_int_list(cols[2]);
            out.value_limit = std::stoll(cols[3]);
            out.registers = std::stoi(cols[4]);
            return true;
        }
    }
    return false;
}

void write_telem_json(std::ostream& os, const dense_pool::SynthTelemetry& t) {
    os << "{\"direct\":" << t.direct_hits
       << ",\"binary\":" << t.binary_hits
       << ",\"qr\":" << t.qr_hits
       << ",\"factor_down\":" << t.factor_down_hits
       << ",\"overshoot\":" << t.overshoot_hits
       << ",\"shift\":" << t.shift_hits
       << ",\"shift_overshoot\":" << t.shift_overshoot_hits
       << ",\"cascaded\":" << t.cascaded_hits
       << ",\"fallback\":" << t.fallback_hits << "}";
}

void write_arm_json(std::ostream& os, const dense_pool::ArmResult& a) {
    os << "{\"arm_name\":\"" << a.arm_name << "\""
       << ",\"valid\":" << (a.valid ? "true" : "false")
       << ",\"total_ops\":" << a.total_ops
       << ",\"preamble_ops\":" << a.preamble_ops
       << ",\"target_ops_sum\":" << a.target_ops_sum
       << ",\"mean_target_ops\":" << a.mean_target_ops
       << ",\"basis_size\":" << a.basis_size
       << ",\"peak_live_regs\":" << a.peak_live_regs
       << ",\"elapsed_sec\":" << a.elapsed_sec
       << ",\"full_evals\":" << a.full_evals
       << ",\"accepted_swaps\":" << a.accepted_swaps
       << ",\"synth_telem\":";
    write_telem_json(os, a.synth_telem);
    os << "}";
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv;
    std::string puzzle_id;
    std::string out_json;
    std::string out_prog;
    dense_pool::SolveConfig cfg;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << arg << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--puzzles-csv") puzzles_csv = next_val();
        else if (arg == "--puzzle-id") puzzle_id = next_val();
        else if (arg == "--time-sec") cfg.time_budget_sec = std::stod(next_val());
        else if (arg == "--threads") cfg.threads = std::stoi(next_val());
        else if (arg == "--table-bits") cfg.table_bits = std::stoi(next_val());
        else if (arg == "--seed") cfg.seed = std::stoull(next_val());
        else if (arg == "--out-json") out_json = next_val();
        else if (arg == "--out-prog") out_prog = next_val();
        else if (arg == "--quiet") cfg.verbose = false;
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 2;
        }
    }

    if (puzzles_csv.empty() || puzzle_id.empty()) {
        std::cerr << "Usage: dense_pool_cold --puzzles-csv <csv> --puzzle-id <id> "
                     "[--time-sec 360] [--threads 4] [--table-bits 27] [--seed 430181] "
                     "[--out-json path] [--out-prog path]\n";
        return 2;
    }

    santa2026::Puzzle pz;
    if (!load_puzzle_by_id(puzzles_csv, puzzle_id, pz)) {
        std::cerr << "Failed to load puzzle " << puzzle_id << " from " << puzzles_csv << "\n";
        return 1;
    }

    const auto sum = dense_pool::solve_puzzle_cold(pz, cfg);
    const auto vr = santa2026::verify_program(pz, sum.best_program, true);
    if (!vr.valid) {
        std::cerr << "[FATAL] Best program failed verify_program on " << pz.id << ": " << vr.error << "\n";
        return 3;
    }

    const std::string prog_json = santa2026::serialize_program(sum.best_program);
    if (!out_prog.empty()) {
        std::ofstream ofs(out_prog);
        ofs << prog_json << "\n";
    }

    std::ostringstream js;
    js << "{"
       << "\"puzzle_id\":\"" << sum.puzzle_id << "\""
       << ",\"n_starts\":" << sum.n_starts
       << ",\"n_targets\":" << sum.n_targets
       << ",\"max_target_bits\":" << sum.max_target_bits
       << ",\"value_limit_headroom\":" << sum.value_limit_headroom
       << ",\"total_elapsed_sec\":" << sum.total_elapsed_sec
       << ",\"best_arm\":\"" << sum.best_arm << "\""
       << ",\"best_ops\":" << sum.best_ops
       << ",\"best_ops_per_target\":" << (sum.n_targets > 0 ? static_cast<double>(sum.best_ops) / sum.n_targets : 0.0)
       << ",\"best_peak_live\":" << sum.best_peak_live
       << ",\"verified\":true"
       << ",\"op_counts\":[" << vr.op_counts[0] << "," << vr.op_counts[1] << ","
       << vr.op_counts[2] << "," << vr.op_counts[3] << "]"
       << ",\"arm_a\":";
    write_arm_json(js, sum.arm_a);
    js << ",\"arm_b\":";
    write_arm_json(js, sum.arm_b);
    js << ",\"arm_c\":";
    write_arm_json(js, sum.arm_c);
    js << ",\"arm_a_sweep\":[";
    for (std::size_t i = 0; i < sum.arm_a_sweep.size(); ++i) {
        if (i > 0) js << ",";
        const auto& r = sum.arm_a_sweep[i];
        js << "{\"basis_size\":" << r.basis_size
           << ",\"profile\":\"" << r.profile << "\""
           << ",\"preamble_ops\":" << r.preamble_ops
           << ",\"unpruned_total_ops\":" << r.unpruned_total_ops
           << ",\"pruned_total_ops\":" << r.pruned_total_ops
           << ",\"target_ops_sum\":" << r.target_ops_sum
           << ",\"mean_target_ops\":" << r.mean_target_ops
           << ",\"peak_live_regs\":" << r.peak_live_regs
           << ",\"c1_count\":" << r.c1_count
           << ",\"c2_count\":" << r.c2_count
           << ",\"c3_count\":" << r.c3_count
           << ",\"elapsed_sec\":" << r.elapsed_sec
           << ",\"synth_telem\":";
        write_telem_json(js, r.synth_telem);
        js << "}";
    }
    js << "]}";

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << js.str() << "\n";
    }
    std::cout << js.str() << "\n";
    return 0;
}
