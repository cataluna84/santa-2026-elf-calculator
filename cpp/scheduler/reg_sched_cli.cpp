#include "reg_sched.hpp"

#include <atomic>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace reg_sched;

namespace {

// Minimal robust JSON helpers for puzzle arrays and instruction lists
void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
}

bool parse_u64(const std::string& s, size_t& i, uint64_t& out) {
    skip_ws(s, i);
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    uint64_t v = 0;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        v = v * 10ULL + static_cast<uint64_t>(s[i] - '0');
        ++i;
    }
    out = v;
    return true;
}

bool parse_u64_array(const std::string& s, std::vector<uint64_t>& out) {
    out.clear();
    size_t i = 0;
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '[') return false;
    ++i;
    skip_ws(s, i);
    if (i < s.size() && s[i] == ']') return true;
    while (i < s.size()) {
        uint64_t v = 0;
        if (!parse_u64(s, i, v)) return false;
        out.push_back(v);
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == ']') { ++i; return true; }
        return false;
    }
    return false;
}

bool parse_program_json(const std::string& s, std::vector<Instruction>& out) {
    out.clear();
    size_t i = 0;
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '[') return false;
    ++i;
    skip_ws(s, i);
    if (i < s.size() && s[i] == ']') return true;
    while (i < s.size()) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '[') return false;
        ++i;
        skip_ws(s, i);
        if (i >= s.size() || (s[i] != '"' && s[i] != '\'')) return false;
        char q = s[i++];
        if (i >= s.size()) return false;
        Op op;
        if (!char_to_op(s[i++], op)) return false;
        if (i >= s.size() || s[i] != q) return false;
        ++i;
        uint64_t ri = 0, rj = 0, rd = 0;
        skip_ws(s, i); if (i >= s.size() || s[i] != ',') return false; ++i;
        if (!parse_u64(s, i, ri)) return false;
        skip_ws(s, i); if (i >= s.size() || s[i] != ',') return false; ++i;
        if (!parse_u64(s, i, rj)) return false;
        skip_ws(s, i); if (i >= s.size() || s[i] != ',') return false; ++i;
        if (!parse_u64(s, i, rd)) return false;
        skip_ws(s, i); if (i >= s.size() || s[i] != ']') return false; ++i;
        out.push_back({op, static_cast<uint8_t>(ri), static_cast<uint8_t>(rj), static_cast<uint8_t>(rd)});
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == ']') { ++i; return true; }
        return false;
    }
    return false;
}

// Parse one RFC-4180 CSV line into fields
std::vector<std::string> parse_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool in_quotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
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
                fields.push_back(std::move(cur));
                cur.clear();
            } else if (c != '\r') {
                cur.push_back(c);
            }
        }
    }
    fields.push_back(std::move(cur));
    return fields;
}

// Minimal JSON object field extractor for --input-json
std::string extract_json_value(const std::string& json, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return "";
    pos += pat.size();
    skip_ws(json, pos);
    if (pos >= json.size() || json[pos] != ':') return "";
    ++pos;
    skip_ws(json, pos);
    if (pos >= json.size()) return "";
    if (json[pos] == '[') {
        int depth = 0;
        bool in_str = false;
        size_t start = pos;
        for (; pos < json.size(); ++pos) {
            char c = json[pos];
            if (c == '"' && (pos == 0 || json[pos - 1] != '\\')) in_str = !in_str;
            else if (!in_str) {
                if (c == '[') depth++;
                else if (c == ']') {
                    depth--;
                    if (depth == 0) return json.substr(start, pos - start + 1);
                }
            }
        }
        return "";
    }
    size_t start = pos;
    while (pos < json.size() && json[pos] != ',' && json[pos] != '}' &&
           !std::isspace(static_cast<unsigned char>(json[pos]))) {
        ++pos;
    }
    return json.substr(start, pos - start);
}

std::string extract_json_string(const std::string& json, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return "";
    pos += pat.size();
    skip_ws(json, pos);
    if (pos >= json.size() || json[pos] != ':') return "";
    ++pos;
    skip_ws(json, pos);
    if (pos >= json.size() || json[pos] != '"') return "";
    ++pos;
    size_t start = pos;
    while (pos < json.size() && json[pos] != '"') ++pos;
    return json.substr(start, pos - start);
}

void print_usage() {
    std::cerr << "Usage:\n"
              << "  reg_sched_cli --input-json <file> [options]\n"
              << "  reg_sched_cli --benchmark-jsonl <file.jsonl> [options]\n"
              << "  reg_sched_cli --benchmark-csv <puzzles.csv> <submission.csv> [options]\n"
              << "Options:\n"
              << "  --mode fast|thorough      Scheduling mode (default: fast)\n"
              << "  --target-regs <K>         Target register count (default: 48)\n"
              << "  --recomp <0|1|2>          Max fallback recomputations (default: 0)\n"
              << "  --no-cross-recipes        Disable cross-recipe discovery\n"
              << "  --minimize-instr          Prefer fewer instructions when <= target-regs\n"
              << "  --early-stop              Stop early once peak <= target-regs\n"
              << "  --time-ms <ms>            Override per-puzzle time budget\n"
              << "  --limit <N>               Max puzzles to process\n"
              << "  --threads <T>             Worker threads (capped at 4)\n"
              << "  --output-json <file>      Write JSON / JSONL output to file\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string input_json;
    std::string input_jsonl;
    std::string puzzles_csv;
    std::string sub_csv;
    std::string output_json;
    ScheduleOptions opts;
    int limit = -1;
    int threads = 1;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--input-json" && i + 1 < argc) input_json = argv[++i];
        else if (arg == "--benchmark-jsonl" && i + 1 < argc) input_jsonl = argv[++i];
        else if (arg == "--benchmark-csv" && i + 2 < argc) {
            puzzles_csv = argv[++i];
            sub_csv = argv[++i];
        } else if (arg == "--mode" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "fast") opts.mode = Mode::Fast;
            else if (m == "thorough") opts.mode = Mode::Thorough;
            else { std::cerr << "Unknown mode: " << m << "\n"; return 1; }
        } else if (arg == "--target-regs" && i + 1 < argc) {
            opts.target_registers = std::stoi(argv[++i]);
        } else if (arg == "--recomp" && i + 1 < argc) {
            opts.max_recomputations = std::stoi(argv[++i]);
        } else if (arg == "--no-cross-recipes") {
            opts.allow_cross_recipes = false;
        } else if (arg == "--minimize-instr") {
            opts.minimize_peak_strictly = false;
        } else if (arg == "--early-stop") {
            opts.early_stop_at_target = true;
        } else if (arg == "--time-ms" && i + 1 < argc) {
            opts.time_budget_ms = std::stod(argv[++i]);
        } else if (arg == "--limit" && i + 1 < argc) {
            limit = std::stoi(argv[++i]);
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = std::max(1, std::min(4, std::stoi(argv[++i])));
        } else if (arg == "--output-json" && i + 1 < argc) {
            output_json = argv[++i];
        } else {
            print_usage();
            return 1;
        }
    }

    if (!input_json.empty()) {
        std::ifstream f(input_json);
        if (!f) { std::cerr << "Cannot open " << input_json << "\n"; return 1; }
        std::stringstream ss;
        ss << f.rdbuf();
        std::string content = ss.str();

        PuzzleSpec spec;
        spec.num_registers = opts.target_registers;
        if (!parse_u64_array(extract_json_value(content, "starting_values"), spec.starting_values) ||
            !parse_u64_array(extract_json_value(content, "targets"), spec.targets)) {
            std::cerr << "Failed to parse starting_values or targets\n";
            return 1;
        }
        std::string vl_s = extract_json_value(content, "value_limit");
        if (!vl_s.empty()) spec.value_limit = std::stoull(vl_s);
        std::string nr_s = extract_json_value(content, "registers");
        if (!nr_s.empty()) spec.num_registers = std::stoi(nr_s);

        std::string prog_s = extract_json_value(content, "program");
        std::string vals_s = extract_json_value(content, "values");

        ScheduleResult res;
        if (!prog_s.empty()) {
            std::vector<Instruction> prog;
            if (!parse_program_json(prog_s, prog)) {
                std::cerr << "Failed to parse program JSON\n";
                return 1;
            }
            res = compact_program(spec, prog, opts);
        } else if (!vals_s.empty()) {
            std::vector<uint64_t> vals;
            if (!parse_u64_array(vals_s, vals)) {
                std::cerr << "Failed to parse values JSON\n";
                return 1;
            }
            res = schedule_value_set(spec, vals, opts);
        } else {
            std::cerr << "Input JSON must contain either 'program' or 'values'\n";
            return 1;
        }

        std::ostringstream out;
        out << "{\n"
            << "  \"feasible\": " << (res.feasible ? "true" : "false") << ",\n"
            << "  \"valid_program\": " << (res.valid_program ? "true" : "false") << ",\n"
            << "  \"verified\": " << (res.verified ? "true" : "false") << ",\n"
            << "  \"baseline_peak_registers\": " << res.baseline_peak_registers << ",\n"
            << "  \"peak_registers\": " << res.peak_registers << ",\n"
            << "  \"num_instructions\": " << res.num_instructions << ",\n"
            << "  \"num_recomputations\": " << res.num_recomputations << ",\n"
            << "  \"elapsed_ms\": " << std::fixed << std::setprecision(3) << res.elapsed_ms << ",\n"
            << "  \"error\": \"" << res.error << "\",\n"
            << "  \"program\": " << program_to_json(res.program) << "\n"
            << "}\n";

        if (!output_json.empty()) {
            std::ofstream of(output_json);
            of << out.str();
        } else {
            std::cout << out.str();
        }
        return res.valid_program ? 0 : 2;
    }

    if (!puzzles_csv.empty() && !sub_csv.empty()) {
        std::ifstream pf(puzzles_csv);
        std::ifstream sf(sub_csv);
        if (!pf || !sf) {
            std::cerr << "Failed to open CSV files\n";
            return 1;
        }
        std::string line;
        std::getline(pf, line); // header
        std::unordered_map<std::string, PuzzleSpec> puzzles;
        while (std::getline(pf, line)) {
            if (line.empty()) continue;
            auto cols = parse_csv_line(line);
            if (cols.size() < 5) continue;
            PuzzleSpec sp;
            parse_u64_array(cols[1], sp.starting_values);
            parse_u64_array(cols[2], sp.targets);
            sp.value_limit = std::stoull(cols[3]);
            sp.num_registers = std::stoi(cols[4]);
            puzzles[cols[0]] = std::move(sp);
        }

        struct Job {
            std::string id;
            PuzzleSpec spec;
            std::vector<Instruction> prog;
        };
        std::vector<Job> jobs;
        std::getline(sf, line); // header
        while (std::getline(sf, line)) {
            if (line.empty()) continue;
            auto cols = parse_csv_line(line);
            if (cols.size() < 2) continue;
            auto it = puzzles.find(cols[0]);
            if (it == puzzles.end()) continue;
            Job jb;
            jb.id = cols[0];
            jb.spec = it->second;
            if (!parse_program_json(cols[1], jb.prog)) continue;
            jobs.push_back(std::move(jb));
            if (limit > 0 && static_cast<int>(jobs.size()) >= limit) break;
        }

        struct RowStat {
            std::string id;
            int orig_len = 0;
            int new_len = 0;
            int orig_peak = 0;
            int new_peak = 0;
            bool feasible = false;
            bool verified = false;
            double ms = 0.0;
        };
        std::vector<RowStat> stats(jobs.size());
        std::atomic<size_t> next_idx{0};
        auto t0 = std::chrono::steady_clock::now();

        auto worker = [&]() {
            while (true) {
                size_t idx = next_idx.fetch_add(1);
                if (idx >= jobs.size()) break;
                const auto& jb = jobs[idx];
                ScheduleOptions local_opts = opts;
                local_opts.seed ^= (idx * 0x9e3779b97f4a7c15ULL);
                ScheduleResult r = compact_program(jb.spec, jb.prog, local_opts);
                stats[idx] = {jb.id, static_cast<int>(jb.prog.size()), r.num_instructions,
                              r.baseline_peak_registers, r.peak_registers, r.feasible, r.verified, r.elapsed_ms};
            }
        };

        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();

        double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        int64_t sum_orig_len = 0, sum_new_len = 0;
        int64_t sum_orig_peak = 0, sum_new_peak = 0;
        int max_orig_peak = 0, max_new_peak = 0;
        int feasible_cnt = 0, verified_cnt = 0, peak_improved_cnt = 0;
        double sum_ms = 0.0, max_ms = 0.0;
        for (const auto& s : stats) {
            sum_orig_len += s.orig_len;
            sum_new_len += s.new_len;
            sum_orig_peak += s.orig_peak;
            sum_new_peak += s.new_peak;
            max_orig_peak = std::max(max_orig_peak, s.orig_peak);
            max_new_peak = std::max(max_new_peak, s.new_peak);
            if (s.feasible) feasible_cnt++;
            if (s.verified) verified_cnt++;
            if (s.new_peak < s.orig_peak) peak_improved_cnt++;
            sum_ms += s.ms;
            max_ms = std::max(max_ms, s.ms);
        }

        double n = std::max(1.0, static_cast<double>(stats.size()));
        std::ostringstream out;
        out << "{\n"
            << "  \"count\": " << stats.size() << ",\n"
            << "  \"feasible\": " << feasible_cnt << ",\n"
            << "  \"verified\": " << verified_cnt << ",\n"
            << "  \"orig_total_instructions\": " << sum_orig_len << ",\n"
            << "  \"new_total_instructions\": " << sum_new_len << ",\n"
            << "  \"mean_orig_peak\": " << std::fixed << std::setprecision(3) << (sum_orig_peak / n) << ",\n"
            << "  \"mean_new_peak\": " << (sum_new_peak / n) << ",\n"
            << "  \"max_orig_peak\": " << max_orig_peak << ",\n"
            << "  \"max_new_peak\": " << max_new_peak << ",\n"
            << "  \"peak_improved_count\": " << peak_improved_cnt << ",\n"
            << "  \"mean_ms_per_puzzle\": " << (sum_ms / n) << ",\n"
            << "  \"max_ms_per_puzzle\": " << max_ms << ",\n"
            << "  \"wall_ms\": " << wall_ms << "\n"
            << "}\n";

        if (!output_json.empty()) {
            std::ofstream of(output_json);
            of << out.str();
        }
        std::cout << out.str();
        return (verified_cnt == static_cast<int>(stats.size())) ? 0 : 2;
    }

    if (!input_jsonl.empty()) {
        std::ifstream jf(input_jsonl);
        if (!jf) { std::cerr << "Cannot open " << input_jsonl << "\n"; return 1; }
        struct JJob {
            std::string id;
            PuzzleSpec spec;
            bool has_prog = false;
            std::vector<Instruction> prog;
            std::vector<uint64_t> vals;
        };
        std::vector<JJob> jobs;
        std::string line;
        while (std::getline(jf, line)) {
            if (line.empty()) continue;
            JJob jb;
            jb.id = extract_json_string(line, "id");
            if (jb.id.empty()) jb.id = "item_" + std::to_string(jobs.size());
            jb.spec.num_registers = opts.target_registers;
            parse_u64_array(extract_json_value(line, "starting_values"), jb.spec.starting_values);
            parse_u64_array(extract_json_value(line, "targets"), jb.spec.targets);
            std::string vl_s = extract_json_value(line, "value_limit");
            if (!vl_s.empty()) jb.spec.value_limit = std::stoull(vl_s);
            std::string nr_s = extract_json_value(line, "registers");
            if (!nr_s.empty()) jb.spec.num_registers = std::stoi(nr_s);
            std::string prog_s = extract_json_value(line, "program");
            std::string vals_s = extract_json_value(line, "values");
            if (!prog_s.empty()) {
                jb.has_prog = true;
                parse_program_json(prog_s, jb.prog);
            } else if (!vals_s.empty()) {
                jb.has_prog = false;
                parse_u64_array(vals_s, jb.vals);
            } else {
                continue;
            }
            jobs.push_back(std::move(jb));
            if (limit > 0 && static_cast<int>(jobs.size()) >= limit) break;
        }

        std::vector<ScheduleResult> results(jobs.size());
        std::atomic<size_t> next_idx{0};
        auto t0 = std::chrono::steady_clock::now();

        auto worker = [&]() {
            while (true) {
                size_t idx = next_idx.fetch_add(1);
                if (idx >= jobs.size()) break;
                const auto& jb = jobs[idx];
                ScheduleOptions lo = opts;
                lo.seed ^= (idx * 0x9e3779b97f4a7c15ULL);
                if (jb.has_prog) results[idx] = compact_program(jb.spec, jb.prog, lo);
                else results[idx] = schedule_value_set(jb.spec, jb.vals, lo);
            }
        };

        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
        double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        if (!output_json.empty()) {
            std::ofstream of(output_json);
            for (size_t i = 0; i < jobs.size(); ++i) {
                const auto& r = results[i];
                of << "{\"id\":\"" << jobs[i].id
                   << "\",\"feasible\":" << (r.feasible ? "true" : "false")
                   << ",\"valid_program\":" << (r.valid_program ? "true" : "false")
                   << ",\"verified\":" << (r.verified ? "true" : "false")
                   << ",\"baseline_peak_registers\":" << r.baseline_peak_registers
                   << ",\"peak_registers\":" << r.peak_registers
                   << ",\"num_instructions\":" << r.num_instructions
                   << ",\"num_recomputations\":" << r.num_recomputations
                   << ",\"elapsed_ms\":" << std::fixed << std::setprecision(3) << r.elapsed_ms
                   << ",\"program\":" << program_to_json(r.program) << "}\n";
            }
        }

        int feas = 0, ver = 0, imp = 0;
        double sum_base = 0, sum_peak = 0, sum_ms = 0, max_ms = 0;
        for (const auto& r : results) {
            if (r.feasible) feas++;
            if (r.verified) ver++;
            if (r.peak_registers < r.baseline_peak_registers) imp++;
            sum_base += r.baseline_peak_registers;
            sum_peak += r.peak_registers;
            sum_ms += r.elapsed_ms;
            max_ms = std::max(max_ms, r.elapsed_ms);
        }
        double n = std::max(1.0, static_cast<double>(results.size()));
        std::cout << "{\"count\":" << results.size()
                  << ",\"feasible\":" << feas
                  << ",\"verified\":" << ver
                  << ",\"mean_baseline_peak\":" << std::fixed << std::setprecision(3) << (sum_base / n)
                  << ",\"mean_peak\":" << (sum_peak / n)
                  << ",\"peak_improved\":" << imp
                  << ",\"mean_ms\":" << (sum_ms / n)
                  << ",\"max_ms\":" << max_ms
                  << ",\"wall_ms\":" << wall_ms << "}\n";
        return (ver == static_cast<int>(results.size())) ? 0 : 2;
    }

    print_usage();
    return 1;
}
