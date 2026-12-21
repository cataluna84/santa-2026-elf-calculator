#include "d3_table.hpp"
#include "exact_verify.hpp"
#include "io.hpp"
#include "mitm_search.hpp"
#include "rolling_engine.hpp"
#include "types.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

std::vector<std::string> split_comma(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(tok);
    }
    return out;
}

std::unordered_set<std::string> load_id_filter(const std::string& arg) {
    std::unordered_set<std::string> ids;
    if (arg.empty()) return ids;
    std::ifstream f(arg);
    if (f) {
        std::string line;
        while (std::getline(f, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
                line.pop_back();
            }
            if (!line.empty()) ids.insert(line);
        }
    } else {
        for (const auto& id : split_comma(arg)) ids.insert(id);
    }
    return ids;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else out.push_back(c);
    }
    return out;
}

void run_audit(const std::vector<d3rs::Puzzle>& puzzles, const std::vector<int>& ks,
               std::size_t max_d3, int threads, uint64_t seed, const std::string& out_json) {
    std::ostringstream js;
    js << "{\n  \"audit\": [\n";
    bool first = true;
    for (const auto& p : puzzles) {
        uint64_t max_t = 0;
        for (uint64_t t : p.targets) max_t = std::max(max_t, t);
        int bits = d3rs::bit_len(max_t);
        for (int k : ks) {
            std::vector<uint64_t> b_vals;
            std::vector<int> b_regs, scratch;
            std::array<uint64_t, d3rs::kMaxRegisters> shadow{};
            std::unordered_set<uint64_t> cov;
            auto setup = d3rs::RollingEngine::build_multiscale_bank(
                p, k, seed, b_vals, b_regs, scratch, shadow, cov);

            d3rs::D3Table tbl;
            tbl.build(b_vals, b_regs, p.value_limit, max_d3, true, threads);
            const auto& st = tbl.stats;
            const std::size_t d3_raw = st.d3_raw_d2b + st.d3_raw_d1d1;
            const double dup_ratio = d3_raw > 0 ? (1.0 - static_cast<double>(st.d3_unique_exact) / static_cast<double>(d3_raw)) : 0.0;

            std::cout << "[AUDIT] " << p.id << " (" << bits << "b) |B|=" << st.bank_size
                      << " setup_ops=" << setup.size()
                      << " |D1|=" << st.d1_unique << "/" << st.d1_raw
                      << " |D2|=" << st.d2_unique << "/" << st.d2_raw
                      << " |D3|=" << st.d3_unique_exact << "/" << d3_raw
                      << " (kept=" << st.d3_kept
                      << ", dup=" << std::fixed << std::setprecision(1) << (dup_ratio * 100.0) << "%)"
                      << " time=" << std::setprecision(0) << st.total_ms << "ms"
                      << " (gen=" << st.d3_gen_ms << " sort=" << st.d3_sort_ms << " bloom=" << st.d3_bloom_ms << ")\n"
                      << std::flush;

            if (!first) js << ",\n";
            first = false;
            js << "    {\"puzzle_id\":\"" << p.id << "\",\"bits\":" << bits
               << ",\"target_k\":" << k << ",\"bank_size\":" << st.bank_size
               << ",\"setup_ops\":" << setup.size()
               << ",\"d1_raw\":" << st.d1_raw << ",\"d1_unique\":" << st.d1_unique
               << ",\"d2_raw\":" << st.d2_raw << ",\"d2_unique\":" << st.d2_unique
               << ",\"d3_raw_d2b\":" << st.d3_raw_d2b << ",\"d3_raw_d1d1\":" << st.d3_raw_d1d1
               << ",\"d3_unique_exact\":" << st.d3_unique_exact << ",\"d3_kept\":" << st.d3_kept
               << ",\"d3_dup_ratio\":" << std::setprecision(6) << dup_ratio
               << ",\"d1_ms\":" << st.d1_ms << ",\"d2_ms\":" << st.d2_ms
               << ",\"d3_gen_ms\":" << st.d3_gen_ms << ",\"d3_sort_ms\":" << st.d3_sort_ms
               << ",\"d3_bloom_ms\":" << st.d3_bloom_ms << ",\"total_ms\":" << st.total_ms
               << ",\"d3_bit_hist\":[";
            for (std::size_t h = 0; h < st.d3_bit_hist.size(); ++h) {
                if (h > 0) js << ",";
                js << st.d3_bit_hist[h];
            }
            js << "]}";
        }
    }
    js << "\n  ]\n}\n";
    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << js.str();
    }
}

void write_results_json(const std::string& path, const std::vector<d3rs::SolveResult>& results) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("Cannot open JSON output: " + path);
    f << "{\n  \"results\": [\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        if (i > 0) f << ",\n";
        f << "    {\n"
          << "      \"puzzle_id\": \"" << json_escape(r.puzzle_id) << "\",\n"
          << "      \"valid\": " << (r.valid ? "true" : "false") << ",\n"
          << "      \"total_ops\": " << r.total_ops << ",\n"
          << "      \"raw_ops_before_dce\": " << r.raw_ops_before_dce << ",\n"
          << "      \"bank_setup_ops\": " << r.bank_setup_ops << ",\n"
          << "      \"dead_ops_removed\": " << r.dead_ops_removed << ",\n"
          << "      \"targets_total\": " << r.targets_total << ",\n"
          << "      \"ops_per_target\": " << std::fixed << std::setprecision(4)
          << (r.targets_total > 0 ? static_cast<double>(r.total_ops) / r.targets_total : 0.0) << ",\n"
          << "      \"peak_live_regs\": " << r.peak_live_regs << ",\n"
          << "      \"elapsed_sec\": " << std::setprecision(3) << r.elapsed_sec << ",\n"
          << "      \"table_build_sec\": " << r.total_table_build_sec << ",\n"
          << "      \"search_sec\": " << r.total_search_sec << ",\n"
          << "      \"table_rebuilds\": " << r.table_rebuilds << ",\n"
          << "      \"max_d1_seen\": " << r.max_d1_seen << ",\n"
          << "      \"max_d2_seen\": " << r.max_d2_seen << ",\n"
          << "      \"max_d3_unique_seen\": " << r.max_d3_unique_seen << ",\n"
          << "      \"max_d3_kept_seen\": " << r.max_d3_kept_seen << ",\n"
          << "      \"cost_hist\": {";
        bool first = true;
        for (const auto& [k, v] : r.cost_hist) {
            if (!first) f << ", ";
            first = false;
            f << "\"" << k << "\": " << v;
        }
        f << "},\n      \"template_hist\": {";
        first = true;
        for (const auto& [k, v] : r.tpl_hist) {
            if (!first) f << ", ";
            first = false;
            f << "\"" << json_escape(k) << "\": " << v;
        }
        f << "},\n      \"error\": \"" << json_escape(r.error) << "\"\n    }";
    }
    f << "\n  ]\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv;
    std::string ids_arg;
    std::string out_csv;
    std::string out_json;
    bool audit_mode = false;
    std::vector<int> audit_ks = {30, 40, 44};
    d3rs::EngineConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return std::string(argv[++i]);
        };
        if (a == "--puzzles") puzzles_csv = next_val();
        else if (a == "--ids") ids_arg = next_val();
        else if (a == "--out-csv") out_csv = next_val();
        else if (a == "--out-json") out_json = next_val();
        else if (a == "--audit") audit_mode = true;
        else if (a == "--audit-ks") {
            audit_ks.clear();
            for (const auto& s : split_comma(next_val())) audit_ks.push_back(std::stoi(s));
        } else if (a == "--k-init") cfg.k_init = std::stoi(next_val());
        else if (a == "--k-max") cfg.k_max = std::stoi(next_val());
        else if (a == "--max-d3") cfg.max_d3 = std::stoull(next_val());
        else if (a == "--rebuild-batch") cfg.rebuild_batch = std::max(1, std::stoi(next_val()));
        else if (a == "--seconds-per-puzzle") cfg.time_limit_sec = std::stod(next_val());
        else if (a == "--threads") cfg.threads = std::max(1, std::stoi(next_val()));
        else if (a == "--seed") cfg.seed = std::stoull(next_val());
        else if (a == "--d3-b-d2-window") cfg.search_params.d3_b_d2_window = std::stoull(next_val());
        else if (a == "--d3-b-d3-window") cfg.search_params.d3_b_d3_window = std::stoull(next_val());
        else if (a == "--d3-d1-d2-window") cfg.search_params.d3_d1_d2_window = std::stoull(next_val());
        else if (a == "--d3-d1-d3-window") cfg.search_params.d3_d1_d3_window = std::stoull(next_val());
        else if (a == "--no-rolling") cfg.enable_rolling = false;
        else if (a == "--no-bonus") cfg.inject_bonus = false;
        else if (a == "--no-d1-d1") cfg.include_d1_d1 = false;
        else {
            std::cerr << "Unknown option: " << a << "\n";
            return 2;
        }
    }

    if (puzzles_csv.empty()) {
        std::cerr << "Usage: d3_rolling_synth --puzzles <csv> [--ids <file|list>] [--out-csv <csv>] [--out-json <json>] [--audit]\n";
        return 2;
    }

    auto all_puzzles = d3rs::load_puzzles_csv(puzzles_csv);
    auto id_filter = load_id_filter(ids_arg);
    std::vector<d3rs::Puzzle> selected;
    for (auto& p : all_puzzles) {
        if (id_filter.empty() || id_filter.count(p.id)) selected.push_back(std::move(p));
    }

    if (audit_mode) {
        run_audit(selected, audit_ks, cfg.max_d3, cfg.threads, cfg.seed, out_json);
        return 0;
    }

    std::vector<d3rs::SolveResult> results;
    std::vector<std::pair<std::string, std::vector<d3rs::Instruction>>> csv_rows;
    int all_valid = 1;
    int total_ops = 0;
    int total_targets = 0;

    for (const auto& p : selected) {
        auto r = d3rs::RollingEngine::solve(p, cfg);
        total_ops += r.total_ops;
        total_targets += r.targets_total;
        if (!r.valid) all_valid = 0;
        std::cout << "[SOLVE] " << r.puzzle_id
                  << " valid=" << (r.valid ? 1 : 0)
                  << " ops=" << r.total_ops
                  << " (" << std::fixed << std::setprecision(3)
                  << (r.targets_total > 0 ? static_cast<double>(r.total_ops) / r.targets_total : 0.0) << "/t)"
                  << " setup=" << r.bank_setup_ops
                  << " dce=-" << r.dead_ops_removed
                  << " pk=" << r.peak_live_regs
                  << " maxD3=" << r.max_d3_unique_seen
                  << " rebuilds=" << r.table_rebuilds
                  << " t=" << std::setprecision(1) << r.elapsed_sec << "s"
                  << " (tbl=" << r.total_table_build_sec << "s srch=" << r.total_search_sec << "s)";
        if (!r.error.empty()) std::cout << " ERR=" << r.error;
        std::cout << "\n" << std::flush;

        csv_rows.emplace_back(r.puzzle_id, r.program);
        results.push_back(std::move(r));
    }

    if (!out_csv.empty()) {
        d3rs::write_submission_csv(out_csv, csv_rows);
    }
    if (!out_json.empty()) {
        write_results_json(out_json, results);
    }

    std::cout << "[SUMMARY] puzzles=" << results.size()
              << " all_valid=" << all_valid
              << " total_ops=" << total_ops
              << " ops/t=" << std::fixed << std::setprecision(4)
              << (total_targets > 0 ? static_cast<double>(total_ops) / total_targets : 0.0) << "\n";
    return all_valid ? 0 : 1;
}
