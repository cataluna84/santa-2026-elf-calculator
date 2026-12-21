#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "cosynth_oracle.cuh"
#include "cosynth_solver.hpp"
#include "verifier.hpp"

namespace {

std::vector<std::string> parse_csv_row(const std::string& line) {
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
            if (c == '"') in_quotes = true;
            else if (c == ',') { fields.push_back(std::move(cur)); cur.clear(); }
            else if (c != '\r') cur.push_back(c);
        }
    }
    fields.push_back(std::move(cur));
    return fields;
}

std::vector<int64_t> parse_int_list(const std::string& s) {
    std::vector<int64_t> vals;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && !std::isdigit(static_cast<unsigned char>(s[i])) && s[i] != '-') ++i;
        if (i >= s.size()) break;
        bool neg = false;
        if (s[i] == '-') { neg = true; ++i; }
        int64_t v = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            v = v * 10 + (s[i] - '0');
            ++i;
        }
        vals.push_back(neg ? -v : v);
    }
    return vals;
}

std::unordered_map<std::string, santa2026::Puzzle> load_puzzles_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open puzzles CSV: " + path);
    std::string line;
    if (!std::getline(in, line)) throw std::runtime_error("Empty puzzles CSV: " + path);
    std::unordered_map<std::string, santa2026::Puzzle> out;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (cols.size() < 5) continue;
        santa2026::Puzzle p;
        p.id = cols[0];
        p.starting_values = parse_int_list(cols[1]);
        p.targets = parse_int_list(cols[2]);
        p.value_limit = std::stoll(cols[3]);
        p.registers = std::stoi(cols[4]);
        out[p.id] = std::move(p);
    }
    return out;
}

std::vector<std::string> parse_ids_spec(const std::string& ids_arg) {
    std::vector<std::string> ids;
    if (ids_arg.empty()) return ids;
    namespace fs = std::filesystem;
    std::error_code ec;
    if (ids_arg.find(',') == std::string::npos &&
        fs::exists(ids_arg, ec) && !ec && fs::is_regular_file(ids_arg, ec) && !ec) {
        std::ifstream in(ids_arg);
        std::string tok;
        while (in >> tok) {
            std::stringstream ss(tok);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) ids.push_back(item);
            }
        }
        return ids;
    }
    std::stringstream ss(ids_arg);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) ids.push_back(item);
    }
    return ids;
}

std::unordered_map<std::string, std::vector<santa2026::Instruction>> load_init_csv(const std::string& path) {
    std::unordered_map<std::string, std::vector<santa2026::Instruction>> out;
    if (path.empty()) return out;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open init CSV: " + path);
    std::string line;
    if (!std::getline(in, line)) return out;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (cols.size() < 2) continue;
        std::vector<santa2026::Instruction> prog;
        std::string err;
        if (santa2026::parse_program_json(cols[1], prog, err)) {
            out[cols[0]] = std::move(prog);
        }
    }
    return out;
}

void write_csv_atomic(
    const std::string& csv_path,
    const std::vector<std::string>& ordered_ids,
    const std::unordered_map<std::string, std::vector<santa2026::Instruction>>& progs) {
    if (csv_path.empty()) return;
    namespace fs = std::filesystem;
    fs::path p(csv_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    fs::path tmp = p;
    tmp += ".tmp";
    {
        std::ofstream out(tmp);
        if (!out) throw std::runtime_error("Cannot write CSV: " + tmp.string());
        out << "id,program\n";
        for (const auto& id : ordered_ids) {
            auto it = progs.find(id);
            if (it == progs.end()) continue;
            std::string s = santa2026::serialize_program(it->second);
            out << id << ",\"";
            for (char c : s) {
                if (c == '"') out << "\"\"";
                else out << c;
            }
            out << "\"\n";
        }
    }
    fs::rename(tmp, p);
}

void write_stats_json(
    const std::string& json_path,
    const std::string& device_name,
    size_t bloom_d3_bytes,
    const std::vector<cosynth::PuzzleAttribution>& attrs) {
    if (json_path.empty()) return;
    namespace fs = std::filesystem;
    fs::path p(json_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream out(p);
    if (!out) throw std::runtime_error("Cannot write stats JSON: " + json_path);

    int64_t sum_init = 0, sum_cold = 0, sum_lns = 0, sum_best = 0;
    int cold_valid = 0, lns_valid = 0, wins_vs_init = 0;
    int tot_tpl[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int tot_k[5] = {0, 0, 0, 0, 0};
    int tot_div = 0, tot_shift = 0, tot_tah = 0, tot_lns_acc = 0;
    double tot_ms = 0.0;
    for (const auto& a : attrs) {
        if (a.init_ops >= 0) sum_init += a.init_ops;
        if (a.cold_ops >= 0) { sum_cold += a.cold_ops; ++cold_valid; }
        if (a.lns_ops >= 0) { sum_lns += a.lns_ops; ++lns_valid; }
        if (a.best_ops >= 0) sum_best += a.best_ops;
        if (a.init_ops >= 0 && a.best_ops >= 0 && a.best_ops < a.init_ops) ++wins_vs_init;
        for (int i = 0; i < 8; ++i) tot_tpl[i] += a.tpl_hits[i];
        for (int i = 0; i < 5; ++i) tot_k[i] += a.cluster_k_hits[i];
        tot_div += a.exact_div_hits;
        tot_shift += a.shifted_hub_hits;
        tot_tah += a.target_as_hub_hits;
        tot_lns_acc += a.lns_accepted_moves;
        tot_ms += a.total_ms;
    }

    out << "{\n";
    out << "  \"device\": \"" << device_name << "\",\n";
    out << "  \"bloom_d3_mb\": " << (bloom_d3_bytes / (1024ULL * 1024ULL)) << ",\n";
    out << "  \"puzzles_count\": " << attrs.size() << ",\n";
    out << "  \"sum_init_ops\": " << sum_init << ",\n";
    out << "  \"sum_cold_ops\": " << sum_cold << ",\n";
    out << "  \"cold_valid\": " << cold_valid << ",\n";
    out << "  \"sum_lns_ops\": " << sum_lns << ",\n";
    out << "  \"lns_valid\": " << lns_valid << ",\n";
    out << "  \"sum_best_ops\": " << sum_best << ",\n";
    out << "  \"delta_best_vs_init\": " << (sum_best - sum_init) << ",\n";
    out << "  \"wins_vs_init\": " << wins_vs_init << ",\n";
    out << "  \"total_elapsed_sec\": " << (tot_ms / 1000.0) << ",\n";
    out << "  \"template_hits\": {\"T6_D2xD2_D1\":" << tot_tpl[0]
        << ",\"T7A_D3xD2_D1\":" << tot_tpl[1]
        << ",\"T7A_D3xD2_D2\":" << tot_tpl[2]
        << ",\"T7A_D2xD2_D3\":" << tot_tpl[3]
        << ",\"T7B_D3xD1_D1\":" << tot_tpl[4]
        << ",\"T7B_FACTOR\":" << tot_tpl[5]
        << ",\"T8_D3xD3_B\":" << tot_tpl[6]
        << ",\"T8_D3xD3_D1\":" << tot_tpl[7] << "},\n";
    out << "  \"cluster_k_hits\": {\"k1\":" << tot_k[1]
        << ",\"k2\":" << tot_k[2]
        << ",\"k3\":" << tot_k[3]
        << ",\"k4p\":" << tot_k[4] << "},\n";
    out << "  \"exact_div_hits\": " << tot_div << ",\n";
    out << "  \"shifted_hub_hits\": " << tot_shift << ",\n";
    out << "  \"target_as_hub_hits\": " << tot_tah << ",\n";
    out << "  \"lns_accepted_moves\": " << tot_lns_acc << ",\n";
    out << "  \"puzzles\": [\n";
    for (size_t i = 0; i < attrs.size(); ++i) {
        const auto& a = attrs[i];
        out << "    {\"id\":\"" << a.id
            << "\",\"init_ops\":" << a.init_ops
            << ",\"init_peak\":" << a.init_peak
            << ",\"cold_ops\":" << a.cold_ops
            << ",\"cold_peak\":" << a.cold_peak
            << ",\"lns_ops\":" << a.lns_ops
            << ",\"lns_peak\":" << a.lns_peak
            << ",\"best_ops\":" << a.best_ops
            << ",\"best_peak\":" << a.best_peak
            << ",\"best_source\":\"" << a.best_source
            << "\",\"delta\":" << ((a.init_ops >= 0 && a.best_ops >= 0) ? (a.best_ops - a.init_ops) : 0)
            << ",\"phase1_ms\":" << a.phase1_ms
            << ",\"phase2_ms\":" << a.phase2_ms
            << ",\"phase3_ms\":" << a.phase3_ms
            << ",\"total_ms\":" << a.total_ms
            << ",\"phase1_evals\":" << a.phase1_evals
            << ",\"lns_windows\":" << a.lns_windows_tried
            << ",\"lns_acc\":" << a.lns_accepted_moves
            << ",\"lns_k1\":" << a.lns_k1_moves
            << ",\"lns_multi\":" << a.lns_multi_moves
            << ",\"k_hits\":[" << a.cluster_k_hits[1] << "," << a.cluster_k_hits[2]
            << "," << a.cluster_k_hits[3] << "," << a.cluster_k_hits[4] << "]"
            << ",\"exact_div_hits\":" << a.exact_div_hits
            << ",\"shifted_hub_hits\":" << a.shifted_hub_hits
            << ",\"target_as_hub_hits\":" << a.target_as_hub_hits
            << ",\"d3_bloom_fpr\":" << a.d3_bloom_fpr
            << "}" << (i + 1 < attrs.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_path;
    std::string ids_arg;
    std::string init_csv;
    std::string out_csv;
    std::string out_cold_csv;
    std::string out_lns_csv;
    std::string stats_json;
    int gpu_id = 0;
    size_t bloom_mb = 10240;
    cosynth::SolverConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing arg for ") + flag);
            return argv[++i];
        };
        if (a == "--puzzles") puzzles_path = need("--puzzles");
        else if (a == "--ids") ids_arg = need("--ids");
        else if (a == "--init-csv") init_csv = need("--init-csv");
        else if (a == "--out-csv") out_csv = need("--out-csv");
        else if (a == "--out-cold-csv") out_cold_csv = need("--out-cold-csv");
        else if (a == "--out-lns-csv") out_lns_csv = need("--out-lns-csv");
        else if (a == "--stats-json") stats_json = need("--stats-json");
        else if (a == "--gpu") gpu_id = std::stoi(need("--gpu"));
        else if (a == "--bloom-mb") bloom_mb = static_cast<size_t>(std::stoull(need("--bloom-mb")));
        else if (a == "--seconds-per-puzzle") cfg.seconds_per_puzzle = std::stod(need("--seconds-per-puzzle"));
        else if (a == "--seed") cfg.seed = std::stoull(need("--seed"));
        else if (a == "--phase1-gens") cfg.phase1_gens = std::stoi(need("--phase1-gens"));
        else if (a == "--phase2-top-banks") cfg.phase2_top_banks = std::stoi(need("--phase2-top-banks"));
        else if (a == "--max-bank-size") cfg.max_bank_size = std::stoi(need("--max-bank-size"));
        else if (a == "--lns-window-size") cfg.lns_window_size = std::stoi(need("--lns-window-size"));
        else if (a == "--skip-cold") cfg.run_cold = false;
        else if (a == "--skip-lns") cfg.run_lns = false;
        else if (a == "--no-exact-div") cfg.include_exact_div = false;
        else if (a == "--no-t7b") cfg.include_t7b_factor = false;
        else if (a == "--no-t8") cfg.include_t8_d3xd3 = false;
        else if (a == "--no-shifted") cfg.include_shifted_hubs = false;
        else {
            std::cerr << "Unknown arg: " << a << "\n";
            return 2;
        }
    }

    if (puzzles_path.empty() || out_csv.empty()) {
        std::cerr << "Usage: cosynth_gpu --puzzles <puzzles.csv> --out-csv <out.csv> "
                     "[--ids <list|file>] [--init-csv <init.csv>] [--out-cold-csv <cold.csv>] "
                     "[--out-lns-csv <lns.csv>] [--stats-json <stats.json>] [--gpu 0] "
                     "[--bloom-mb 10240] [--seconds-per-puzzle 60]\n";
        return 2;
    }

    auto puzzles = load_puzzles_csv(puzzles_path);
    auto init_progs = load_init_csv(init_csv);
    std::vector<std::string> ids = parse_ids_spec(ids_arg);
    if (ids.empty()) {
        ids.reserve(puzzles.size());
        for (const auto& kv : puzzles) ids.push_back(kv.first);
        std::sort(ids.begin(), ids.end());
    }

    cosynth::CosynthOracle oracle;
    if (!oracle.init(gpu_id, bloom_mb, 256)) {
        std::cerr << "[cosynth_gpu] Failed to initialize GPU " << gpu_id << "\n";
        return 1;
    }
    std::cout << "[cosynth_gpu] GPU " << gpu_id << ": " << oracle.device_name()
              << " | D3 Bloom=" << (oracle.stats().bloom_d3_bytes / (1024ULL * 1024ULL)) << " MiB"
              << " | free_vram=" << (oracle.free_vram_bytes() / (1024ULL * 1024ULL)) << " MiB"
              << " | puzzles=" << ids.size()
              << " | sec/p=" << cfg.seconds_per_puzzle << std::endl;

    std::unordered_map<std::string, std::vector<santa2026::Instruction>> best_map;
    std::unordered_map<std::string, std::vector<santa2026::Instruction>> cold_map;
    std::unordered_map<std::string, std::vector<santa2026::Instruction>> lns_map;
    std::vector<cosynth::PuzzleAttribution> attrs;
    attrs.reserve(ids.size());

    for (size_t idx = 0; idx < ids.size(); ++idx) {
        const auto& id = ids[idx];
        auto pit = puzzles.find(id);
        if (pit == puzzles.end()) {
            std::cerr << "[WARN] Puzzle not found: " << id << "\n";
            continue;
        }
        const std::vector<santa2026::Instruction>* init_ptr = nullptr;
        auto iit = init_progs.find(id);
        if (iit != init_progs.end()) init_ptr = &iit->second;

        auto res = cosynth::solve_puzzle(oracle, pit->second, init_ptr, cfg);
        if (!res.best_program.empty()) best_map[id] = res.best_program;
        if (!res.cold_program.empty()) cold_map[id] = res.cold_program;
        if (!res.lns_program.empty()) lns_map[id] = res.lns_program;
        attrs.push_back(res.attr);

        int delta = (res.attr.init_ops >= 0 && res.attr.best_ops >= 0) ? (res.attr.best_ops - res.attr.init_ops) : 0;
        std::cout << "[" << (idx + 1) << "/" << ids.size() << "] " << id
                  << " init=" << res.attr.init_ops << "(pk" << res.attr.init_peak << ")"
                  << " cold=" << res.attr.cold_ops << "(pk" << res.attr.cold_peak << ")"
                  << " lns=" << res.attr.lns_ops << "(pk" << res.attr.lns_peak << ")"
                  << " best=" << res.attr.best_ops << "(pk" << res.attr.best_peak << ")"
                  << " delta=" << delta
                  << " src=" << res.attr.best_source
                  << " k=[1:" << res.attr.cluster_k_hits[1]
                  << ",2:" << res.attr.cluster_k_hits[2]
                  << ",3:" << res.attr.cluster_k_hits[3]
                  << ",4+:" << res.attr.cluster_k_hits[4] << "]"
                  << " div=" << res.attr.exact_div_hits
                  << " shift=" << res.attr.shifted_hub_hits
                  << " lns_acc=" << res.attr.lns_accepted_moves
                  << " t=" << (res.attr.total_ms / 1000.0) << "s" << std::endl;

        // Checkpoint atomically after every puzzle
        write_csv_atomic(out_csv, ids, best_map);
        if (!out_cold_csv.empty()) write_csv_atomic(out_cold_csv, ids, cold_map);
        if (!out_lns_csv.empty()) write_csv_atomic(out_lns_csv, ids, lns_map);
        if (!stats_json.empty()) write_stats_json(stats_json, oracle.device_name(), oracle.stats().bloom_d3_bytes, attrs);
    }

    oracle.shutdown();
    return 0;
}
