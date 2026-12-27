// Clean-room CLI driver for JointBasis-D3-Exact (Santa 2026 - The Elf Calculator).

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "joint_basis_solver.hpp"
#include "verifier.hpp"

namespace {

std::vector<std::string> parse_csv_row(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool in_quotes = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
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
            if (c == '"') in_quotes = true;
            else if (c == ',') {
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

std::vector<int64_t> parse_int_list(const std::string& s) {
    std::vector<int64_t> vals;
    std::size_t i = 0U;
    while (i < s.size()) {
        while (i < s.size() && !std::isdigit(static_cast<unsigned char>(s[i])) && s[i] != '-') ++i;
        if (i >= s.size()) break;
        bool neg = false;
        if (s[i] == '-') {
            neg = true;
            ++i;
        }
        int64_t v = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            v = v * 10 + (s[i] - '0');
            ++i;
        }
        vals.push_back(neg ? -v : v);
    }
    return vals;
}

std::unordered_map<std::string, santa2026::Puzzle> load_puzzles_csv(
    const std::string& path,
    std::vector<std::string>& out_order) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open puzzles CSV: " + path);
    std::string line;
    if (!std::getline(in, line)) throw std::runtime_error("Empty puzzles CSV: " + path);
    std::unordered_map<std::string, santa2026::Puzzle> out;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (cols.size() < 5U) continue;
        santa2026::Puzzle p{};
        p.id = cols[0];
        p.starting_values = parse_int_list(cols[1]);
        p.targets = parse_int_list(cols[2]);
        p.value_limit = std::stoll(cols[3]);
        p.registers = std::stoi(cols[4]);
        out_order.push_back(p.id);
        out[p.id] = std::move(p);
    }
    return out;
}

std::unordered_map<std::string, std::vector<santa2026::Instruction>> load_programs_csv(
    const std::string& path) {
    std::unordered_map<std::string, std::vector<santa2026::Instruction>> out;
    if (path.empty()) return out;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open init CSV: " + path);
    std::string line;
    if (!std::getline(in, line)) return out;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (cols.size() < 2U) continue;
        std::vector<santa2026::Instruction> prog;
        std::string err;
        if (santa2026::parse_program_json(cols[1], prog, err)) {
            out[cols[0]] = std::move(prog);
        }
    }
    return out;
}

std::vector<std::string> parse_ids_arg(const std::string& spec) {
    std::vector<std::string> ids;
    namespace fs = std::filesystem;
    if (fs::is_regular_file(spec)) {
        std::ifstream in(spec);
        std::stringstream buf;
        buf << in.rdbuf();
        const std::string s = buf.str();
        // Extract quoted puzzle ids ("scored_..." or "practice_..." or strings in JSON array / "id":"...")
        std::size_t pos = 0U;
        while (pos < s.size()) {
            const std::size_t q1 = s.find('"', pos);
            if (q1 == std::string::npos) break;
            const std::size_t q2 = s.find('"', q1 + 1U);
            if (q2 == std::string::npos) break;
            const std::string tok = s.substr(q1 + 1U, q2 - q1 - 1U);
            pos = q2 + 1U;
            if (tok == "id") {
                const std::size_t vq1 = s.find('"', pos);
                if (vq1 == std::string::npos) break;
                const std::size_t vq2 = s.find('"', vq1 + 1U);
                if (vq2 == std::string::npos) break;
                ids.push_back(s.substr(vq1 + 1U, vq2 - vq1 - 1U));
                pos = vq2 + 1U;
            } else if (tok.rfind("scored_", 0) == 0 || tok.rfind("practice_", 0) == 0) {
                if (std::find(ids.begin(), ids.end(), tok) == ids.end()) {
                    ids.push_back(tok);
                }
            }
        }
        return ids;
    }

    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const std::size_t a = item.find_first_not_of(" \t\r\n");
        const std::size_t b = item.find_last_not_of(" \t\r\n");
        if (a != std::string::npos) ids.push_back(item.substr(a, b - a + 1U));
    }
    return ids;
}

void write_submission_csv(
    const std::string& csv_path,
    const std::vector<std::string>& ordered_ids,
    const std::unordered_map<std::string, std::vector<santa2026::Instruction>>& programs) {
    namespace fs = std::filesystem;
    fs::path p(csv_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream out(csv_path);
    if (!out) throw std::runtime_error("Cannot write output CSV: " + csv_path);
    out << "id,program\n";
    for (const auto& id : ordered_ids) {
        auto it = programs.find(id);
        if (it == programs.end()) continue;
        const std::string s = santa2026::serialize_program(it->second);
        out << id << ",\"";
        for (char c : s) {
            if (c == '"') out << "\"\"";
            else out << c;
        }
        out << "\"\n";
    }
}

void write_puzzle_json(
    const std::filesystem::path& path,
    const std::string& id,
    const joint_basis_d3::SolverResult& r) {
    std::ofstream out(path);
    if (!out) return;
    const double qr_avg_ops =
        (r.stats.qr_closer_calls > 0)
            ? (static_cast<double>(r.stats.qr_closer_total_ops) / static_cast<double>(r.stats.qr_closer_calls))
            : 0.0;
    out << "{\n"
        << "  \"id\": \"" << id << "\",\n"
        << "  \"valid\": " << (r.ok ? "true" : "false") << ",\n"
        << "  \"init_ops\": " << r.init_ops << ",\n"
        << "  \"init_peak\": " << r.init_peak << ",\n"
        << "  \"best_ops\": " << r.best_ops << ",\n"
        << "  \"best_peak\": " << r.best_peak << ",\n"
        << "  \"delta_ops\": " << (r.best_ops - r.init_ops) << ",\n"
        << "  \"elapsed_sec\": " << std::fixed << std::setprecision(3) << r.elapsed_sec << ",\n"
        << "  \"ram_budget_bytes\": " << r.ram_budget_bytes << ",\n"
        << "  \"stats\": {\n"
        << "    \"d3_builds\": " << r.stats.d3_builds << ",\n"
        << "    \"cached_d3_entries\": " << r.stats.cached_d3_entries << ",\n"
        << "    \"cached_d3_build_sec\": " << std::fixed << std::setprecision(3) << r.stats.cached_d3_build_sec << ",\n"
        << "    \"d3_max_entries\": " << r.stats.d3_max_entries << ",\n"
        << "    \"d3_table_bytes\": " << r.stats.d3_table_bytes << ",\n"
        << "    \"d3_direct_hits\": " << r.stats.d3_direct_hits << ",\n"
        << "    \"rev_multi_bridge_hits\": " << r.stats.rev_multi_bridge_hits << ",\n"
        << "    \"overshoot_div_hits\": " << r.stats.overshoot_div_hits << ",\n"
        << "    \"overshoot_div_ops_saved\": " << r.stats.overshoot_div_ops_saved << ",\n"
        << "    \"multi_qr_single_hits\": " << r.stats.multi_qr_single_hits << ",\n"
        << "    \"multi_qr_pair_hits\": " << r.stats.multi_qr_pair_hits << ",\n"
        << "    \"overshoot_multi_qr_hits\": " << r.stats.overshoot_multi_qr_hits << ",\n"
        << "    \"qr_closer_calls\": " << r.stats.qr_closer_calls << ",\n"
        << "    \"qr_closer_total_ops\": " << r.stats.qr_closer_total_ops << ",\n"
        << "    \"qr_closer_avg_ops\": " << std::fixed << std::setprecision(3) << qr_avg_ops << ",\n"
        << "    \"qr_closer_overshoot_hits\": " << r.stats.qr_closer_overshoot_hits << ",\n"
        << "    \"lns_attempts\": " << r.stats.lns_attempts << ",\n"
        << "    \"candidates_reaching_packer\": " << r.stats.candidates_reaching_packer << ",\n"
        << "    \"lns_accepts\": " << r.stats.lns_accepts << ",\n"
        << "    \"lns_ops_saved\": " << r.stats.lns_ops_saved << ",\n"
        << "    \"lns_peak_drops\": " << r.stats.lns_peak_drops << ",\n"
        << "    \"packer_remat_used\": " << r.stats.packer_remat_used << ",\n"
        << "    \"packer_c1_saved\": " << r.stats.packer_c1_saved << ",\n"
        << "    \"decile_prefix_attempts\": " << r.stats.decile_prefix.attempts << ",\n"
        << "    \"decile_prefix_accepts\": " << r.stats.decile_prefix.accepts << ",\n"
        << "    \"decile_prefix_ops_saved\": " << r.stats.decile_prefix.ops_saved << ",\n"
        << "    \"single_hub_attempts\": " << r.stats.multi_hub.attempts << ",\n"
        << "    \"single_hub_accepts\": " << r.stats.multi_hub.accepts << ",\n"
        << "    \"single_hub_ops_saved\": " << r.stats.multi_hub.ops_saved << ",\n"
        << "    \"multi_hub_accepts\": " << r.stats.multi_hub.accepts << ",\n"
        << "    \"multi_hub_ops_saved\": " << r.stats.multi_hub.ops_saved << ",\n"
        << "    \"multi_qr_pair_attempts\": " << r.stats.multi_qr_pair.attempts << ",\n"
        << "    \"multi_qr_pair_accepts\": " << r.stats.multi_qr_pair.accepts << ",\n"
        << "    \"multi_qr_pair_ops_saved\": " << r.stats.multi_qr_pair.ops_saved << ",\n"
        << "    \"worst_cone_attempts\": " << r.stats.worst_cone.attempts << ",\n"
        << "    \"worst_cone_accepts\": " << r.stats.worst_cone.accepts << ",\n"
        << "    \"worst_cone_ops_saved\": " << r.stats.worst_cone.ops_saved << "\n"
        << "  },\n"
        << "  \"program\": " << santa2026::serialize_program(r.program) << "\n"
        << "}\n";
}

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0 << " [options]\n"
              << "  --puzzles <csv>              Path to puzzles.csv (required)\n"
              << "  --init <csv>                 Path to init programs CSV (required for macro-lns)\n"
              << "  --mode <macro-lns|cold-basis> Solve mode (default: macro-lns)\n"
              << "  --ids <csv-ids|json-file>    Puzzle IDs to solve\n"
              << "  --seconds-per-puzzle <sec>   Time budget per puzzle (default: 60.0)\n"
              << "  --threads <N>                OpenMP threads (0 = auto, default: 0)\n"
              << "  --ram-gb <auto|N>            RAM budget for ExactD3Table (default: auto)\n"
              << "  --beam-width <N>             Parallel beam trajectories (default: 4)\n"
              << "  --max-remat-ops <N>          Max rematerialization ops for 48-reg packing (default: 48)\n"
              << "  --d3-pool-cap <N>            Max pool elements indexed in D3 (0 = auto)\n"
              << "  --seed <uint64>              PRNG seed (default: 430016)\n"
              << "  --out-csv <path>             Output submission CSV path\n"
              << "  --out-dir <dir>              Output directory for per-puzzle JSONs and summary.json\n"
              << "  --verbose                    Verbose logging\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_path;
    std::string init_path;
    std::string ids_arg;
    std::string out_csv;
    std::string out_dir;
    joint_basis_d3::SolverConfig cfg{};

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
            return argv[++i];
        };
        if (arg == "--puzzles") puzzles_path = need_val("--puzzles");
        else if (arg == "--init") init_path = need_val("--init");
        else if (arg == "--mode") {
            const std::string m = need_val("--mode");
            if (m == "macro-lns") cfg.mode = joint_basis_d3::SolveMode::MacroLns;
            else if (m == "cold-basis") cfg.mode = joint_basis_d3::SolveMode::ColdBasis;
            else {
                std::cerr << "Unknown --mode: " << m << "\n";
                return 2;
            }
        } else if (arg == "--ids") ids_arg = need_val("--ids");
        else if (arg == "--seconds-per-puzzle") cfg.time_budget_sec = std::stod(need_val("--seconds-per-puzzle"));
        else if (arg == "--threads") cfg.threads = std::stoi(need_val("--threads"));
        else if (arg == "--ram-gb") cfg.ram_gb_spec = need_val("--ram-gb");
        else if (arg == "--beam-width") cfg.beam_width = std::stoi(need_val("--beam-width"));
        else if (arg == "--max-remat-ops") cfg.max_remat_ops = std::stoi(need_val("--max-remat-ops"));
        else if (arg == "--d3-pool-cap") cfg.d3_pool_cap = std::stoi(need_val("--d3-pool-cap"));
        else if (arg == "--seed") cfg.seed = std::stoull(need_val("--seed"));
        else if (arg == "--out-csv") out_csv = need_val("--out-csv");
        else if (arg == "--out-dir") out_dir = need_val("--out-dir");
        else if (arg == "--verbose") cfg.verbose = true;
        else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (puzzles_path.empty()) {
        std::cerr << "Error: --puzzles is required.\n";
        print_usage(argv[0]);
        return 2;
    }

    try {
        std::vector<std::string> all_order;
        auto puzzles = load_puzzles_csv(puzzles_path, all_order);
        auto init_progs = load_programs_csv(init_path);

        std::vector<std::string> target_ids = ids_arg.empty() ? all_order : parse_ids_arg(ids_arg);
        if (target_ids.empty()) {
            std::cerr << "Error: no puzzles selected.\n";
            return 2;
        }

        joint_basis_d3::HostMemoryInfo mem_info{};
        const uint64_t budget_bytes = joint_basis_d3::parse_ram_budget_bytes(cfg.ram_gb_spec, uint64_t{240} << 30, &mem_info);
        int omp_max = 1;
#ifdef _OPENMP
        omp_max = omp_get_max_threads();
#endif
        std::cout << "[joint_basis_d3] mode="
                  << (cfg.mode == joint_basis_d3::SolveMode::MacroLns ? "macro-lns" : "cold-basis")
                  << " puzzles=" << target_ids.size()
                  << " sec/pz=" << cfg.time_budget_sec
                  << " threads=" << (cfg.threads > 0 ? cfg.threads : omp_max)
                  << " ram_spec=" << cfg.ram_gb_spec
                  << " ram_budget_gib=" << std::fixed << std::setprecision(2)
                  << (static_cast<double>(budget_bytes) / static_cast<double>(uint64_t{1} << 30))
                  << " host_avail_gib="
                  << (static_cast<double>(mem_info.effective_avail_bytes) / static_cast<double>(uint64_t{1} << 30))
                  << "\n"
                  << std::flush;

        namespace fs = std::filesystem;
        if (!out_dir.empty()) fs::create_directories(out_dir);

        std::unordered_map<std::string, std::vector<santa2026::Instruction>> best_progs;
        int total_init_ops = 0;
        int total_best_ops = 0;
        int total_init_pk48 = 0;
        int total_best_pk48 = 0;
        int valid_count = 0;
        joint_basis_d3::MoveStats agg{};

        const auto t_batch0 = std::chrono::steady_clock::now();

        for (std::size_t idx = 0; idx < target_ids.size(); ++idx) {
            const std::string& pid = target_ids[idx];
            auto pit = puzzles.find(pid);
            if (pit == puzzles.end()) {
                std::cerr << "[warn] Puzzle not found in CSV: " << pid << "\n";
                continue;
            }
            const auto& pz = pit->second;
            std::vector<santa2026::Instruction> init_p;
            auto iit = init_progs.find(pid);
            if (iit != init_progs.end()) init_p = iit->second;

            joint_basis_d3::SolverConfig pcfg = cfg;
            pcfg.seed = cfg.seed + static_cast<uint64_t>(idx) * 1009ULL;
            joint_basis_d3::JointBasisSolver solver(pcfg);
            joint_basis_d3::SolverResult r = solver.solve(pz, init_p);

            // Re-verify independently with santa2026::verify_program
            auto check_vr = santa2026::verify_program(pz, r.program, true);
            if (!check_vr.valid || check_vr.peak_live_regs > pz.registers) {
                std::cerr << "[ERROR] Verification failed on " << pid << ": " << check_vr.error << "\n";
                if (!init_p.empty()) {
                    r.program = init_p;
                    check_vr = santa2026::verify_program(pz, init_p, true);
                    r.ok = check_vr.valid;
                    r.best_ops = check_vr.length;
                    r.best_peak = check_vr.peak_live_regs;
                } else {
                    r.ok = false;
                }
            }

            if (r.ok) {
                ++valid_count;
                best_progs[pid] = r.program;
                total_init_ops += r.init_ops;
                total_best_ops += r.best_ops;
                if (r.init_peak >= pz.registers) ++total_init_pk48;
                if (r.best_peak >= pz.registers) ++total_best_pk48;
            }

            agg.d3_builds += r.stats.d3_builds;
            agg.cached_d3_entries = std::max(agg.cached_d3_entries, r.stats.cached_d3_entries);
            agg.cached_d3_build_sec += r.stats.cached_d3_build_sec;
            agg.d3_max_entries = std::max(agg.d3_max_entries, r.stats.d3_max_entries);
            agg.d3_table_bytes = std::max(agg.d3_table_bytes, r.stats.d3_table_bytes);
            agg.d3_direct_hits += r.stats.d3_direct_hits;
            agg.rev_multi_bridge_hits += r.stats.rev_multi_bridge_hits;
            agg.overshoot_div_hits += r.stats.overshoot_div_hits;
            agg.overshoot_div_ops_saved += r.stats.overshoot_div_ops_saved;
            agg.multi_qr_single_hits += r.stats.multi_qr_single_hits;
            agg.multi_qr_pair_hits += r.stats.multi_qr_pair_hits;
            agg.overshoot_multi_qr_hits += r.stats.overshoot_multi_qr_hits;
            agg.qr_closer_calls += r.stats.qr_closer_calls;
            agg.qr_closer_total_ops += r.stats.qr_closer_total_ops;
            agg.qr_closer_overshoot_hits += r.stats.qr_closer_overshoot_hits;
            agg.lns_attempts += r.stats.lns_attempts;
            agg.candidates_reaching_packer += r.stats.candidates_reaching_packer;
            agg.lns_accepts += r.stats.lns_accepts;
            agg.lns_ops_saved += r.stats.lns_ops_saved;
            agg.lns_peak_drops += r.stats.lns_peak_drops;
            agg.packer_remat_used += r.stats.packer_remat_used;
            agg.packer_c1_saved += r.stats.packer_c1_saved;
            agg.decile_prefix.attempts += r.stats.decile_prefix.attempts;
            agg.decile_prefix.accepts += r.stats.decile_prefix.accepts;
            agg.decile_prefix.ops_saved += r.stats.decile_prefix.ops_saved;
            agg.multi_hub.attempts += r.stats.multi_hub.attempts;
            agg.multi_hub.accepts += r.stats.multi_hub.accepts;
            agg.multi_hub.ops_saved += r.stats.multi_hub.ops_saved;
            agg.multi_qr_pair.attempts += r.stats.multi_qr_pair.attempts;
            agg.multi_qr_pair.accepts += r.stats.multi_qr_pair.accepts;
            agg.multi_qr_pair.ops_saved += r.stats.multi_qr_pair.ops_saved;
            agg.worst_cone.attempts += r.stats.worst_cone.attempts;
            agg.worst_cone.accepts += r.stats.worst_cone.accepts;
            agg.worst_cone.ops_saved += r.stats.worst_cone.ops_saved;

            const double pz_qr_avg =
                (r.stats.qr_closer_calls > 0)
                    ? (static_cast<double>(r.stats.qr_closer_total_ops) / static_cast<double>(r.stats.qr_closer_calls))
                    : 0.0;

            std::cout << "[" << (idx + 1U) << "/" << target_ids.size() << "] " << pid
                      << " valid=" << (r.ok ? 1 : 0)
                      << " ops=" << r.init_ops << "->" << r.best_ops
                      << " (delta=" << (r.best_ops - r.init_ops) << ")"
                      << " pk=" << r.init_peak << "->" << r.best_peak
                      << " d3=" << r.stats.cached_d3_entries
                      << " lns=" << r.stats.lns_attempts
                      << " pkr=" << r.stats.candidates_reaching_packer
                      << " acc=" << r.stats.lns_accepts
                      << " qr_pair=" << r.stats.multi_qr_pair_hits
                      << " oqr=" << r.stats.overshoot_multi_qr_hits
                      << " qr_avg=" << std::fixed << std::setprecision(2) << pz_qr_avg
                      << " dt=" << std::fixed << std::setprecision(1) << r.elapsed_sec << "s\n"
                      << std::flush;

            if (!out_dir.empty()) {
                write_puzzle_json(fs::path(out_dir) / (pid + ".json"), pid, r);
            }
            if (!out_csv.empty()) {
                write_submission_csv(out_csv, target_ids, best_progs);
            }
        }

        const double batch_sec = std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - t_batch0)
                                     .count();

        if (!out_dir.empty()) {
            std::ofstream sout(fs::path(out_dir) / "summary.json");
            if (sout) {
                const double agg_qr_avg =
                    (agg.qr_closer_calls > 0)
                        ? (static_cast<double>(agg.qr_closer_total_ops) / static_cast<double>(agg.qr_closer_calls))
                        : 0.0;
                sout << "{\n"
                     << "  \"valid_count\": " << valid_count << ",\n"
                     << "  \"total_puzzles\": " << target_ids.size() << ",\n"
                     << "  \"init_ops\": " << total_init_ops << ",\n"
                     << "  \"best_ops\": " << total_best_ops << ",\n"
                     << "  \"delta_ops\": " << (total_best_ops - total_init_ops) << ",\n"
                     << "  \"init_pk48\": " << total_init_pk48 << ",\n"
                     << "  \"best_pk48\": " << total_best_pk48 << ",\n"
                     << "  \"elapsed_sec\": " << std::fixed << std::setprecision(2) << batch_sec << ",\n"
                     << "  \"ram_budget_bytes\": " << budget_bytes << ",\n"
                     << "  \"d3_builds\": " << agg.d3_builds << ",\n"
                     << "  \"cached_d3_entries\": " << agg.cached_d3_entries << ",\n"
                     << "  \"cached_d3_build_sec\": " << std::fixed << std::setprecision(3) << agg.cached_d3_build_sec << ",\n"
                     << "  \"d3_max_entries\": " << agg.d3_max_entries << ",\n"
                     << "  \"d3_table_bytes\": " << agg.d3_table_bytes << ",\n"
                     << "  \"d3_direct_hits\": " << agg.d3_direct_hits << ",\n"
                     << "  \"rev_multi_bridge_hits\": " << agg.rev_multi_bridge_hits << ",\n"
                     << "  \"overshoot_div_hits\": " << agg.overshoot_div_hits << ",\n"
                     << "  \"overshoot_div_ops_saved\": " << agg.overshoot_div_ops_saved << ",\n"
                     << "  \"multi_qr_single_hits\": " << agg.multi_qr_single_hits << ",\n"
                     << "  \"multi_qr_pair_hits\": " << agg.multi_qr_pair_hits << ",\n"
                     << "  \"overshoot_multi_qr_hits\": " << agg.overshoot_multi_qr_hits << ",\n"
                     << "  \"qr_closer_calls\": " << agg.qr_closer_calls << ",\n"
                     << "  \"qr_closer_total_ops\": " << agg.qr_closer_total_ops << ",\n"
                     << "  \"qr_closer_avg_ops\": " << std::fixed << std::setprecision(3) << agg_qr_avg << ",\n"
                     << "  \"qr_closer_overshoot_hits\": " << agg.qr_closer_overshoot_hits << ",\n"
                     << "  \"lns_attempts\": " << agg.lns_attempts << ",\n"
                     << "  \"candidates_reaching_packer\": " << agg.candidates_reaching_packer << ",\n"
                     << "  \"lns_accepts\": " << agg.lns_accepts << ",\n"
                     << "  \"lns_ops_saved\": " << agg.lns_ops_saved << ",\n"
                     << "  \"lns_peak_drops\": " << agg.lns_peak_drops << ",\n"
                     << "  \"packer_remat_used\": " << agg.packer_remat_used << ",\n"
                     << "  \"packer_c1_saved\": " << agg.packer_c1_saved << ",\n"
                     << "  \"decile_prefix_attempts\": " << agg.decile_prefix.attempts << ",\n"
                     << "  \"decile_prefix_accepts\": " << agg.decile_prefix.accepts << ",\n"
                     << "  \"decile_prefix_ops_saved\": " << agg.decile_prefix.ops_saved << ",\n"
                     << "  \"single_hub_attempts\": " << agg.multi_hub.attempts << ",\n"
                     << "  \"single_hub_accepts\": " << agg.multi_hub.accepts << ",\n"
                     << "  \"single_hub_ops_saved\": " << agg.multi_hub.ops_saved << ",\n"
                     << "  \"multi_qr_pair_attempts\": " << agg.multi_qr_pair.attempts << ",\n"
                     << "  \"multi_qr_pair_accepts\": " << agg.multi_qr_pair.accepts << ",\n"
                     << "  \"multi_qr_pair_ops_saved\": " << agg.multi_qr_pair.ops_saved << ",\n"
                     << "  \"worst_cone_attempts\": " << agg.worst_cone.attempts << ",\n"
                     << "  \"worst_cone_accepts\": " << agg.worst_cone.accepts << ",\n"
                     << "  \"worst_cone_ops_saved\": " << agg.worst_cone.ops_saved << "\n"
                     << "}\n";
            }
        }

        return (valid_count == static_cast<int>(target_ids.size())) ? 0 : 1;
    } catch (const std::exception& ex) {
        std::cerr << "[FATAL] " << ex.what() << "\n";
        return 1;
    }
}
