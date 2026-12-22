// Wave 28: TrunkSA-v3 CLI (`trunk_sa_v3`).
// Arms:
//   - cold_trunk_sa_v3 : Stage 1 (B/3+B/2 + Stage 1B 2B/3 & B-Midpoint) -> Stage 2 Upper-Scale SA
//   - warm_trunk_sa_v3 : Stage 2 Upper-Scale SA starting from --init head CSV
//   - cold_init_only   : Stage 1 only (diagnostic / ablation)

#include "cold_init.hpp"
#include "common.hpp"
#include "repair_engine.hpp"
#include "trunk_sa_v3.hpp"

#include <omp.h>

#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace tsa3;

namespace {

std::vector<std::string> parse_ids_arg(const std::string& arg) {
    std::vector<std::string> out;
    std::ifstream ifs(arg);
    if (ifs.good()) {
        std::string line;
        while (std::getline(ifs, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' '))
                line.pop_back();
            if (!line.empty()) out.push_back(line);
        }
        if (!out.empty()) return out;
    }
    std::stringstream ss(arg);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(tok);
    }
    return out;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else {
            out.push_back(c);
        }
    }
    return out;
}

struct PuzzleTelemetry {
    std::string id;
    std::string arm;
    bool valid = false;
    int K = 0;
    int max_bits = 0;
    int init_ops = -1;
    int s1_seed1 = -1;
    int s1_seed2 = -1;
    int s1_seed3 = -1;
    int s1_best = -1;
    std::string s1_src;
    int best_ops = -1;
    int peak_live = 0;
    int div_ops = 0;
    double bits_per_op = 0.0;
    std::array<int, 4> fo_hist{0, 0, 0, 0};
    // Hub bit-width histogram for fo >= 2 non-start nodes: <=4, 5-9, 10-14, 15-19, 20-24, 25-29, >=30
    std::array<int, 7> hub_bits{0, 0, 0, 0, 0, 0, 0};
    int t_reused = 0;
    uint64_t total_steps = 0;
    uint64_t total_accepted = 0;
    uint64_t total_uphill = 0;
    uint64_t cascades = 0;
    std::array<MoveStats, 5> moves{};
    double s1_elapsed_s = 0.0;
    double elapsed_s = 0.0;
    double time_to_best_s = 0.0;
    std::string program_json;
};

void fill_dag_metrics(const PuzzleData& pz, const SsaDag& dag, const std::string& pjson, PuzzleTelemetry& tel) {
    double bits_sum = 0.0;
    for (uint64_t t : pz.targets) bits_sum += std::log2(static_cast<double>(std::max<uint64_t>(t, 1)));
    tel.bits_per_op = (tel.best_ops > 0) ? (bits_sum / static_cast<double>(tel.best_ops)) : 0.0;

    auto vpz = pz.to_verifier_puzzle();
    auto vr = santa2026::verify_program_json(vpz, pjson, true);
    if (vr.valid) {
        tel.div_ops = vr.op_counts[3];
        tel.peak_live = vr.peak_live_regs;
    }
    auto fo = dag.compute_fanout();
    tel.fo_hist = {0, 0, 0, 0};
    tel.hub_bits = {0, 0, 0, 0, 0, 0, 0};
    tel.t_reused = 0;
    for (size_t i = 0; i < dag.nodes.size(); ++i) {
        if (dag.nodes[i].is_start) continue;
        int f = fo[i];
        if (dag.nodes[i].is_target && f >= 1) ++tel.t_reused;
        if (f == 0) tel.fo_hist[0]++;
        else if (f == 1) tel.fo_hist[1]++;
        else if (f == 2) tel.fo_hist[2]++;
        else tel.fo_hist[3]++;

        if (f >= 2) {
            int bl = bit_len(dag.nodes[i].val);
            if (bl <= 4) tel.hub_bits[0]++;
            else if (bl <= 9) tel.hub_bits[1]++;
            else if (bl <= 14) tel.hub_bits[2]++;
            else if (bl <= 19) tel.hub_bits[3]++;
            else if (bl <= 24) tel.hub_bits[4]++;
            else if (bl <= 29) tel.hub_bits[5]++;
            else tel.hub_bits[6]++;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv;
    std::string ids_arg;
    std::string arm = "cold_trunk_sa_v3";
    std::string init_csv;
    std::string out_csv;
    std::string out_json;
    double sec_per_puzzle = 180.0;
    double stage1_frac = 0.16;
    int threads = 4;
    uint64_t seed = 20280001ULL;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--puzzles") puzzles_csv = need("--puzzles");
        else if (a == "--ids") ids_arg = need("--ids");
        else if (a == "--arm") arm = need("--arm");
        else if (a == "--init") init_csv = need("--init");
        else if (a == "--seconds-per-puzzle") sec_per_puzzle = std::stod(need("--seconds-per-puzzle"));
        else if (a == "--stage1-frac") stage1_frac = std::stod(need("--stage1-frac"));
        else if (a == "--threads") threads = std::stoi(need("--threads"));
        else if (a == "--seed") seed = std::stoull(need("--seed"));
        else if (a == "--out-csv") out_csv = need("--out-csv");
        else if (a == "--out-json") out_json = need("--out-json");
        else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 2;
        }
    }

    if (puzzles_csv.empty() || ids_arg.empty() || out_csv.empty()) {
        std::cerr << "Usage: trunk_sa_v3 --puzzles <csv> --ids <ids|file> --arm <cold_trunk_sa_v3|warm_trunk_sa_v3|cold_init_only> "
                     "--out-csv <csv> [--init <csv>] [--out-json <json>] "
                     "[--seconds-per-puzzle S] [--stage1-frac F] [--threads T] [--seed N]\n";
        return 2;
    }

    auto puzzles = load_puzzles_csv(puzzles_csv);
    auto ordered_ids = parse_ids_arg(ids_arg);
    std::unordered_map<std::string, std::string> init_map;
    if (!init_csv.empty()) init_map = load_programs_csv(init_csv);

    for (const auto& pid : ordered_ids) {
        if (puzzles.find(pid) == puzzles.end()) {
            std::cerr << "Puzzle ID not found in CSV: " << pid << "\n";
            return 1;
        }
    }

    const int n_pz = static_cast<int>(ordered_ids.size());
    std::vector<PuzzleTelemetry> results(static_cast<size_t>(n_pz));

    omp_set_num_threads(std::max(1, threads));
    const auto t_wall = Clock::now();

    #pragma omp parallel for schedule(dynamic, 1)
    for (int idx = 0; idx < n_pz; ++idx) {
        const std::string& pid = ordered_ids[static_cast<size_t>(idx)];
        const PuzzleData& pz = puzzles.at(pid);
        PuzzleCtx ctx;
        ctx.init(pz);

        PuzzleTelemetry tel;
        tel.id = pid;
        tel.arm = arm;
        tel.K = ctx.K;
        tel.max_bits = ctx.max_bits;

        const uint64_t p_seed = splitmix64(seed ^ static_cast<uint64_t>(idx + 1) * 0x9e3779b97f4a7c15ULL);

        if (arm == "cold_init_only") {
            RepairScratch sc;
            Rng rng(p_seed);
            ColdInitSummary s1 = run_stage1_cold_init(ctx, sec_per_puzzle, sc, rng);
            tel.s1_seed1 = s1.seed1_best_ops;
            tel.s1_seed2 = s1.seed2_best_ops;
            tel.s1_seed3 = s1.seed3_best_ops;
            tel.s1_elapsed_s = s1.elapsed_s;
            tel.elapsed_s = s1.elapsed_s;
            if (!s1.basins.empty()) {
                tel.valid = true;
                tel.init_ops = s1.basins[0].ops;
                tel.s1_best = s1.basins[0].ops;
                tel.s1_src = s1.basins[0].source;
                tel.best_ops = s1.basins[0].ops;
                tel.peak_live = s1.basins[0].peak_live;
                tel.program_json = s1.basins[0].json;
                tel.time_to_best_s = s1.elapsed_s;
                fill_dag_metrics(pz, s1.basins[0].dag, s1.basins[0].json, tel);
            }
        } else if (arm == "cold_trunk_sa_v3" || arm == "warm_trunk_sa_v3") {
            TrunkSaConfig scfg;
            scfg.warm_start = (arm == "warm_trunk_sa_v3");
            if (scfg.warm_start) {
                auto it = init_map.find(pid);
                if (it != init_map.end()) scfg.init_program_json = it->second;
                else scfg.warm_start = false;
            }
            scfg.time_limit_sec = sec_per_puzzle;
            scfg.stage1_frac = stage1_frac;
            scfg.seed = p_seed;

            TrunkSaResult sr = run_trunk_sa_v3(ctx, scfg);
            tel.valid = sr.valid;
            tel.init_ops = sr.init_ops;
            tel.s1_seed1 = sr.stage1_seed1_ops;
            tel.s1_seed2 = sr.stage1_seed2_ops;
            tel.s1_seed3 = sr.stage1_seed3_ops;
            tel.s1_best = sr.stage1_best_ops;
            tel.s1_src = sr.stage1_best_src;
            tel.best_ops = sr.best_ops;
            tel.peak_live = sr.peak_live;
            tel.total_steps = sr.total_steps;
            tel.total_accepted = sr.total_accepted;
            tel.total_uphill = sr.total_uphill;
            tel.cascades = sr.uphill_cascades;
            tel.moves = sr.moves;
            tel.s1_elapsed_s = sr.stage1_elapsed_s;
            tel.elapsed_s = sr.elapsed_s;
            tel.time_to_best_s = sr.time_to_best_s;
            tel.program_json = sr.best_json;
            if (sr.valid) fill_dag_metrics(pz, sr.best_dag, sr.best_json, tel);
        } else {
            #pragma omp critical
            std::cerr << "Unknown arm: " << arm << "\n";
        }

        results[static_cast<size_t>(idx)] = std::move(tel);

        #pragma omp critical
        {
            const auto& r = results[static_cast<size_t>(idx)];
            double sps = (r.elapsed_s > r.s1_elapsed_s + 0.1)
                             ? (static_cast<double>(r.total_steps) / (r.elapsed_s - r.s1_elapsed_s))
                             : 0.0;
            std::cout << "[" << arm << "] " << r.id
                      << " (" << r.max_bits << "b K=" << r.K << ")"
                      << " valid=" << (r.valid ? 1 : 0)
                      << " s1=(" << r.s1_seed1 << "/" << r.s1_seed2 << "/" << r.s1_seed3 << ")"
                      << " init=" << r.init_ops
                      << " best=" << r.best_ops
                      << " pk=" << r.peak_live
                      << " h20+=" << (r.hub_bits[4] + r.hub_bits[5] + r.hub_bits[6])
                      << "(20-24:" << r.hub_bits[4] << ",25-29:" << r.hub_bits[5] << ",30+:" << r.hub_bits[6] << ")"
                      << " treuse=" << r.t_reused
                      << " steps=" << r.total_steps
                      << " (" << std::fixed << std::setprecision(1) << sps << "/s)"
                      << " mid_imp=" << r.moves[2].best_impr << "(-" << r.moves[2].ops_saved << ")"
                      << " dt=" << std::setprecision(1) << r.elapsed_s << "s\n"
                      << std::flush;
        }
    }

    std::unordered_map<std::string, std::string> out_progs;
    int valid_cnt = 0;
    int total_ops = 0;
    for (const auto& r : results) {
        if (r.valid) {
            ++valid_cnt;
            total_ops += r.best_ops;
            out_progs[r.id] = r.program_json;
        }
    }
    write_programs_csv(out_csv, ordered_ids, out_progs);

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n";
        ofs << "  \"arm\": \"" << json_escape(arm) << "\",\n";
        ofs << "  \"valid_count\": " << valid_cnt << ",\n";
        ofs << "  \"total_puzzles\": " << n_pz << ",\n";
        ofs << "  \"total_ops\": " << total_ops << ",\n";
        ofs << "  \"wall_sec\": " << std::fixed << std::setprecision(2) << elapsed_sec(t_wall) << ",\n";
        ofs << "  \"results\": [\n";
        static constexpr const char* mnames[5] = {
            "trunk_swap", "mega_hub_rr", "midpoint_hub_merge", "pair_tdiff", "compact_2for1"
        };
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            ofs << "    {"
                << "\"id\":\"" << r.id << "\","
                << "\"valid\":" << (r.valid ? "true" : "false") << ","
                << "\"K\":" << r.K << ","
                << "\"max_bits\":" << r.max_bits << ","
                << "\"init_ops\":" << r.init_ops << ","
                << "\"s1_seed1\":" << r.s1_seed1 << ","
                << "\"s1_seed2\":" << r.s1_seed2 << ","
                << "\"s1_seed3\":" << r.s1_seed3 << ","
                << "\"s1_best\":" << r.s1_best << ","
                << "\"s1_src\":\"" << json_escape(r.s1_src) << "\","
                << "\"best_ops\":" << r.best_ops << ","
                << "\"peak_live\":" << r.peak_live << ","
                << "\"div_ops\":" << r.div_ops << ","
                << "\"bits_per_op\":" << std::setprecision(4) << r.bits_per_op << ","
                << "\"fo_hist\":[" << r.fo_hist[0] << "," << r.fo_hist[1] << ","
                << r.fo_hist[2] << "," << r.fo_hist[3] << "],"
                << "\"hub_bits\":[" << r.hub_bits[0] << "," << r.hub_bits[1] << ","
                << r.hub_bits[2] << "," << r.hub_bits[3] << "," << r.hub_bits[4] << ","
                << r.hub_bits[5] << "," << r.hub_bits[6] << "],"
                << "\"t_reused\":" << r.t_reused << ","
                << "\"steps\":" << r.total_steps << ","
                << "\"accepted\":" << r.total_accepted << ","
                << "\"uphill\":" << r.total_uphill << ","
                << "\"cascades\":" << r.cascades << ","
                << "\"s1_elapsed_s\":" << std::setprecision(2) << r.s1_elapsed_s << ","
                << "\"elapsed_s\":" << std::setprecision(2) << r.elapsed_s << ","
                << "\"time_to_best_s\":" << std::setprecision(2) << r.time_to_best_s
                << ",\"moves\":{";
            for (int m = 0; m < 5; ++m) {
                if (m > 0) ofs << ",";
                ofs << "\"" << mnames[m] << "\":{"
                    << "\"prop\":" << r.moves[static_cast<size_t>(m)].proposals << ","
                    << "\"valid\":" << r.moves[static_cast<size_t>(m)].valid << ","
                    << "\"acc\":" << r.moves[static_cast<size_t>(m)].accepted << ","
                    << "\"uphill\":" << r.moves[static_cast<size_t>(m)].uphill << ","
                    << "\"best_impr\":" << r.moves[static_cast<size_t>(m)].best_impr << ","
                    << "\"ops_saved\":" << r.moves[static_cast<size_t>(m)].ops_saved << "}";
            }
            ofs << "}}" << (i + 1 < results.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
    }

    std::cout << "=== DONE [" << arm << "] valid=" << valid_cnt << "/" << n_pz
              << " total_ops=" << total_ops
              << " wall=" << std::fixed << std::setprecision(2) << elapsed_sec(t_wall) << "s ===\n";
    return (valid_cnt == n_pz) ? 0 : 1;
}
