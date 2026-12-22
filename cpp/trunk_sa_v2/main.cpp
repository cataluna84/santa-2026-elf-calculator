// Wave 27 Track A: TrunkSA-v2 CLI (`trunk_sa_v2`).
// Arms:
//   - cold_trunk_sa_v2 : Stage 1 Multi-Scale Cold Init -> Stage 2 Incremental TrunkSA-v2
//   - warm_trunk_sa_v2 : Stage 2 Incremental TrunkSA-v2 starting from --init head CSV
//   - cold_init_only   : Stage 1 Multi-Scale Cold Init only (diagnostic / ablation)

#include "cold_init.hpp"
#include "common.hpp"
#include "repair_engine.hpp"
#include "trunk_sa_v2.hpp"

#include <omp.h>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace tsa2;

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
    uint64_t total_steps = 0;
    uint64_t total_accepted = 0;
    uint64_t total_uphill = 0;
    uint64_t cascades = 0;
    std::array<MoveStats, 4> moves{};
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
    for (size_t i = 0; i < dag.nodes.size(); ++i) {
        if (dag.nodes[i].is_start) continue;
        int f = fo[i];
        if (f == 0) tel.fo_hist[0]++;
        else if (f == 1) tel.fo_hist[1]++;
        else if (f == 2) tel.fo_hist[2]++;
        else tel.fo_hist[3]++;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv;
    std::string ids_arg;
    std::string arm = "cold_trunk_sa_v2";
    std::string init_csv;
    std::string out_csv;
    std::string out_json;
    double sec_per_puzzle = 180.0;
    double stage1_frac = 0.16;
    int threads = 4;
    uint64_t seed = 20270001ULL;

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
        std::cerr << "Usage: trunk_sa_v2 --puzzles <csv> --ids <ids|file> --arm <cold_trunk_sa_v2|warm_trunk_sa_v2|cold_init_only> "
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
        } else if (arm == "cold_trunk_sa_v2" || arm == "warm_trunk_sa_v2") {
            TrunkSaConfig scfg;
            scfg.warm_start = (arm == "warm_trunk_sa_v2");
            if (scfg.warm_start) {
                auto it = init_map.find(pid);
                if (it != init_map.end()) scfg.init_program_json = it->second;
                else scfg.warm_start = false;
            }
            scfg.time_limit_sec = sec_per_puzzle;
            scfg.stage1_frac = stage1_frac;
            scfg.seed = p_seed;

            TrunkSaResult sr = run_trunk_sa_v2(ctx, scfg);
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
                      << " b/op=" << std::fixed << std::setprecision(2) << r.bits_per_op
                      << " div=" << r.div_ops
                      << " steps=" << r.total_steps
                      << " (" << std::setprecision(1) << sps << "/s)"
                      << " casc=" << r.cascades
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
        static constexpr const char* mnames[4] = {"trunk_swap", "mega_hub_rr", "pair_tdiff", "compact_2for1"};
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
                << "\"steps\":" << r.total_steps << ","
                << "\"accepted\":" << r.total_accepted << ","
                << "\"uphill\":" << r.total_uphill << ","
                << "\"cascades\":" << r.cascades << ","
                << "\"s1_elapsed_s\":" << std::setprecision(2) << r.s1_elapsed_s << ","
                << "\"elapsed_s\":" << std::setprecision(2) << r.elapsed_s << ","
                << "\"time_to_best_s\":" << std::setprecision(2) << r.time_to_best_s
                << ",\"moves\":{";
            for (int m = 0; m < 4; ++m) {
                if (m > 0) ofs << ",";
                ofs << "\"" << mnames[m] << "\":{"
                    << "\"prop\":" << r.moves[m].proposals << ","
                    << "\"valid\":" << r.moves[m].valid << ","
                    << "\"acc\":" << r.moves[m].accepted << ","
                    << "\"uphill\":" << r.moves[m].uphill << ","
                    << "\"best_impr\":" << r.moves[m].best_impr << ","
                    << "\"ops_saved\":" << r.moves[m].ops_saved << "}";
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
