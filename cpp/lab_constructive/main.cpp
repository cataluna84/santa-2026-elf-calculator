// Wave 26 Track A: Constructive Beam + Whole-DAG Trunk SA CLI (`lab_constructive`).
// Supports arms: a1_cone, a2_resid, a3_hcub, b1_cold_sa, b2_warm_sa.

#include "beam_whole_slp.hpp"
#include "common.hpp"
#include "heuristics.hpp"
#include "sa_trunk_slp.hpp"

#include <omp.h>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace lab_c;

namespace {

std::vector<std::string> parse_ids_arg(const std::string& arg) {
    std::vector<std::string> out;
    // Check if arg is an existing file path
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
    int init_ops = -1;
    int best_ops = -1;
    int peak_live = 0;
    int div_ops = 0;
    double bits_per_op = 0.0;
    std::array<int, 4> fo_hist{0, 0, 0, 0};  // fo=0, 1, 2, 3+
    uint64_t expansions_or_steps = 0;
    uint64_t sweeps_or_accepted = 0;
    uint64_t restarts_or_uphill = 0;
    uint64_t cascades = 0;
    std::array<MoveStats, 4> moves{};
    bool is_sa = false;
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
    std::string arm = "a2_resid";
    std::string init_csv;
    std::string out_csv;
    std::string out_json;
    double sec_per_puzzle = 30.0;
    int threads = 4;
    int beam_width = 256;
    uint64_t seed = 20262601ULL;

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
        else if (a == "--threads") threads = std::stoi(need("--threads"));
        else if (a == "--beam-width") beam_width = std::stoi(need("--beam-width"));
        else if (a == "--seed") seed = std::stoull(need("--seed"));
        else if (a == "--out-csv") out_csv = need("--out-csv");
        else if (a == "--out-json") out_json = need("--out-json");
        else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 2;
        }
    }

    if (puzzles_csv.empty() || ids_arg.empty() || out_csv.empty()) {
        std::cerr << "Usage: lab_constructive --puzzles <csv> --ids <ids|file> --arm <arm> "
                     "--out-csv <csv> [--init <csv>] [--out-json <json>] "
                     "[--seconds-per-puzzle S] [--threads T] [--beam-width W] [--seed N]\n";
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
        PuzzleHeurCtx ctx;
        ctx.init(pz);

        PuzzleTelemetry tel;
        tel.id = pid;
        tel.arm = arm;
        tel.K = ctx.K;

        const uint64_t p_seed = splitmix64(seed ^ static_cast<uint64_t>(idx + 1) * 0x9e3779b97f4a7c15ULL);

        if (arm == "a1_cone" || arm == "a2_resid" || arm == "a3_hcub") {
            BeamConfig bcfg;
            if (arm == "a1_cone") bcfg.heur = HeurKind::H_CONE;
            else if (arm == "a2_resid") bcfg.heur = HeurKind::H_RESID;
            else bcfg.heur = HeurKind::H_HCUB_COLD;
            bcfg.time_limit_sec = sec_per_puzzle;
            bcfg.beam_width = beam_width;
            bcfg.seed = p_seed;

            BeamResult br = run_beam_whole_slp(ctx, bcfg);
            tel.valid = br.valid;
            tel.init_ops = br.init_greedy_ops;
            tel.best_ops = br.best_ops;
            tel.peak_live = br.peak_live;
            tel.expansions_or_steps = br.states_expanded;
            tel.sweeps_or_accepted = br.sweeps;
            tel.restarts_or_uphill = br.restarts;
            tel.elapsed_s = br.elapsed_s;
            tel.time_to_best_s = br.time_to_best_s;
            tel.program_json = br.best_json;
            if (br.valid) fill_dag_metrics(pz, br.best_dag, br.best_json, tel);
        } else if (arm == "b1_cold_sa" || arm == "b2_warm_sa") {
            SaConfig scfg;
            scfg.warm_start = (arm == "b2_warm_sa" || !init_csv.empty());
            if (scfg.warm_start) {
                auto it = init_map.find(pid);
                if (it != init_map.end()) scfg.init_program_json = it->second;
                else scfg.warm_start = false;
            }
            scfg.time_limit_sec = sec_per_puzzle;
            scfg.seed = p_seed;

            SaResult sr = run_sa_trunk_slp(ctx, scfg);
            tel.is_sa = true;
            tel.valid = sr.valid;
            tel.init_ops = sr.init_ops;
            tel.best_ops = sr.best_ops;
            tel.peak_live = sr.peak_live;
            tel.expansions_or_steps = sr.total_steps;
            tel.sweeps_or_accepted = sr.total_accepted;
            tel.restarts_or_uphill = sr.total_uphill;
            tel.cascades = sr.uphill_cascades;
            tel.moves = sr.moves;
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
            std::cout << "[" << arm << "] " << r.id
                      << " valid=" << (r.valid ? 1 : 0)
                      << " init=" << r.init_ops
                      << " best=" << r.best_ops
                      << " pk=" << r.peak_live
                      << " b/op=" << std::fixed << std::setprecision(2) << r.bits_per_op
                      << " div=" << r.div_ops
                      << " steps=" << r.expansions_or_steps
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
        static constexpr const char* mnames[4] = {"trunk_swap", "pair_hub", "multi_rip", "compact_2for1"};
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            ofs << "    {"
                << "\"id\":\"" << r.id << "\","
                << "\"valid\":" << (r.valid ? "true" : "false") << ","
                << "\"K\":" << r.K << ","
                << "\"init_ops\":" << r.init_ops << ","
                << "\"best_ops\":" << r.best_ops << ","
                << "\"peak_live\":" << r.peak_live << ","
                << "\"div_ops\":" << r.div_ops << ","
                << "\"bits_per_op\":" << std::setprecision(4) << r.bits_per_op << ","
                << "\"fo_hist\":[" << r.fo_hist[0] << "," << r.fo_hist[1] << ","
                << r.fo_hist[2] << "," << r.fo_hist[3] << "],"
                << "\"steps\":" << r.expansions_or_steps << ","
                << "\"sweeps_or_acc\":" << r.sweeps_or_accepted << ","
                << "\"restarts_or_uphill\":" << r.restarts_or_uphill << ","
                << "\"cascades\":" << r.cascades << ","
                << "\"elapsed_s\":" << std::setprecision(2) << r.elapsed_s << ","
                << "\"time_to_best_s\":" << std::setprecision(2) << r.time_to_best_s;
            if (r.is_sa) {
                ofs << ",\"moves\":{";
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
                ofs << "}";
            }
            ofs << "}" << (i + 1 < results.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
    }

    std::cout << "=== DONE [" << arm << "] valid=" << valid_cnt << "/" << n_pz
              << " total_ops=" << total_ops
              << " wall=" << std::fixed << std::setprecision(2) << elapsed_sec(t_wall) << "s ===\n";
    return (valid_cnt == n_pz) ? 0 : 1;
}
