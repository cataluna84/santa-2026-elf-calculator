#include "dag.hpp"
#include "liveness.hpp"
#include "optimizer.hpp"
#include "portfolio.hpp"
#include "types.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace mps;

namespace {

std::vector<std::string> split_csv_ids(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == ',') {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        } else if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

struct PuzzleRunStat {
    std::string id;
    int init_ops = 0;
    int final_ops = 0;
    int init_peak = 0;
    int stage_a_peak = 0;
    int pure_topo_peak = 0;
    int final_peak = 0;
    int init_steps_at_peak = 0;
    int final_steps_at_peak = 0;
    int64_t init_sum_live = 0;
    int64_t final_sum_live = 0;
    int stage_a_best_strategy = 0;
    int dedup_saved_ops = 0;
    int dce_saved_ops = 0;
    bool accepted = false;
    MoveStats mstats;
    double stage_a_ms = 0.0;
    double stage_b_ms = 0.0;
    double stage_c_ms = 0.0;
    double total_ms = 0.0;
};

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_path;
    std::string init_path;
    std::string ids_arg;
    std::string out_csv;
    std::string out_json;
    double seconds_tier1 = 55.0;
    double seconds_tier2 = 40.0;
    double pure_topo_fraction = 0.62;
    int threads = 4;
    uint64_t base_seed = 10201;
    bool enable_cross_recipes = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--puzzles") puzzles_path = need("--puzzles");
        else if (a == "--init") init_path = need("--init");
        else if (a == "--ids") ids_arg = need("--ids");
        else if (a == "--out-csv") out_csv = need("--out-csv");
        else if (a == "--out-json") out_json = need("--out-json");
        else if (a == "--seconds-tier1") seconds_tier1 = std::stod(need("--seconds-tier1"));
        else if (a == "--seconds-tier2") seconds_tier2 = std::stod(need("--seconds-tier2"));
        else if (a == "--pure-topo-frac") pure_topo_fraction = std::stod(need("--pure-topo-frac"));
        else if (a == "--threads") threads = std::stoi(need("--threads"));
        else if (a == "--seed") base_seed = std::stoull(need("--seed"));
        else if (a == "--no-cross-recipes") enable_cross_recipes = false;
        else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 2;
        }
    }

    if (puzzles_path.empty() || init_path.empty() || out_csv.empty() || out_json.empty()) {
        std::cerr << "Usage: min_peak_sched --puzzles <csv> --init <csv> [--ids a,b,...] "
                     "--out-csv <csv> --out-json <json> [--seconds-tier1 55] [--seconds-tier2 40] "
                     "[--threads 4] [--seed 10201]\n";
        return 2;
    }

    auto puzzles = load_puzzles_csv(puzzles_path);
    auto init_progs = load_programs_csv(init_path);

    std::vector<std::string> target_ids;
    if (!ids_arg.empty()) {
        target_ids = split_csv_ids(ids_arg);
    } else {
        for (const auto& kv : init_progs) target_ids.push_back(kv.first);
        std::sort(target_ids.begin(), target_ids.end());
    }

    std::vector<std::pair<std::string, std::string>> csv_rows;
    csv_rows.reserve(target_ids.size());
    std::vector<PuzzleRunStat> all_stats;
    all_stats.reserve(target_ids.size());

    int total_init_ops = 0;
    int total_final_ops = 0;
    int total_pk_drop = 0;
    int freed_pk48 = 0;

    for (size_t idx = 0; idx < target_ids.size(); ++idx) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string& pid = target_ids[idx];
        const Puzzle& puz = puzzles.at(pid);
        const Program& init_prog = init_progs.at(pid);

        VerifyReport init_rep = verify_program_exact(puz, init_prog);
        if (!init_rep.valid) {
            std::cerr << "FATAL: invalid init program for " << pid << ": " << init_rep.error << "\n";
            return 1;
        }

        double budget = (init_rep.peak_live_regs >= puz.registers) ? seconds_tier1 : seconds_tier2;
        uint64_t pseed = base_seed + static_cast<uint64_t>(idx + 1) * 0x9e3779b97f4a7c15ULL;

        ExtractedDag ex_dedup = extract_value_dag(puz, init_prog, true);
        ExtractedDag ex_exact = extract_value_dag(puz, init_prog, false);

        OptimizeResult best_res;
        int dedup_saved = 0;

        if (ex_dedup.dag.num_ops < ex_exact.dag.num_ops) {
            // Try deduplicated (strictly shorter!) DAG first with 35% of budget.
            SolverOptions dopt;
            dopt.seconds_budget = budget * 0.35;
            dopt.pure_topo_fraction = pure_topo_fraction;
            dopt.threads = threads;
            dopt.seed = pseed ^ 0x1111111111111111ULL;
            dopt.enable_cross_recipes = enable_cross_recipes;
            OptimizeResult dres = optimize_dag(ex_dedup.dag, ex_dedup.init_ord, dopt);

            if (dres.best_score.peak <= puz.registers) {
                // Deduplicated DAG fits in <= 48 regs! Spend remaining 65% pushing its peak even lower!
                SolverOptions dopt2 = dopt;
                dopt2.seconds_budget = budget * 0.65;
                dopt2.seed = pseed ^ 0x2222222222222222ULL;
                OptimizeResult dres2 = optimize_dag(dres.best_dag, dres.best_ord, dopt2);
                dres2.stage_a_ms += dres.stage_a_ms;
                dres2.stage_b_ms += dres.stage_b_ms;
                dres2.stage_c_ms += dres.stage_c_ms;
                best_res = std::move(dres2);
                dedup_saved = ex_exact.dag.num_ops - ex_dedup.dag.num_ops;
            } else {
                // Dedup needs > 48 regs; optimize exact-instance DAG with remaining 65% of budget.
                SolverOptions eopt;
                eopt.seconds_budget = budget * 0.65;
                eopt.pure_topo_fraction = pure_topo_fraction;
                eopt.threads = threads;
                eopt.seed = pseed;
                eopt.enable_cross_recipes = enable_cross_recipes;
                best_res = optimize_dag(ex_exact.dag, ex_exact.init_ord, eopt);
            }
        } else {
            SolverOptions eopt;
            eopt.seconds_budget = budget;
            eopt.pure_topo_fraction = pure_topo_fraction;
            eopt.threads = threads;
            eopt.seed = pseed;
            eopt.enable_cross_recipes = enable_cross_recipes;
            best_res = optimize_dag(ex_exact.dag, ex_exact.init_ord, eopt);
        }

        // Exact register allocation & independent replay verification
        Program chosen_prog = init_prog;
        VerifyReport chosen_rep = init_rep;
        bool accepted = false;

        Program cand_prog;
        if (allocate_registers(best_res.best_dag, best_res.best_ord, cand_prog)) {
            VerifyReport cand_rep = verify_program_exact(puz, cand_prog);
            if (cand_rep.valid) {
                bool strictly_better =
                    (cand_rep.length < init_rep.length) ||
                    (cand_rep.length == init_rep.length && cand_rep.peak_live_regs < init_rep.peak_live_regs);
                if (strictly_better) {
                    chosen_prog = std::move(cand_prog);
                    chosen_rep = cand_rep;
                    accepted = true;
                }
            }
        }

        const double total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();

        PuzzleRunStat st;
        st.id = pid;
        st.init_ops = init_rep.length;
        st.final_ops = chosen_rep.length;
        st.init_peak = init_rep.peak_live_regs;
        st.stage_a_peak = best_res.stage_a_score.peak;
        st.pure_topo_peak = best_res.pure_topo_score.peak;
        st.final_peak = chosen_rep.peak_live_regs;
        st.init_steps_at_peak = init_rep.steps_at_peak;
        st.final_steps_at_peak = chosen_rep.steps_at_peak;
        st.init_sum_live = init_rep.sum_live;
        st.final_sum_live = chosen_rep.sum_live;
        st.stage_a_best_strategy = best_res.stage_a_best_strategy;
        st.dedup_saved_ops = (chosen_rep.length < init_rep.length) ? dedup_saved : 0;
        st.dce_saved_ops = (chosen_rep.length < init_rep.length)
                               ? std::max(0, (init_rep.length - chosen_rep.length) - st.dedup_saved_ops)
                               : 0;
        st.accepted = accepted;
        st.mstats = best_res.stats;
        st.stage_a_ms = best_res.stage_a_ms;
        st.stage_b_ms = best_res.stage_b_ms;
        st.stage_c_ms = best_res.stage_c_ms;
        st.total_ms = total_ms;

        total_init_ops += st.init_ops;
        total_final_ops += st.final_ops;
        total_pk_drop += (st.init_peak - st.final_peak);
        if (st.init_peak == 48 && st.final_peak < 48) ++freed_pk48;

        csv_rows.emplace_back(pid, serialize_program(chosen_prog));
        all_stats.push_back(st);

        std::printf("[%2zu/%2zu] %s ops=%d->%d(%+d) peak=%d->%d(%+d) [A:%d B:%d] atPk=%d->%d moves(sh=%llu bl=%llu sw=%llu lns=%llu rw=%llu) %.1fs\n",
                    idx + 1, target_ids.size(), pid.c_str(),
                    st.init_ops, st.final_ops, st.final_ops - st.init_ops,
                    st.init_peak, st.final_peak, st.final_peak - st.init_peak,
                    st.stage_a_peak, st.pure_topo_peak,
                    st.init_steps_at_peak, st.final_steps_at_peak,
                    static_cast<unsigned long long>(st.mstats.shift_accepts),
                    static_cast<unsigned long long>(st.mstats.block_accepts),
                    static_cast<unsigned long long>(st.mstats.swap_accepts),
                    static_cast<unsigned long long>(st.mstats.lns_accepts),
                    static_cast<unsigned long long>(st.mstats.rewire_accepts),
                    st.total_ms / 1000.0);
        std::fflush(stdout);
    }

    // Write output CSV
    {
        std::ofstream cf(out_csv);
        if (!cf) {
            std::cerr << "Cannot write output CSV: " << out_csv << "\n";
            return 1;
        }
        cf << "id,program\n";
        for (const auto& kv : csv_rows) {
            cf << kv.first << "," << csv_escape(kv.second) << "\n";
        }
    }

    // Write output JSON stats
    {
        std::ofstream jf(out_json);
        if (!jf) {
            std::cerr << "Cannot write output JSON: " << out_json << "\n";
            return 1;
        }
        jf << "{\n";
        jf << "  \"n_puzzles\": " << all_stats.size() << ",\n";
        jf << "  \"total_init_ops\": " << total_init_ops << ",\n";
        jf << "  \"total_final_ops\": " << total_final_ops << ",\n";
        jf << "  \"total_pk_drop\": " << total_pk_drop << ",\n";
        jf << "  \"freed_pk48\": " << freed_pk48 << ",\n";
        jf << "  \"results\": [\n";
        for (size_t i = 0; i < all_stats.size(); ++i) {
            const auto& s = all_stats[i];
            jf << "    {"
               << "\"id\":\"" << json_escape(s.id) << "\","
               << "\"init_ops\":" << s.init_ops << ","
               << "\"final_ops\":" << s.final_ops << ","
               << "\"init_peak\":" << s.init_peak << ","
               << "\"stage_a_peak\":" << s.stage_a_peak << ","
               << "\"pure_topo_peak\":" << s.pure_topo_peak << ","
               << "\"final_peak\":" << s.final_peak << ","
               << "\"init_steps_at_peak\":" << s.init_steps_at_peak << ","
               << "\"final_steps_at_peak\":" << s.final_steps_at_peak << ","
               << "\"init_sum_live\":" << s.init_sum_live << ","
               << "\"final_sum_live\":" << s.final_sum_live << ","
               << "\"stage_a_best_strategy\":" << s.stage_a_best_strategy << ","
               << "\"dedup_saved_ops\":" << s.dedup_saved_ops << ","
               << "\"dce_saved_ops\":" << s.dce_saved_ops << ","
               << "\"accepted\":" << (s.accepted ? "true" : "false") << ","
               << "\"shift_tries\":" << s.mstats.shift_tries << ","
               << "\"shift_accepts\":" << s.mstats.shift_accepts << ","
               << "\"block_tries\":" << s.mstats.block_tries << ","
               << "\"block_accepts\":" << s.mstats.block_accepts << ","
               << "\"swap_tries\":" << s.mstats.swap_tries << ","
               << "\"swap_accepts\":" << s.mstats.swap_accepts << ","
               << "\"lns_tries\":" << s.mstats.lns_tries << ","
               << "\"lns_accepts\":" << s.mstats.lns_accepts << ","
               << "\"rewire_tries\":" << s.mstats.rewire_tries << ","
               << "\"rewire_accepts\":" << s.mstats.rewire_accepts << ","
               << "\"dce_op_wins\":" << s.mstats.dce_op_wins << ","
               << "\"ils_kicks\":" << s.mstats.ils_kicks << ","
               << "\"stage_a_ms\":" << std::fixed << std::setprecision(2) << s.stage_a_ms << ","
               << "\"stage_b_ms\":" << std::fixed << std::setprecision(2) << s.stage_b_ms << ","
               << "\"stage_c_ms\":" << std::fixed << std::setprecision(2) << s.stage_c_ms << ","
               << "\"total_ms\":" << std::fixed << std::setprecision(2) << s.total_ms
               << "}" << (i + 1 < all_stats.size() ? "," : "") << "\n";
        }
        jf << "  ]\n";
        jf << "}\n";
    }

    std::printf("[SUMMARY] puzzles=%zu ops=%d->%d(%+d) total_pk_drop=%d freed_pk48=%d\n",
                all_stats.size(), total_init_ops, total_final_ops, total_final_ops - total_init_ops,
                total_pk_drop, freed_pk48);
    return 0;
}
