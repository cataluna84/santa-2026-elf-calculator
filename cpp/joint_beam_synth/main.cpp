#include "beam_solver.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<std::string> split_comma(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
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

std::string mode_to_str(jbs::ScoringMode m) {
    return (m == jbs::ScoringMode::DeepHubBonus) ? "deep_hub_bonus" : "add_mul_joint";
}

} // namespace

int main(int argc, char** argv) {
    std::string puzzles_path;
    std::string ids_arg;
    std::string mode_arg = "both"; // add_mul_joint | deep_hub_bonus | both
    std::string out_csv;
    std::string out_json;
    int beam_width = 32;
    int active_cap = 44;
    int max_steps = 520;
    double seconds_per_puzzle = 110.0;
    int threads = 4;
    uint64_t seed = 10701;
    bool run_portfolio = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for flag " + flag);
            }
            return argv[++i];
        };
        if (arg == "--puzzles") puzzles_path = need(arg);
        else if (arg == "--ids") ids_arg = need(arg);
        else if (arg == "--mode") mode_arg = need(arg);
        else if (arg == "--out-csv") out_csv = need(arg);
        else if (arg == "--out-json") out_json = need(arg);
        else if (arg == "--beam-width") beam_width = std::stoi(need(arg));
        else if (arg == "--active-cap") active_cap = std::stoi(need(arg));
        else if (arg == "--max-steps") max_steps = std::stoi(need(arg));
        else if (arg == "--seconds-per-puzzle") seconds_per_puzzle = std::stod(need(arg));
        else if (arg == "--threads") threads = std::stoi(need(arg));
        else if (arg == "--seed") seed = std::stoull(need(arg));
        else if (arg == "--no-portfolio") run_portfolio = false;
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 2;
        }
    }

    if (puzzles_path.empty() || ids_arg.empty()) {
        std::cerr << "Usage: joint_beam_synth --puzzles <csv> --ids <id1,id2,...> "
                     "[--mode add_mul_joint|deep_hub_bonus|both] [--beam-width 32] "
                     "[--active-cap 44] [--max-steps 520] [--seconds-per-puzzle 110] "
                     "[--threads 4] [--seed 10701] [--out-csv <csv>] [--out-json <json>]\n";
        return 2;
    }

    auto puzzles = jbs::load_puzzles_csv(puzzles_path);
    auto ids = split_comma(ids_arg);

    std::vector<jbs::ScoringMode> modes;
    if (mode_arg == "add_mul_joint") {
        modes.push_back(jbs::ScoringMode::AddMulJoint);
    } else if (mode_arg == "deep_hub_bonus") {
        modes.push_back(jbs::ScoringMode::DeepHubBonus);
    } else if (mode_arg == "both") {
        modes.push_back(jbs::ScoringMode::AddMulJoint);
        modes.push_back(jbs::ScoringMode::DeepHubBonus);
    } else {
        std::cerr << "Invalid --mode: " << mode_arg << "\n";
        return 2;
    }

    struct PuzzleRecord {
        std::string id;
        int n_starts = 0;
        int n_targets = 0;
        int max_bits = 0;
        std::string winning_mode;
        jbs::SolveResult best;
        std::vector<std::pair<std::string, jbs::SolveStats>> mode_stats;
    };

    std::vector<PuzzleRecord> records;
    records.reserve(ids.size());

    double per_mode_sec = seconds_per_puzzle / static_cast<double>(modes.size());

    for (size_t idx = 0; idx < ids.size(); ++idx) {
        const std::string& pid = ids[idx];
        auto it = puzzles.find(pid);
        if (it == puzzles.end()) {
            std::cerr << "Puzzle ID not found: " << pid << "\n";
            return 1;
        }
        const auto& pz = it->second;
        PuzzleRecord rec;
        rec.id = pid;
        rec.n_starts = static_cast<int>(pz.starting_values.size());
        rec.n_targets = static_cast<int>(pz.targets.size());
        for (uint64_t t : pz.targets) {
            rec.max_bits = std::max(rec.max_bits, jbs::bit_length_u64(t));
        }

        for (size_t mi = 0; mi < modes.size(); ++mi) {
            jbs::SolverConfig cfg;
            cfg.pot.mode = modes[mi];
            cfg.beam_width = beam_width;
            cfg.active_cap = active_cap;
            cfg.max_steps = max_steps;
            cfg.seconds_budget = per_mode_sec;
            cfg.threads = threads;
            cfg.seed = seed + static_cast<uint64_t>(idx) * 1009ULL + static_cast<uint64_t>(mi) * 37ULL;
            cfg.run_portfolio = run_portfolio;

            auto r = jbs::solve_puzzle_joint_beam(pz, cfg);
            auto vr = jbs::verify_program_strict(pz, r.program);
            if (!r.valid || !vr.valid) {
                std::cerr << "FATAL: Invalid program generated for " << pid
                          << " mode=" << mode_to_str(modes[mi])
                          << " err=" << vr.error << "\n";
                return 1;
            }

            std::string mname = mode_to_str(modes[mi]);
            rec.mode_stats.push_back({mname, r.stats});

            std::cout << "[" << pid << "][" << mname << "] "
                      << "ops=" << r.stats.final_ops
                      << " (" << std::fixed << std::setprecision(2) << r.stats.dag.ops_per_target << "/t, "
                      << r.stats.dag.bits_per_op << " b/op) "
                      << "depth=" << r.stats.dag.max_depth
                      << " shared=" << std::setprecision(1) << r.stats.dag.shared_computed_pct << "% "
                      << "beam=" << r.stats.beam_solved_targets << "/" << rec.n_targets
                      << " fb=" << r.stats.fallback_targets
                      << " d1=" << r.stats.d1_harvests
                      << " d2=" << r.stats.d2_harvests
                      << " pk=" << r.stats.peak_live_regs
                      << " runs=" << r.stats.runs_completed
                      << " w=" << r.stats.winning_beam_width
                      << " ms/step=" << std::setprecision(2) << r.stats.avg_ms_per_step
                      << " dt=" << std::setprecision(1) << r.stats.elapsed_sec << "s\n"
                      << std::flush;

            if (!rec.best.valid ||
                r.stats.final_ops < rec.best.stats.final_ops ||
                (r.stats.final_ops == rec.best.stats.final_ops &&
                 r.stats.peak_live_regs < rec.best.stats.peak_live_regs)) {
                rec.best = std::move(r);
                rec.winning_mode = mname;
            }
        }
        records.push_back(std::move(rec));
    }

    if (!out_csv.empty()) {
        std::ofstream ofs(out_csv);
        if (!ofs) {
            std::cerr << "Failed to open out-csv: " << out_csv << "\n";
            return 1;
        }
        ofs << "id,program\n";
        for (const auto& rec : records) {
            std::string pjson = jbs::format_program_json(rec.best.program);
            ofs << rec.id << ",\"";
            for (char c : pjson) {
                if (c == '"') ofs << "\"\"";
                else ofs << c;
            }
            ofs << "\"\n";
        }
    }

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        if (!ofs) {
            std::cerr << "Failed to open out-json: " << out_json << "\n";
            return 1;
        }
        auto write_stats = [&](const jbs::SolveStats& st) {
            ofs << "{"
                << "\"raw_ops\":" << st.raw_ops
                << ",\"final_ops\":" << st.final_ops
                << ",\"dce_removed\":" << st.dce_removed
                << ",\"beam_solved_targets\":" << st.beam_solved_targets
                << ",\"fallback_targets\":" << st.fallback_targets
                << ",\"d1_harvests\":" << st.d1_harvests
                << ",\"d2_harvests\":" << st.d2_harvests
                << ",\"direct_hits\":" << st.direct_hits
                << ",\"peak_live_regs\":" << st.peak_live_regs
                << ",\"steps_expanded\":" << st.steps_expanded
                << ",\"runs_completed\":" << st.runs_completed
                << ",\"winning_run\":" << st.winning_run
                << ",\"winning_beam_width\":" << st.winning_beam_width
                << ",\"first_run_ops\":" << st.first_run_ops
                << ",\"first_run_beam_solved\":" << st.first_run_beam_solved
                << ",\"avg_ms_per_step\":" << std::fixed << std::setprecision(4) << st.avg_ms_per_step
                << ",\"elapsed_sec\":" << std::setprecision(3) << st.elapsed_sec
                << ",\"max_dag_depth\":" << st.dag.max_depth
                << ",\"avg_dag_depth\":" << std::setprecision(3) << st.dag.avg_depth
                << ",\"shared_computed_nodes\":" << st.dag.shared_computed_nodes
                << ",\"shared_computed_pct\":" << std::setprecision(3) << st.dag.shared_computed_pct
                << ",\"shared_all_nodes\":" << st.dag.shared_all_nodes
                << ",\"shared_all_pct\":" << std::setprecision(3) << st.dag.shared_all_pct
                << ",\"bits_per_op\":" << std::setprecision(4) << st.dag.bits_per_op
                << ",\"ops_per_target\":" << std::setprecision(4) << st.dag.ops_per_target
                << "}";
        };

        ofs << "{\n  \"mode_arg\": \"" << json_escape(mode_arg) << "\",\n"
            << "  \"beam_width\": " << beam_width << ",\n"
            << "  \"active_cap\": " << active_cap << ",\n"
            << "  \"results\": [\n";
        for (size_t i = 0; i < records.size(); ++i) {
            const auto& rec = records[i];
            ofs << "    {\n"
                << "      \"puzzle_id\": \"" << json_escape(rec.id) << "\",\n"
                << "      \"n_starts\": " << rec.n_starts << ",\n"
                << "      \"n_targets\": " << rec.n_targets << ",\n"
                << "      \"max_bits\": " << rec.max_bits << ",\n"
                << "      \"winning_mode\": \"" << json_escape(rec.winning_mode) << "\",\n"
                << "      \"best\": ";
            write_stats(rec.best.stats);
            ofs << ",\n      \"modes\": {\n";
            for (size_t mi = 0; mi < rec.mode_stats.size(); ++mi) {
                ofs << "        \"" << json_escape(rec.mode_stats[mi].first) << "\": ";
                write_stats(rec.mode_stats[mi].second);
                ofs << (mi + 1 < rec.mode_stats.size() ? ",\n" : "\n");
            }
            ofs << "      }\n    }" << (i + 1 < records.size() ? ",\n" : "\n");
        }
        ofs << "  ]\n}\n";
    }

    return 0;
}
