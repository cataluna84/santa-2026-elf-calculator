// Stage 3 CLI: Compile MILP Cold Basins + Bounded-Depth (d <= 4) Exact Tail Compression
// + Diverse Basin Selection + Strict Verification.

#include "common.hpp"
#include "tail_compress.hpp"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

std::unordered_map<std::string, std::vector<sd2::SelectedBasin>> load_basins_txt(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open basins file: " + path);
    std::unordered_map<std::string, std::vector<sd2::SelectedBasin>> out;
    std::string line;
    std::string cur_pid;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string tok;
        iss >> tok;
        if (tok == "PUZZLE") {
            int nb = 0;
            iss >> cur_pid >> nb;
            out[cur_pid].clear();
        } else if (tok == "BASIN") {
            sd2::SelectedBasin b;
            int nc = 0, ne = 0;
            iss >> b.tag >> b.milp_obj >> nc >> ne;
            if (std::getline(ifs, line)) {
                std::istringstream cis(line);
                std::string ctok;
                cis >> ctok;  // CONSTS
                uint64_t cv = 0;
                while (cis >> cv) b.consts.push_back(cv);
            }
            b.edges.reserve(static_cast<std::size_t>(ne));
            for (int i = 0; i < ne; ++i) {
                if (!std::getline(ifs, line)) break;
                std::istringstream eis(line);
                std::string etok;
                int kind_i = 0, sb_i = 1;
                sd2::SelectedEdge e;
                eis >> etok >> e.dst_val >> kind_i >> e.p0_val >> e.p1_val
                    >> e.coeff_a >> e.coeff_b >> sb_i >> e.rem;
                e.kind = static_cast<sd2::EdgeKind>(kind_i);
                e.sign_b = static_cast<int8_t>(sb_i);
                b.edges.push_back(e);
            }
            out[cur_pid].push_back(std::move(b));
        }
    }
    return out;
}

struct PuzzleCompileReport {
    std::string id;
    bool valid = false;
    int best_pre_tail_ops = 0;
    int best_ops = 0;
    int best_peak = 0;
    int best_excl_ge3_cnt = 0;
    int best_excl_ge3_ops = 0;
    int total_single_hits = 0;
    int total_pair_hits = 0;
    int n_basins_compiled = 0;
    int n_basins_kept = 0;
    std::string best_tag;
    std::vector<int> kept_ops;
    std::vector<std::string> kept_tags;
    double elapsed_ms = 0.0;
};

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv;
    std::string ids_arg;
    std::string basins_txt;
    std::string out_csv;
    std::string out_basin_prefix;
    std::string out_json;
    int threads = 4;
    int keep_k = 3;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& f) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << f << "\n";
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (a == "--puzzles") puzzles_csv = need(a);
        else if (a == "--ids") ids_arg = need(a);
        else if (a == "--basins") basins_txt = need(a);
        else if (a == "--out-csv") out_csv = need(a);
        else if (a == "--out-basin-prefix") out_basin_prefix = need(a);
        else if (a == "--out-json") out_json = need(a);
        else if (a == "--threads") threads = std::max(1, std::stoi(need(a)));
        else if (a == "--keep-k") keep_k = std::max(1, std::stoi(need(a)));
    }

    if (puzzles_csv.empty() || basins_txt.empty() || out_csv.empty()) {
        std::cerr << "Usage: " << argv[0]
                  << " --puzzles <csv> [--ids <file|list>] --basins <txt> --out-csv <csv>"
                  << " [--out-basin-prefix <prefix>] [--out-json <json>] [--threads N] [--keep-k 3]\n";
        return 2;
    }

    auto all_puzzles = sd2::load_puzzles_csv(puzzles_csv);
    std::vector<sd2::PuzzleData> puzzles;
    if (!ids_arg.empty()) {
        auto id_list = sd2::parse_ids_arg(ids_arg);
        std::unordered_map<std::string, std::size_t> by_id;
        for (std::size_t i = 0; i < all_puzzles.size(); ++i) by_id[all_puzzles[i].id] = i;
        for (const auto& id : id_list) {
            auto it = by_id.find(id);
            if (it != by_id.end()) puzzles.push_back(all_puzzles[it->second]);
        }
    } else {
        puzzles = std::move(all_puzzles);
    }

    auto basins_map = load_basins_txt(basins_txt);
    const int nP = static_cast<int>(puzzles.size());

    std::vector<std::pair<std::string, std::vector<santa2026::Instruction>>> best_rows(
        static_cast<std::size_t>(nP));
    std::vector<std::vector<std::pair<std::string, std::vector<santa2026::Instruction>>>> basin_rows(
        static_cast<std::size_t>(keep_k),
        std::vector<std::pair<std::string, std::vector<santa2026::Instruction>>>(static_cast<std::size_t>(nP)));
    std::vector<PuzzleCompileReport> reports(static_cast<std::size_t>(nP));
    int invalid_cnt = 0;

    auto t_all = std::chrono::steady_clock::now();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(+ : invalid_cnt)
#endif
    for (int i = 0; i < nP; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        const auto& pz = puzzles[static_cast<std::size_t>(i)];
        PuzzleCompileReport rep;
        rep.id = pz.id;

        std::vector<sd2::CompileOutcome> compiled;
        int best_pre = std::numeric_limits<int>::max();

        auto it = basins_map.find(pz.id);
        if (it != basins_map.end()) {
            for (const auto& b : it->second) {
                auto co = sd2::compile_selected_basin(pz, b);
                if (!co.valid) continue;
                if (co.ops < best_pre) best_pre = co.ops;
                int sh = 0, ph = 0;
                auto comp = sd2::compress_tails_d4(pz, co, sh, ph);
                rep.total_single_hits += sh;
                rep.total_pair_hits += ph;
                if (comp.valid) {
                    compiled.push_back(std::move(comp));
                    rep.n_basins_compiled++;
                }
            }
        }

        // Guaranteed valid fallback if MILP returned 0 basins
        if (compiled.empty()) {
            sd2::SelectedBasin fb;
            fb.tag = "fallback_only";
            auto co = sd2::compile_selected_basin(pz, fb);
            if (co.valid) {
                best_pre = co.ops;
                int sh = 0, ph = 0;
                auto comp = sd2::compress_tails_d4(pz, co, sh, ph);
                if (comp.valid) compiled.push_back(std::move(comp));
            }
        }

        std::sort(compiled.begin(), compiled.end(), sd2::is_better);

        // Select top keep_k diverse cold basins (Jaccard < 0.78 preference, then fill best remaining)
        std::vector<sd2::CompileOutcome> kept;
        std::vector<bool> used(compiled.size(), false);
        for (std::size_t k = 0; k < compiled.size() && static_cast<int>(kept.size()) < keep_k; ++k) {
            bool diverse = true;
            for (const auto& prev : kept) {
                if (sd2::value_jaccard(pz, compiled[k].value_set, prev.value_set) >= 0.78) {
                    diverse = false;
                    break;
                }
            }
            if (diverse) {
                kept.push_back(compiled[k]);
                used[k] = true;
            }
        }
        for (std::size_t k = 0; k < compiled.size() && static_cast<int>(kept.size()) < keep_k; ++k) {
            if (!used[k]) {
                kept.push_back(compiled[k]);
                used[k] = true;
            }
        }

        if (kept.empty() || !kept[0].valid) {
            invalid_cnt += 1;
        } else {
            rep.valid = true;
            rep.best_pre_tail_ops = best_pre;
            rep.best_ops = kept[0].ops;
            rep.best_peak = kept[0].peak_regs;
            rep.best_excl_ge3_cnt = kept[0].excl_ge3_cnt;
            rep.best_excl_ge3_ops = kept[0].excl_ge3_ops;
            rep.best_tag = kept[0].tag;
            rep.n_basins_kept = static_cast<int>(kept.size());
            best_rows[static_cast<std::size_t>(i)] = {pz.id, kept[0].program};
            for (int bk = 0; bk < keep_k; ++bk) {
                const auto& src = kept[static_cast<std::size_t>(std::min<int>(bk, static_cast<int>(kept.size()) - 1))];
                basin_rows[static_cast<std::size_t>(bk)][static_cast<std::size_t>(i)] = {pz.id, src.program};
                if (bk < static_cast<int>(kept.size())) {
                    rep.kept_ops.push_back(kept[static_cast<std::size_t>(bk)].ops);
                    rep.kept_tags.push_back(kept[static_cast<std::size_t>(bk)].tag);
                }
            }
        }
        rep.elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        reports[static_cast<std::size_t>(i)] = std::move(rep);
    }

    int total_ops = 0;
    for (const auto& r : reports) {
        total_ops += r.best_ops;
        std::cout << "[COMPILE] " << r.id
                  << " valid=" << (r.valid ? 1 : 0)
                  << " pre=" << r.best_pre_tail_ops
                  << " ops=" << r.best_ops
                  << " tail_saved=" << (r.best_pre_tail_ops - r.best_ops)
                  << " (1t=" << r.total_single_hits << ",2t=" << r.total_pair_hits << ")"
                  << " pk=" << r.best_peak
                  << " ge3=" << r.best_excl_ge3_cnt << "(" << r.best_excl_ge3_ops << ")"
                  << " kept=[";
        for (std::size_t k = 0; k < r.kept_ops.size(); ++k) {
            if (k > 0) std::cout << ",";
            std::cout << r.kept_ops[k];
        }
        std::cout << "] " << std::fixed << std::setprecision(1) << r.elapsed_ms << "ms\n";
    }
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    std::cout << "[COMPILE DONE] puzzles=" << nP << " valid=" << (nP - invalid_cnt) << "/" << nP
              << " total_ops=" << total_ops << " wall=" << std::fixed << std::setprecision(2) << wall_s << "s\n";

    if (invalid_cnt > 0) return 1;

    sd2::write_programs_csv(out_csv, best_rows);
    if (!out_basin_prefix.empty()) {
        for (int bk = 0; bk < keep_k; ++bk) {
            sd2::write_programs_csv(out_basin_prefix + "_b" + std::to_string(bk) + ".csv",
                                    basin_rows[static_cast<std::size_t>(bk)]);
        }
    }
    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n  \"wall_sec\": " << std::fixed << std::setprecision(2) << wall_s
            << ",\n  \"total_ops\": " << total_ops
            << ",\n  \"puzzles\": [\n";
        for (std::size_t i = 0; i < reports.size(); ++i) {
            const auto& r = reports[i];
            ofs << "    {\"id\": \"" << sd2::json_escape(r.id) << "\""
                << ", \"valid\": " << (r.valid ? "true" : "false")
                << ", \"pre_tail_ops\": " << r.best_pre_tail_ops
                << ", \"ops\": " << r.best_ops
                << ", \"peak_regs\": " << r.best_peak
                << ", \"excl_ge3_cnt\": " << r.best_excl_ge3_cnt
                << ", \"excl_ge3_ops\": " << r.best_excl_ge3_ops
                << ", \"single_tail_hits\": " << r.total_single_hits
                << ", \"pair_tail_hits\": " << r.total_pair_hits
                << ", \"best_tag\": \"" << sd2::json_escape(r.best_tag) << "\""
                << ", \"kept_ops\": [";
            for (std::size_t k = 0; k < r.kept_ops.size(); ++k) {
                if (k > 0) ofs << ",";
                ofs << r.kept_ops[k];
            }
            ofs << "], \"elapsed_ms\": " << std::fixed << std::setprecision(1) << r.elapsed_ms << "}"
                << (i + 1 < reports.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
    }
    return 0;
}
